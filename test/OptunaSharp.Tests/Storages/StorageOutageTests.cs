using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     Sets <see cref="StorageOutage.DefaultTolerance" /> for the length of a test. The setting is process-wide; the suite runs its
///     tests one at a time, so a scope is enough.
/// </summary>
internal sealed class OutageToleranceScope : IDisposable
{
    private readonly TimeSpan _previous = StorageOutage.DefaultTolerance;

    /// <summary>Puts the value in force.</summary>
    /// <param name="tolerance">The waiting time; zero for Python's behavior.</param>
    public OutageToleranceScope(TimeSpan tolerance) => StorageOutage.DefaultTolerance = tolerance;

    /// <summary>Restores the previous value.</summary>
    public void Dispose() => StorageOutage.DefaultTolerance = _previous;
}

/// <summary>Collects the library's log lines for the length of a test, from any thread.</summary>
internal sealed class LogCapture : ILogHandler, IDisposable
{
    private readonly ConcurrentQueue<string> _lines = new();

    /// <summary>Starts to listen.</summary>
    public LogCapture() => OptunaLogging.AddHandler(this);

    /// <summary>The messages so far, in order.</summary>
    public string[] Lines => _lines.ToArray();

    /// <summary>Keeps one record's message.</summary>
    /// <param name="record">The record.</param>
    public void Emit(in LogRecord record) => _lines.Enqueue(record.Message);

    /// <summary>Stops listening.</summary>
    public void Dispose() => OptunaLogging.RemoveHandler(this);
}

/// <summary>
///     The rules by which every server storage waits for its server (<see cref="OutageWatch" />), without a server: what is
///     repeated, for how long, what the log says, and when nothing waits at all.
/// </summary>
[TestClass]
public class StorageOutageTests
{
    private static StorageFailure Classify(Exception e) => e switch
    {
        IOException => StorageFailure.Outage,
        TimeoutException => StorageFailure.Conflict,
        _ => StorageFailure.Permanent,
    };

    /// <summary>
    ///     An operation is repeated until the server answers, and the log says once that it is away and once that it is back,
    ///     however many threads and attempts are involved.
    /// </summary>
    [TestMethod]
    public void AnOutage_IsWaitedOut_AndLoggedOnce()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("PostgreSQL at db", TimeSpan.FromSeconds(30));
        long backAt = Stopwatch.GetTimestamp() + Stopwatch.Frequency; // one second from now

        int[] results = Enumerable.Range(0, 4).AsParallel().WithDegreeOfParallelism(4).Select(i => watch.Run(
            _ => Stopwatch.GetTimestamp() < backAt
                ? throw new IOException("Failed to connect", new IOException("Connection refused\nand more"))
                : i, Classify)).ToArray();

        results.Order().Should().Equal(0, 1, 2, 3);
        watch.IsAway.Should().BeFalse();
        log.Lines.Where(l => l.Contains("PostgreSQL at db")).Should().HaveCount(2);
        log.Lines[0].Should().Be("PostgreSQL at db does not answer (Connection refused). Running trials are kept, and their " +
                                 "results are stored when it is back; giving up after 30 s.");
        log.Lines[1].Should().StartWith("PostgreSQL at db answers again after ");
    }

    /// <summary>
    ///     One failure alone is not worth a line in the log: it is usually a pooled connection that was closed while it was idle,
    ///     and the next attempt succeeds.
    /// </summary>
    [TestMethod]
    public void OneDeadConnection_IsReplaced_InSilence()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("db", null);
        watch.Run(attempt => attempt == 0 ? throw new IOException("Broken pipe") : attempt, Classify).Should().Be(1);
        watch.IsAway.Should().BeFalse();
        log.Lines.Should().BeEmpty();
    }

    /// <summary>
    ///     A heartbeat does not wait, but it may be the first to meet an outage: the log says so once, and the next answer of the
    ///     server, whichever operation gets it, ends the outage.
    /// </summary>
    [TestMethod]
    public void AnOutageNoticedByAHeartbeat_IsLoggedOnce()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("db", TimeSpan.FromSeconds(30));
        watch.Noticed(new IOException("Connection refused"));
        watch.Noticed(new IOException("Connection refused"));
        watch.IsAway.Should().BeTrue();
        watch.Run(_ => 1, Classify).Should().Be(1);
        log.Lines.Should().HaveCount(2);
        log.Lines[0].Should().StartWith("db does not answer (Connection refused).");
        log.Lines[1].Should().StartWith("db answers again after ");

        new OutageWatch("off", TimeSpan.Zero).Noticed(new IOException("Connection refused"));
        log.Lines.Should().HaveCount(2, "with waiting switched off nothing is said about waiting");
    }

    /// <summary>
    ///     When a single attempt takes longer than the whole waiting time, the outage is over at the next answer all the same: a
    ///     later one is waited out again.
    /// </summary>
    [TestMethod]
    public void AnAttemptLongerThanTheWait_StillEndsWithTheNextAnswer()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("db", TimeSpan.FromSeconds(0.2));
        ((Action)(() => watch.Run<int>(_ =>
        {
            Thread.Sleep(300);
            throw new IOException("timed out");
        }, Classify))).Should().Throw<IOException>();
        log.Lines.Should().Equal("db did not come back within 0.2 s (timed out).");
        watch.Run(_ => 1, Classify);
        watch.Run(attempt => attempt == 0 ? throw new IOException("Broken pipe") : attempt, Classify).Should().Be(1);
    }

    /// <summary>A mistake is no outage: it is thrown at once, unchanged, and nothing is logged.</summary>
    [TestMethod]
    public void APermanentFailure_IsThrownAtOnce()
    {
        using var log = new LogCapture();
        int calls = 0;
        Action act = () => new OutageWatch("db", null).Run<int>(_ =>
        {
            calls++;
            throw new InvalidOperationException("password authentication failed");
        }, Classify);
        act.Should().Throw<InvalidOperationException>().WithMessage("password authentication failed");
        calls.Should().Be(1);
        log.Lines.Should().BeEmpty();
    }

    /// <summary>
    ///     With waiting switched off, by the process-wide default or by the storage's own setting, the first failure is thrown,
    ///     as in Python; while a storage is being opened, too, so that a wrong address shows when the worker starts.
    /// </summary>
    [TestMethod]
    public void NothingWaits_WhenSwitchedOff_OrWhileOpening()
    {
        var watches = new[]
        {
            new OutageWatch("db", TimeSpan.Zero),
            new OutageWatch("db", TimeSpan.FromMinutes(5)) { Opening = true },
        };
        foreach (OutageWatch watch in watches)
            Calls(watch).Should().Be(1);
        using (new OutageToleranceScope(TimeSpan.Zero))
            Calls(new OutageWatch("db", null)).Should().Be(1);
        new OutageWatch("db", null).Tolerance.Should().Be(TimeSpan.FromMinutes(5), "that is the default");

        static int Calls(OutageWatch watch)
        {
            int calls = 0;
            Action act = () => watch.Run<int>(_ =>
            {
                calls++;
                throw new IOException("Connection refused");
            }, Classify);
            act.Should().Throw<IOException>();
            return calls;
        }
    }

    /// <summary>
    ///     When the time is up the last failure is thrown and the log says so once. After that every operation fails at once
    ///     until the server answers, since the error path of a run asks the storage again.
    /// </summary>
    [TestMethod]
    public void WhenTheTimeIsUp_ItGivesUp_AndFailsAtOnceFromThenOn()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("Redis at r", TimeSpan.FromSeconds(1));
        Func<int, int> fail = _ => throw new IOException("Connection refused");

        var clock = Stopwatch.StartNew();
        ((Action)(() => watch.Run(fail, Classify))).Should().Throw<IOException>();
        clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(0.9)).And.BeLessThan(TimeSpan.FromSeconds(10));

        clock.Restart();
        ((Action)(() => watch.Run(fail, Classify))).Should().Throw<IOException>();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(0.5));
        log.Lines.Count(l => l == "Redis at r did not come back within 1 s (Connection refused).").Should().Be(1);

        watch.Run(_ => 1, Classify).Should().Be(1);
        clock.Restart();
        ((Action)(() => watch.Run(fail, Classify))).Should().Throw<IOException>();
        clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(0.9), "after an answer the full time counts again");
    }

    /// <summary>Two workers in each other's way are a short pause, not an outage: five attempts, no word in the log.</summary>
    [TestMethod]
    public void AConflict_IsRepeatedAFewTimes_InSilence()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("db", TimeSpan.Zero);
        watch.Run(attempt => attempt < 2 ? throw new TimeoutException("deadlock detected") : attempt, Classify).Should().Be(2);
        log.Lines.Should().BeEmpty();
    }

    /// <summary>A run that is told to stop does not sit out an outage first; the operation's own failure is thrown.</summary>
    [TestMethod]
    public void ACancelledRun_StopsWaiting()
    {
        var watch = new OutageWatch("db", TimeSpan.FromMinutes(5));
        using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(1));
        var clock = Stopwatch.StartNew();
        using (OutageWatch.UseStopToken(stop.Token))
        {
            Action act = () => watch.Run<int>(_ => throw new IOException("Connection refused"), Classify);
            act.Should().Throw<IOException>();
        }
        clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(0.8)).And.BeLessThan(TimeSpan.FromSeconds(10));
    }

    /// <summary>The token of a run reaches the storage calls made in it, and is gone after the run.</summary>
    [TestMethod]
    public void Optimize_HandsItsTokenToTheWait()
    {
        using var stop = new CancellationTokenSource();
        var watch = new OutageWatch("db", TimeSpan.FromMinutes(5));
        var study = Optuna.CreateStudy();
        var clock = Stopwatch.StartNew();
        Action act = () => study.Optimize(_ =>
        {
            stop.CancelAfter(TimeSpan.FromSeconds(0.5));
            return watch.Run<double>(_ => throw new IOException("Connection refused"), Classify);
        }, nTrials: 5, ct: stop.Token);
        act.Should().Throw<IOException>();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
    }

    /// <summary>A negative waiting time is refused, both process-wide and for one storage.</summary>
    [TestMethod]
    public void ANegativeTolerance_IsRefused()
    {
        ((Action)(() => StorageOutage.DefaultTolerance = TimeSpan.FromSeconds(-1))).Should().Throw<ArgumentOutOfRangeException>();
        ((Action)(() => _ = new OutageWatch("db", TimeSpan.FromSeconds(-1)))).Should().Throw<ArgumentOutOfRangeException>();
        StorageOutage.DefaultTolerance.Should().Be(TimeSpan.FromMinutes(5));
    }

    /// <summary>Durations in the log read like a person writes them, in every culture.</summary>
    /// <param name="seconds">The duration.</param>
    /// <param name="text">What the log shows.</param>
    [TestMethod]
    [DataRow(0.44, "0.4 s")]
    [DataRow(9.0, "9 s")]
    [DataRow(75.4, "75 s")]
    [DataRow(300.0, "5 min")]
    [DataRow(125.0, "2 min 5 s")]
    public void Durations_AreReadable(double seconds, string text)
        => OutageWatch.Text(TimeSpan.FromSeconds(seconds)).Should().Be(text);
}
