using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;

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
    ///     The log names the failure that says most: the second one, except when that is only the client library's word that its connection
    ///     is closed. ServiceStack.Redis closes it when the server answers "BUSY", and nobody could tell that from the log.
    /// </summary>
    [TestMethod]
    public void TheLog_NamesTheFailureThatSaysMost()
    {
        using var log = new LogCapture();
        var watch = new OutageWatch("db", null, clock: new HandClock());
        watch.Run(attempt => attempt switch
        {
            0 => throw new IOException("Broken pipe"),
            1 => throw new IOException("Connection refused"),
            _ => attempt,
        }, Classify);
        watch.Run(attempt => attempt switch
        {
            0 => throw new IOException("BUSY Redis is busy running a script"),
            1 => throw new IOException("Failed", new ObjectDisposedException("client")),
            _ => attempt,
        }, Classify);
        log.Lines.Where((_, i) => i % 2 == 0).Select(l => l[..l.IndexOf(')')]).Should().Equal(
            "db does not answer (Connection refused", "db does not answer (BUSY Redis is busy running a script");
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

    /// <summary>
    ///     A service that lives on after a run has failed asks the same storage again later. While it asks in quick succession each operation
    ///     fails at once. After a pause it gets the full waiting time again, so that a connection that died in the outage is
    ///     replaced in silence, as at any other time; and a server that is still away is announced and waited for once more.
    /// </summary>
    [TestMethod]
    public void AfterGivingUp_ANewRunGetsTheFullTimeAgain()
    {
        using var log = new LogCapture();
        var clock = new HandClock();
        var watch = new OutageWatch("db", TimeSpan.FromMinutes(5), clock: clock);
        int calls = 0;
        Action ask = () => watch.Run<int>(_ =>
        {
            calls++;
            throw new IOException("Connection refused");
        }, Classify);

        ask.Should().Throw<IOException>();
        calls.Should().BeGreaterThan(50, "it asked every three seconds or so for five minutes");
        for (int i = 0; i < 6; i++)
        {
            clock.Advance(TimeSpan.FromSeconds(40));
            calls = 0;
            ask.Should().Throw<IOException>();
            calls.Should().Be(1, "the error path of the run, and whoever asks in a loop, hears of it at once");
        }
        log.Lines.Should().HaveCount(2);

        clock.Advance(TimeSpan.FromHours(1));
        watch.Run(attempt => attempt == 0 ? throw new IOException("Broken pipe") : attempt, Classify).Should().Be(1);
        log.Lines.Should().HaveCount(2, "one dead connection is not worth a line, and nobody can say when the server was back");

        ask.Should().Throw<IOException>();
        clock.Advance(TimeSpan.FromHours(1));
        long before = clock.Now;
        ask.Should().Throw<IOException>();
        clock.Since(before).Should().BeGreaterThanOrEqualTo(TimeSpan.FromMinutes(5));
        log.Lines.Should().HaveCount(6);
        log.Lines.Where((_, i) => i % 2 == 0).Should().AllSatisfy(l => l.Should().StartWith("db does not answer (Connection refused)."));
        log.Lines.Where((_, i) => i % 2 == 1).Should().AllBe("db did not come back within 5 min (Connection refused).");
    }

    /// <summary>A clock that moves only when somebody waits by it, or when the test says so.</summary>
    private sealed class HandClock : WaitClock
    {
        private long _now = Stopwatch.Frequency; // not 0, which means "never" to the watch

        /// <summary>The time that the test has reached.</summary>
        public override long Now => _now;

        /// <summary>Moves on.</summary>
        /// <param name="time">How far.</param>
        public void Advance(TimeSpan time) => _now += (long)(time.TotalSeconds * Stopwatch.Frequency);

        /// <summary>Moves on by the pause, without making it.</summary>
        /// <param name="length">The pause.</param>
        /// <returns><c>true</c>: nobody stops the run.</returns>
        public override bool Sleep(TimeSpan length)
        {
            Advance(length);
            return true;
        }

        /// <summary>Always the middle, so that every pause has its nominal length.</summary>
        /// <returns>One half.</returns>
        public override double Chance() => 0.5;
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

    /// <summary>
    ///     Two objectives in Python, each with the GIL in hand while it calls the same storage, and a server that goes away. The
    ///     thread that waits for the server gives the GIL up, and the other one takes it and asks the storage. If it waited for the
    ///     storage's lock with the GIL in hand, the first could never take the GIL back and let go of that lock: both would wait
    ///     for ever, long after the server's return.
    /// </summary>
    /// <param name="storage">The storage whose lock is held through the wait.</param>
    [TestMethod]
    [DataRow("cached")]
    [DataRow("journal")]
    public void WithPythonObjectives_AnOutageDoesNotLockTheWorkersUp(string storage)
    {
        using var gil = new StandInGil();
        var watch = new OutageWatch("db", TimeSpan.FromSeconds(30));
        bool away = false;
        void Ask() => watch.Run(attempt => away && attempt == 0 ? throw new IOException("Connection refused") : attempt, Classify);
        BaseStorage shared = storage == "cached"
            ? new CachedStorage(new ServerBackedStorage(Ask))
            : new JournalStorage(new ServerBackedJournal(Ask));
        int studyId = shared.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");
        shared.CreateNewTrial(studyId);
        away = true;

        int read = 0;
        gil.TwoObjectivesInAnOutage(() => Interlocked.Add(ref read, shared.GetAllTrials(studyId).Count));
        read.Should().Be(2, "each of them has read the one trial");
    }

    /// <summary>A database under <see cref="CachedStorage" />: in memory, but every read of its trials asks the server first.</summary>
    /// <param name="ask">Asks the server; waits when it is away.</param>
    private sealed class ServerBackedStorage(Action ask) : InMemoryStorage, ICachedStorageBackend
    {
        /// <inheritdoc />
        public List<FrozenTrial> GetTrialsPartial(
            int studyId, IReadOnlyCollection<TrialState>? states, IReadOnlyCollection<int> includedTrialIds, int trialIdGreaterThan)
        {
            ask();
            return GetAllTrials(studyId, deepcopy: true, states);
        }

        /// <inheritdoc />
        public FrozenTrial CreateNewTrialFull(int studyId, FrozenTrial? templateTrial = null)
            => GetTrial(CreateNewTrial(studyId, templateTrial)).DeepCopy();

        /// <inheritdoc />
        public void SetTrialParamWithCachedDistribution(int trialId, string paramName, double paramValueInternal,
            BaseDistribution distribution, BaseDistribution? cachedDistribution)
            => SetTrialParam(trialId, paramName, paramValueInternal, distribution);

        /// <inheritdoc />
        public int GetBestTrialId(int studyId, StudyDirection direction) => GetBestTrial(studyId).TrialId;

        /// <inheritdoc />
        public void RecordHeartbeat(int trialId)
        {
        }

        /// <inheritdoc />
        public List<int> GetStaleTrialIds(int studyId) => new();

        /// <inheritdoc />
        public int? GetHeartbeatInterval() => null;

        /// <inheritdoc />
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => null;
    }

    /// <summary>A journal on a server: a list, but every read asks the server first.</summary>
    /// <param name="ask">Asks the server; waits when it is away.</param>
    private sealed class ServerBackedJournal(Action ask) : BaseJournalBackend
    {
        private readonly List<OrderedDict<string, object?>> _records = new();

        /// <inheritdoc />
        public override IEnumerable<OrderedDict<string, object?>> ReadLogs(int logNumberFrom)
        {
            ask();
            return _records.Skip(logNumberFrom).ToList();
        }

        /// <inheritdoc />
        public override void AppendLogs(IReadOnlyList<OrderedDict<string, object?>> logs) => _records.AddRange(logs);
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
