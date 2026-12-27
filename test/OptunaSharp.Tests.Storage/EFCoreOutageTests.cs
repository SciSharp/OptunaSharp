using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Data.Common;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using Microsoft.EntityFrameworkCore.Diagnostics;
using MySqlConnector;
using Npgsql;
using OptunaSharp.Collections;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.EFCore;
// Both the SQLite and EF Core packages expose an `RDBStorage`; this suite means the EF Core one.
using RDBStorage = OptunaSharp.Storages.EFCore.RDBStorage;

namespace OptunaSharp.Tests.Storage;

/// <summary>Collects the library's log lines for the length of a test, from any thread.</summary>
internal sealed class LogCapture : ILogHandler, IDisposable
{
    private readonly ConcurrentQueue<string> _lines = new();

    /// <summary>Starts to listen.</summary>
    public LogCapture() => OptunaLogging.AddHandler(this);

    /// <summary>The messages so far, in order.</summary>
    public string[] Lines => _lines.ToArray();

    /// <summary>Keeps one record's message, and its exception's below it, as the console shows them.</summary>
    /// <param name="record">The record.</param>
    public void Emit(in LogRecord record)
        => _lines.Enqueue(record.Exception is null ? record.Message : $"{record.Message}\n{record.Exception}");

    /// <summary>Stops listening.</summary>
    public void Dispose() => OptunaLogging.RemoveHandler(this);
}

/// <summary>
///     What a worker on PostgreSQL or MySQL does when its server restarts, fails over, loses an answer or changes its password
///     (production review 2026-12-25: DB-4, DB-5, DB-6, DB-8, DB-11, DB-14). The servers are the containers of the conformance
///     suite, behind an <see cref="OutageProxy" /> that takes them away.
/// </summary>
public abstract partial class EFCoreOutageTestsBase
{
    /// <summary>The server under test.</summary>
    protected abstract RdbProvider Provider { get; }

    /// <summary>Skips the test when Docker is missing, and empties the database.</summary>
    [TestInitialize]
    public void Setup()
    {
        EFCoreDbSession.EnsureAvailable(Provider);
        EFCoreDbSession.Reset(Provider);
    }

    /// <summary>A relay to the container.</summary>
    /// <returns>The relay, owned by the test.</returns>
    private protected OutageProxy NewProxy()
    {
        if (Provider == RdbProvider.PostgreSql)
        {
            var pg = new NpgsqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider));
            return new OutageProxy(pg.Host!, pg.Port);
        }
        var my = new MySqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider));
        return new OutageProxy(my.Server, (int)my.Port);
    }

    /// <summary>The container's connection string by way of a relay, without encryption, so that the relay can read it.</summary>
    /// <param name="proxy">The relay.</param>
    /// <param name="user">Another role than the suite's, or null.</param>
    /// <param name="password">That role's password.</param>
    /// <returns>The connection string.</returns>
    private protected string Through(OutageProxy proxy, string? user = null, string? password = null)
    {
        if (Provider == RdbProvider.PostgreSql)
        {
            var pg = new NpgsqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider))
            {
                Host = "127.0.0.1", Port = proxy.Port, SslMode = Npgsql.SslMode.Disable,
            };
            if (user is not null)
                (pg.Username, pg.Password) = (user, password);
            return pg.ConnectionString;
        }
        var my = new MySqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider))
        {
            Server = "127.0.0.1", Port = (uint)proxy.Port, SslMode = MySqlSslMode.None, AllowPublicKeyRetrieval = true,
        };
        if (user is not null)
            (my.UserID, my.Password) = (user, password ?? "");
        return my.ConnectionString;
    }

    /// <summary>A storage by way of a relay.</summary>
    /// <param name="proxy">The relay.</param>
    /// <param name="options">The options, or null for the defaults.</param>
    /// <returns>The storage.</returns>
    private protected RDBStorage Open(OutageProxy proxy, EFCoreRdbOptions? options = null) => new(Provider, Through(proxy), options);

    /// <summary>A storage straight to the container, for the test's other worker.</summary>
    /// <returns>The storage.</returns>
    protected RDBStorage OpenDirectly() => new(Provider, EFCoreDbSession.ConnectionString(Provider));

    /// <summary>Runs statements as an administrator of the server.</summary>
    /// <param name="statements">The statements, one by one.</param>
    protected void Admin(params string[] statements)
    {
        using DbConnection conn = AdminConnection();
        foreach (string sql in statements)
        {
            using DbCommand cmd = conn.CreateCommand();
            cmd.CommandText = sql;
            cmd.ExecuteNonQuery();
        }
    }

    /// <summary>A connection of the server's administrator: the suite's own role on PostgreSQL, root on MySQL.</summary>
    /// <returns>The open connection, not pooled.</returns>
    protected DbConnection AdminConnection()
    {
        string cs = EFCoreDbSession.ConnectionString(Provider);
        DbConnection conn = Provider == RdbProvider.PostgreSql
            ? new NpgsqlConnection(new NpgsqlConnectionStringBuilder(cs) { Pooling = false }.ConnectionString)
            : new MySqlConnection(new MySqlConnectionStringBuilder(cs) { UserID = "root", Pooling = false }.ConnectionString);
        conn.Open();
        return conn;
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DemotedPrimary_DoesNotRunTheSamplerOnAReadOnlySession()
    {
        using var storage = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider),
            new EFCoreRdbOptions { OutageTolerance = TimeSpan.Zero });
        var sampler = new ElectionSampler();
        var study = Optuna.CreateStudy(storage: storage, studyName: "demotion", sampler: sampler);
        study.Ask();
        try
        {
            ReadOnlyServer(true);
            Assert.IsNotNull(Record.Exception(() => study.Tell(0, 0.5)));
            Assert.AreEqual(0, sampler.Calls, "A follower granted a tell before refusing the write.");
        }
        finally { ReadOnlyServer(false); }
        Assert.AreEqual(TrialState.Running, study.Trials.Single().State);
        study.Tell(0, Math.BitIncrement(0.5));
        Assert.AreEqual(1, sampler.Calls);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void ElectionRetry_LeavesAReadOnlyPooledSessionForTheNewPrimary()
    {
        using var proxy = NewProxy();
        var route = new FirstSessionReadOnly();
        using var storage = Open(proxy, new EFCoreRdbOptions
        {
            OutageTolerance = TimeSpan.FromSeconds(4),
            ConfigureDbContext = options => options.AddInterceptors(route)
        });
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "election");
        route.Armed = true;
        storage.SetStudyUserAttr(study, "winner", 7);
        Assert.IsTrue(route.Demoted);
        Assert.IsTrue(route.Reconnected, "Only fresh connections follow the manager's new route.");
        Assert.AreEqual(7L, storage.GetStudyUserAttrs(study)["winner"]);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void ElectionRetry_HeartbeatReachesTheNewWriter()
    {
        using var proxy = NewProxy();
        var route = new FirstSessionReadOnly();
        using var storage = Open(proxy, new EFCoreRdbOptions
        {
            HeartbeatInterval = 1,
            ConfigureDbContext = options => options.AddInterceptors(route)
        });
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "pulse");
        int trial = storage.CreateNewTrial(study);
        route.Armed = true;
        storage.RecordHeartbeat(trial);
        Assert.IsTrue(route.Demoted);
        Assert.IsTrue(route.Reconnected);
        using var connection = AdminConnection();
        using var count = connection.CreateCommand();
        count.CommandText = "SELECT COUNT(*) FROM trial_heartbeats";
        Assert.AreEqual(1L, Convert.ToInt64(count.ExecuteScalar(), CultureInfo.InvariantCulture));
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void ElectionQuorum_RestoredTermCanReuseASingleSlotAfterRejectedWork()
    {
        string? term = "primary/1";
        using var storage = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider), new EFCoreRdbOptions
        {
            OutageTolerance = TimeSpan.Zero,
            PrimaryEpochProvider = (_, _) => Volatile.Read(ref term),
            ConfigureConnectionString = settings =>
            {
                if (settings is NpgsqlConnectionStringBuilder pg)
                {
                    pg.MaxPoolSize = 1;
                    pg.Timeout = 2;
                }
                else
                {
                    var mysql = (MySqlConnectionStringBuilder)settings;
                    mysql.MaximumPoolSize = 1;
                    mysql.ConnectionTimeout = 2;
                }
            }
        });
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "quorum");
        Volatile.Write(ref term, null);
        var writers = Enumerable.Range(0, 4).Select(i => Task.Factory.StartNew(
            () => Record.Exception(() => storage.SetStudyUserAttr(id, "late", i)),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
        Assert.IsTrue(Task.WaitAll(writers, TimeSpan.FromSeconds(6)));
        foreach (var writer in writers)
            Assert.IsInstanceOfType<InvalidOperationException>(writer.Result);
        Volatile.Write(ref term, "primary/1");
        storage.SetStudyUserAttr(id, "restored", true);
        var attrs = storage.GetStudyUserAttrs(id);
        Assert.AreEqual(1, attrs.Count);
        Assert.AreEqual(true, attrs["restored"]);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void ElectionQuorum_StaleWaiterReleasesItsGrantBeforeRunningTheSampler()
    {
        string? term = "writer/7";
        using var reached = new ManualResetEventSlim();
        using var direct = OpenDirectly();
        using var proxy = NewProxy();
        using var worker = Open(proxy, new EFCoreRdbOptions
        {
            PrimaryEpochProvider = (connection, _) =>
            {
                string? seen = Volatile.Read(ref term);
                if (connection.ConnectionString.Contains("OptunaSharp-operations", StringComparison.Ordinal))
                    reached.Set();
                return seen;
            }
        });
        var sampler = new ElectionSampler();
        var study = Optuna.CreateStudy(storage: worker, studyName: "waiter", sampler: sampler);
        int trial = study.Ask().TrialId;
        Task<Exception?> attempt;
        using (direct.AcquireOperation("tell", trial, default))
        {
            attempt = Task.Factory.StartNew(() => Record.Exception(() => study.Tell(0, 5.75)),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(reached.Wait(TimeSpan.FromSeconds(8)));
            Assert.IsFalse(attempt.Wait(TimeSpan.FromMilliseconds(250)));
            Volatile.Write(ref term, "writer/8");
        }
        Assert.IsInstanceOfType<InvalidOperationException>(attempt.WaitAsync(TimeSpan.FromSeconds(6)).GetAwaiter().GetResult());
        Assert.AreEqual(0, sampler.Calls);
        using var fresh = Open(proxy, new EFCoreRdbOptions { PrimaryEpochProvider = (_, _) => term });
        var winner = Optuna.LoadStudy("waiter", fresh, sampler: new RandomSampler(3));
        Assert.AreEqual(6.25, winner.Tell(0, 6.25).Value);
    }

    private sealed class FirstSessionReadOnly : DbConnectionInterceptor
    {
        private int? _old;
        public bool Armed;
        public bool Demoted;
        public bool Reconnected;

        public override void ConnectionOpened(DbConnection connection, ConnectionEndEventData eventData)
        {
            if (!Armed)
                return;
            int session = connection is NpgsqlConnection pg ? pg.ProcessID : ((MySqlConnection)connection).ServerThread;
            _old ??= session;
            if (_old != session)
            {
                Reconnected = true;
                return;
            }
            using var command = connection.CreateCommand();
            command.CommandText = connection is NpgsqlConnection
                ? "SET default_transaction_read_only = on" : "SET SESSION TRANSACTION READ ONLY";
            command.ExecuteNonQuery();
            Demoted = true;
        }
    }

    private sealed class ElectionSampler(Action? during = null) : RandomSampler(9)
    {
        public int Calls;
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
        {
            Interlocked.Increment(ref Calls);
            during?.Invoke();
        }
    }

    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(true)]
    [DataRow(false)]
    public void SplitBrain_AWritableFormerLeaderCannotPublishAfterItsTermEnds(bool lostQuorum)
    {
        string? elected = "primary-A/12";
        using var old = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider),
            new EFCoreRdbOptions { PrimaryEpochProvider = (_, _) => elected });
        var sampler = new ElectionSampler(() => elected = lostQuorum ? null : "primary-A/14");
        var study = Optuna.CreateStudy(storage: old, studyName: "term", sampler: sampler);
        study.Ask();
        var failure = Record.Exception(() => study.Tell(0, Math.BitIncrement(0.5)));
        using var fresh = OpenDirectly();
        var current = Optuna.LoadStudy("term", fresh, sampler: new RandomSampler(7));
        Assert.AreEqual(1, sampler.Calls);
        Assert.AreEqual(TrialState.Running, current.Trials.Single().State, "The old primary was still writable.");
        Assert.IsInstanceOfType<InvalidOperationException>(failure);
        current.Tell(0, Math.BitIncrement(5.0));
        Assert.AreEqual(Math.BitIncrement(5.0), current.Trials.Single().Value);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void SplitBrain_RejectsAnOldTermInsideTheWritingTransaction()
    {
        string elected = "writer/12";
        var change = new TermChange();
        using var old = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider), new EFCoreRdbOptions
        {
            PrimaryEpochProvider = (_, _) => elected,
            ConfigureDbContext = options => options.AddInterceptors(change)
        });
        int id = old.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        change.AfterWrite = () => elected = "writer/13";
        var failure = Record.Exception(() => old.SetStudyUserAttr(id, "late", true));
        Assert.AreEqual("writer/13", elected);
        using var reader = OpenDirectly();
        Assert.IsFalse(reader.GetStudyUserAttrs(id).ContainsKey("late"), "The retired writer committed an attribute.");
        Assert.IsInstanceOfType<InvalidOperationException>(failure);
    }

    private sealed class TermChange : SaveChangesInterceptor
    {
        public Action? AfterWrite;
        public override int SavedChanges(SaveChangesCompletedEventData eventData, int result)
        {
            AfterWrite?.Invoke();
            return result;
        }
    }

    [TestMethod]
    [TestCategory("Integration")]
    [DataRow("enqueue")]
    [DataRow("claim")]
    [DataRow("heartbeat")]
    [DataRow("delete")]
    public void SplitBrain_RejectsStaleWorkBeforeChangingTheDatabase(string action)
    {
        string? elected = "writer/22";
        using var old = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider), new EFCoreRdbOptions
        {
            PrimaryEpochProvider = (_, _) => elected,
            HeartbeatInterval = 1
        });
        var study = Optuna.CreateStudy(storage: old, studyName: "one", sampler: new RandomSampler(7));
        int id = old.GetStudyIdFromName("one");
        int trial = old.CreateNewTrial(id, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        elected = null;
        var error = Record.Exception(() =>
        {
            switch (action)
            {
                case "enqueue": study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 7.0 }, skipIfExists: true); break;
                case "claim": old.SetTrialStateValues(trial, TrialState.Running); break;
                case "heartbeat": old.RecordHeartbeat(trial); break;
                case "delete": old.DeleteStudy(id); break;
            }
        });
        Assert.IsInstanceOfType<InvalidOperationException>(error);
        using var reader = OpenDirectly();
        Assert.AreEqual(TrialState.Waiting, reader.GetAllTrials(id).Single().State);
        using var connection = AdminConnection();
        using var count = connection.CreateCommand();
        count.CommandText = "SELECT COUNT(*) FROM trial_heartbeats";
        Assert.AreEqual(0L, Convert.ToInt64(count.ExecuteScalar(), CultureInfo.InvariantCulture));
    }

    /// <summary>
    ///     The server goes away twice, once while a trial starts and once while a result is on its way, for longer than a moment
    ///     and with or without heartbeats: the worker keeps its trials, says one line each time, and finishes its run.
    /// </summary>
    /// <param name="heartbeats">Whether heartbeats are on; the start of a trial then asks for stale trials first (DB-4).</param>
    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(false)]
    [DataRow(true)]
    public void AWorker_OutlastsAnOutage(bool heartbeats)
    {
        using var log = new LogCapture();
        using var proxy = NewProxy();
        using var storage = Open(proxy, new EFCoreRdbOptions { HeartbeatInterval = heartbeats ? 1 : null });
        var study = Optuna.CreateStudy(storage: storage, studyName: "outage", sampler: new RandomSampler(0));

        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", 0, 1);
            if (t.Number == 2)
                proxy.StopFor(TimeSpan.FromSeconds(1.5)); // the result meets it
            return x;
        }, nTrials: 4, callbacks: new Action<Study, FrozenTrial>[]
        {
            (_, t) =>
            {
                if (t.Number == 0)
                    proxy.StopFor(TimeSpan.FromSeconds(1.5)); // the start of the next trial meets it
            },
        });

        study.Trials.Select(t => t.State).Should().Equal(Enumerable.Repeat(TrialState.Complete, 4));
        study.Trials.Select(t => t.Value).Should().OnlyContain(v => v != null);
        log.Lines.Where(l => l.Contains(" does not answer (")).Should().HaveCount(2)
            .And.OnlyContain(l => l.StartsWith((Provider == RdbProvider.PostgreSql ? "PostgreSQL" : "MySQL") + " at 127.0.0.1:" + proxy.Port));
        log.Lines.Count(l => l.Contains(" answers again after ")).Should().Be(2);
    }

    /// <summary>
    ///     A waiting time of zero is Python's behavior: the first failure ends the run. The error says what happened; Optuna's
    ///     own sentence alone would blame the data.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void WithWaitingSwitchedOff_TheFirstFailureIsThrown()
    {
        using var log = new LogCapture();
        using var proxy = NewProxy();
        using var storage = Open(proxy, new EFCoreRdbOptions { OutageTolerance = TimeSpan.Zero });
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "python");
        proxy.Stop();
        var clock = Stopwatch.StartNew();
        storage.Invoking(s => s.CreateNewTrial(study)).Should().Throw<StorageInternalError>()
            .WithMessage("An exception is raised during the commit.*exceeding max length. Here the server did not answer: *");
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(5));
        log.Lines.Should().NotContain(l => l.Contains("does not answer"));
    }

    /// <summary>
    ///     Opening does not wait, so that a wrong address shows at once. But connections that an earlier storage left in the pool,
    ///     and that died with a restart since, are not taken for a server that is away.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void Opening_FailsAtOnce_ButOutlivesDeadPooledConnections()
    {
        using var proxy = NewProxy();
        using (var first = Open(proxy))
            first.CreateNewStudy(new[] { StudyDirection.Minimize }, "before");

        proxy.Stop();
        proxy.Start();
        using (var second = Open(proxy))
            second.GetAllStudies().Should().HaveCount(1);

        proxy.Stop();
        using var log = new LogCapture();
        var clock = Stopwatch.StartNew();
        string reason = ((Action)(() => Open(proxy))).Should().Throw<Exception>().Which.Message;
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
        (reason + string.Join(' ', log.Lines)).Should().Contain($"127.0.0.1:{proxy.Port}", "MySQL's driver does not say which server it could not reach");
    }

    /// <summary>A refused password names the user and not the server, so the log says which one it was, once and without the password.</summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ARefusedPassword_IsLoggedWithTheServersAddress()
    {
        using var proxy = NewProxy();
        using var log = new LogCapture();
        ((Action)(() => _ = new RDBStorage(Provider, Through(proxy, "optuna", "not-the-password")))).Should().Throw<Exception>();
        string product = Provider == RdbProvider.PostgreSql ? "PostgreSQL" : "MySQL";
        log.Lines.Should().ContainSingle(l => l.StartsWith($"{product} at 127.0.0.1:{proxy.Port} could not be opened: "))
            .Which.Should().NotContain("not-the-password");
    }

    /// <summary>
    ///     A heartbeat on a pooled connection that died is written all the same, without a word; on a server that is away it
    ///     fails at once, since the heartbeat thread tries again by itself, and the log says that the server is away.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void AHeartbeat_TakesANewConnection_ButDoesNotWait()
    {
        using var log = new LogCapture();
        using var proxy = NewProxy();
        using var storage = Open(proxy, new EFCoreRdbOptions { HeartbeatInterval = 60 });
        int trial = storage.CreateNewTrial(storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "beat"));
        storage.RecordHeartbeat(trial);

        proxy.Stop();
        proxy.Start();
        storage.RecordHeartbeat(trial);
        log.Lines.Should().NotContain(l => l.Contains("does not answer"));

        proxy.Stop();
        var clock = Stopwatch.StartNew();
        storage.Invoking(s => s.RecordHeartbeat(trial)).Should().Throw<Exception>();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
        proxy.Start();
        storage.RecordHeartbeat(trial);
        log.Lines.Count(l => l.Contains("does not answer")).Should().Be(1);
        log.Lines.Count(l => l.Contains("answers again")).Should().Be(1);
    }

    /// <summary>
    ///     The answer to a commit is lost, and the commit was carried out: the next attempt finds its own row and does not do the
    ///     work a second time (DB-14).
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ALostAnswer_DoesNotRepeatTheWork()
    {
        using var proxy = NewProxy();
        using var storage = Open(proxy);

        var lost = proxy.Lose("commit");
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "mine");
        lost.Happened.Should().BeTrue();
        storage.GetAllStudies().Select(s => s.StudyId).Should().Equal(study);

        lost = proxy.Lose("commit");
        FrozenTrial created = storage.CreateNewTrialFull(study);
        lost.Happened.Should().BeTrue();
        storage.GetAllTrials(study).Select(t => (t.TrialId, t.Number)).Should().Equal((created.TrialId, 0));

        lost = proxy.Lose("commit");
        storage.SetTrialStateValues(created.TrialId, TrialState.Complete, new[] { 0.5 }).Should().BeTrue();
        lost.Happened.Should().BeTrue();
        storage.GetTrial(created.TrialId).Value.Should().Be(0.5);
        storage.Invoking(s => s.SetTrialStateValues(created.TrialId, TrialState.Complete, new[] { 0.6 }))
            .Should().Throw<UpdateFinishedTrialError>("a second result is still refused");

        int waiting = storage.CreateNewTrial(study, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        lost = proxy.Lose("commit");
        storage.SetTrialStateValues(waiting, TrialState.Running).Should().BeTrue("this worker took the enqueued trial");
        lost.Happened.Should().BeTrue();
        storage.SetTrialStateValues(waiting, TrialState.Running).Should().BeFalse("nobody can take it twice");

        lost = proxy.Lose("commit");
        storage.SetTrialParam(waiting, "x", 0.25, new OptunaSharp.Distributions.FloatDistribution(0, 1));
        lost.Happened.Should().BeTrue();
        storage.GetTrialParam(waiting, "x").Should().Be(0.25);

        lost = proxy.Lose("commit");
        storage.DeleteStudy(study);
        lost.Happened.Should().BeTrue();
        storage.GetAllStudies().Should().BeEmpty();
        storage.Invoking(s => s.DeleteStudy(study)).Should().Throw<NumSharp.KeyError>("a study that was gone before is an error");
    }

    /// <summary>
    ///     A commit that never reached the server is done again. What another worker did in between is not taken for this worker's
    ///     own: a trial that was failed meanwhile stays failed.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ALostCommit_IsRepeated_UnlessAnotherWorkerWasFaster()
    {
        using var proxy = NewProxy();
        using var storage = Open(proxy);
        using var other = OpenDirectly();
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "mine");

        var lost = proxy.Lose("commit", reached: false);
        int trial = storage.CreateNewTrial(study);
        lost.Happened.Should().BeTrue();
        storage.GetAllTrials(study).Should().ContainSingle().Which.TrialId.Should().Be(trial);

        lost = proxy.Lose("commit", reached: false);
        storage.SetTrialStateValues(trial, TrialState.Complete, new[] { 1.5 }).Should().BeTrue();
        lost.Happened.Should().BeTrue();
        storage.GetTrial(trial).Value.Should().Be(1.5);

        int second = storage.CreateNewTrial(study);
        lost = proxy.Lose("commit", reached: false,
            meanwhile: () => other.SetTrialStateValues(second, TrialState.Fail).Should().BeTrue());
        storage.Invoking(s => s.SetTrialStateValues(second, TrialState.Complete, new[] { 2.5 }))
            .Should().Throw<UpdateFinishedTrialError>();
        lost.Happened.Should().BeTrue();
        storage.GetTrial(second).State.Should().Be(TrialState.Fail);
    }

    /// <summary>After a failed commit the next worker can claim the same queue item in the same second.</summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void LostClaim_OneWorkerOwnsTheRunningTrial()
    {
        using var proxy = NewProxy();
        using var storage = Open(proxy);
        using var peer = OpenDirectly();
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "claim");
        int trial = storage.CreateNewTrial(study, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        Task<bool>? competing = null;
        var lost = proxy.Lose("commit", reached: false, meanwhile: () =>
        {
            competing = Task.Factory.StartNew(() => peer.SetTrialStateValues(trial, TrialState.Running),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            // A contender may itself wait for a recovering owner. In that case let the retry proceed.
            competing.Wait(TimeSpan.FromMilliseconds(500));
        });
        bool claimed = storage.SetTrialStateValues(trial, TrialState.Running);
        Assert.IsTrue(lost.Happened);
        Assert.IsNotNull(competing);
        bool otherClaimed = competing.WaitAsync(TimeSpan.FromSeconds(10)).GetAwaiter().GetResult();
        Assert.AreNotEqual(claimed, otherClaimed, "Only the worker that committed the claim may run the objective.");
        Assert.AreEqual(TrialState.Running, peer.GetTrial(trial).State);
    }

    /// <summary>A lost data connection and advisory session end the right to replay a pending write.</summary>
    /// <param name="enqueue">Drop the queued trial insert or the result insert.</param>
    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(false)]
    [DataRow(true)]
    public void DisconnectedWrite_CannotRestartWithoutItsOperationLock(bool enqueue)
    {
        using var proxy = NewProxy();
        using var storage = Open(proxy, new EFCoreRdbOptions { OutageTolerance = TimeSpan.FromSeconds(6) });
        using var peer = OpenDirectly();
        var study = Optuna.CreateStudy(storage: storage, studyName: "owner", sampler: new RandomSampler(7));
        if (!enqueue)
            study.Ask();
        var lost = proxy.Lose("insert", reached: false, meanwhile: proxy.Disconnect);
        Exception? failure = null;
        try
        {
            if (enqueue)
                study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 3.25 }, skipIfExists: true);
            else
                study.Tell(0, Math.BitIncrement(3.25));
        }
        catch (Exception error) { failure = error; }
        Assert.IsTrue(lost.Happened);
        var observer = Optuna.LoadStudy("owner", peer, sampler: new RandomSampler(9));
        Assert.AreEqual(enqueue ? 0 : 1, observer.Trials.Count, "A stale enqueue was retried.");
        if (!enqueue)
            Assert.AreEqual(TrialState.Running, observer.Trials[0].State, "A stale result was retried.");
        Assert.IsNotNull(failure);
        if (enqueue)
            observer.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 3.5 }, skipIfExists: true);
        else
            observer.Tell(0, 3.5);
        Assert.AreEqual(1, observer.Trials.Count);
    }

    /// <summary>Two finishes in the same timestamp window can have different objective bits.</summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void LostCommit_DoesNotReportAnotherWorkersObjectiveAsOurOwn()
    {
        using var proxy = NewProxy();
        using var storage = Open(proxy);
        using var peer = OpenDirectly();
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize, StudyDirection.Minimize }, "race");
        int trial = storage.CreateNewTrial(study);
        double winner = Math.BitIncrement(0.75);
        var lost = proxy.Lose("commit", reached: false, meanwhile: () =>
            peer.SetTrialStateValues(trial, TrialState.Complete, new[] { 1.0, winner }));
        var result = Record.Exception(() => storage.SetTrialStateValues(trial, TrialState.Complete, new[] { 1.0, 0.75 }));
        Assert.IsTrue(lost.Happened);
        Assert.AreEqual(winner, peer.GetTrial(trial).Values![1]);
        Assert.IsInstanceOfType<UpdateFinishedTrialError>(result);
    }

    /// <summary>
    ///     A server that has become read-only is the old primary of a failover: writes wait until they are accepted again (DB-11).
    ///     A storage that never wrote is told at once, because it is more likely connected to a replica by mistake.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void WritesRefusedDuringAFailover_AreWaitedFor()
    {
        using var storage = OpenDirectly();
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "failover");
        using var reader = OpenDirectly();
        ReadOnlyServer(true);
        try
        {
            reader.Invoking(s => s.CreateNewTrial(study)).Should().Throw<StorageInternalError>();
            reader.GetStudyNameFromId(study).Should().Be("failover");

            var clock = Stopwatch.StartNew();
            Task<int> trial = Task.Run(() => storage.CreateNewTrial(study));
            Thread.Sleep(1200);
            trial.IsCompleted.Should().BeFalse();
            ReadOnlyServer(false);
            trial.Wait(TimeSpan.FromSeconds(20)).Should().BeTrue();
            clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(1.1));
            storage.GetAllTrials(study).Should().ContainSingle();
        }
        finally
        {
            ReadOnlyServer(false);
        }
    }

    /// <summary>
    ///     The role's password is changed and its sessions are ended. A storage with a password provider asks for the new one and
    ///     goes on, also when the provider learns it a moment later than the server (DB-6); one with a fixed password fails at once.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ARotatedPassword_IsAskedForAgain()
    {
        using var setup = OpenDirectly(); // creates the tables
        CreateRole("rotating", "first");
        string secret = "first";
        int asked = 0;
        ValueTask<string> Provide(CancellationToken stop)
        {
            Interlocked.Increment(ref asked);
            return ValueTask.FromResult(Volatile.Read(ref secret));
        }

        using var proxy = NewProxy();
        using var rotating = new RDBStorage(Provider, Through(proxy, "rotating", "stale"),
            new EFCoreRdbOptions { PasswordProvider = Provide });
        using var secondWithTheSameProvider = new RDBStorage(Provider, Through(proxy, "rotating", "stale"),
            new EFCoreRdbOptions { PasswordProvider = Provide });
        using var fixedPassword = new RDBStorage(Provider, Through(proxy, "rotating", "first"));
        int study = rotating.CreateNewStudy(new[] { StudyDirection.Minimize }, "rotated");
        fixedPassword.CreateNewTrial(study);
        asked.Should().BeLessThan(6, "the provider is asked for new connections, not for every operation");

        ChangePassword("rotating", "second");
        proxy.Stop(); // ends the sessions
        proxy.Start();

        var clock = Stopwatch.StartNew();
        fixedPassword.Invoking(s => s.CreateNewTrial(study)).Should().Throw<StorageInternalError>();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10), "a fixed password does not become right by waiting");

        _ = Task.Delay(1000).ContinueWith(_ => Volatile.Write(ref secret, "second"), TaskScheduler.Default);
        rotating.CreateNewTrial(study);
        Volatile.Read(ref secret).Should().Be("second");
        rotating.GetAllTrials(study).Should().HaveCount(2);
        Optuna.LoadStudy("rotated", rotating).Tell(1, Math.BitIncrement(2.0)).Value.Should().Be(Math.BitIncrement(2.0));

        ((Action)(() => _ = new RDBStorage(Provider, Through(proxy, "rotating", "first")))).Should().Throw<Exception>("opening checks the password");
    }

    /// <summary>
    ///     A provider that throws is a service with an outage of its own: the next call may succeed. While a storage is opened its
    ///     exception shows.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void APasswordProviderThatFails_IsAskedAgain()
    {
        using var setup = OpenDirectly();
        CreateRole("vaulted", "secret");
        int failures = 0; // how many of the next calls fail
        Func<CancellationToken, ValueTask<string>> provide = _ => Interlocked.Decrement(ref failures) >= 0
            ? throw new TimeoutException("the vault does not answer")
            : ValueTask.FromResult("secret");
        using var proxy = NewProxy();
        using var storage = new RDBStorage(Provider, Through(proxy, "vaulted"), new EFCoreRdbOptions { PasswordProvider = provide });
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "vault");

        Volatile.Write(ref failures, 3);
        proxy.Stop();
        proxy.Start();
        storage.CreateNewTrial(study);
        Volatile.Read(ref failures).Should().BeLessThan(0, "the provider was asked until it answered");

        Volatile.Write(ref failures, 1000);
        proxy.Stop();
        proxy.Start();
        ((Action)(() => _ = new RDBStorage(Provider, Through(proxy, "vaulted"), new EFCoreRdbOptions { PasswordProvider = provide })))
            .Should().Throw<Exception>().Which.ToString().Should().Contain("the vault does not answer");
    }

    /// <summary>
    ///     A process may open a storage for each of many passwords or providers. On .NET 8 EF Core threw from the 20th on, in
    ///     every storage of the process (DB-6).
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ManyPasswordProviders_DoNotBreakTheProcess()
    {
        string password = Provider == RdbProvider.PostgreSql
            ? new NpgsqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider)).Password!
            : new MySqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider)).Password;
        for (int i = 0; i < 25; i++)
        {
            int n = i; // captured, so that every delegate is a different one
            using var storage = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider), new EFCoreRdbOptions
            {
                PasswordProvider = _ => ValueTask.FromResult(n >= 0 ? password : ""),
                ConfigureConnectionString = b => b["Maximum Pool Size"] = 1,
            });
            storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "p" + n.ToString(CultureInfo.InvariantCulture));
        }
        using var last = OpenDirectly();
        last.GetAllStudies().Should().HaveCount(25);
    }

    /// <summary>
    ///     A fleet of workers opens an empty database at the same moment: one creates the tables, and the others find them. Several
    ///     rounds, because the workers have to meet between the look for the tables and their creation.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void AFleetThatOpensAnEmptyDatabase_CreatesTheSchemaOnce()
    {
        for (int round = 0; round < 8; round++)
        {
            EFCoreDbSession.Reset(Provider);
            var failures = new ConcurrentQueue<Exception>();
            using var together = new Barrier(16);
            Thread[] workers = Enumerable.Range(0, 16).Select(_ => new Thread(() =>
            {
                try
                {
                    together.SignalAndWait();
                    using var storage = OpenDirectly();
                    storage.GetAllStudies().Should().BeEmpty();
                }
                catch (Exception e)
                {
                    failures.Enqueue(e);
                }
            })).ToArray();
            foreach (Thread worker in workers)
                worker.Start();
            foreach (Thread worker in workers)
                worker.Join();
            failures.Should().BeEmpty("round {0}", round);
        }
    }

    /// <summary>
    ///     An administrator creates the tables, and the workers' role may only read and write rows, or only read (DB-3). Before,
    ///     opening sent every CREATE TABLE and failed.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ARoleThatMayNotCreate_OpensAnExistingSchema()
    {
        using var admin = OpenDirectly();
        int study = admin.CreateNewStudy(new[] { StudyDirection.Minimize }, "granted");
        CreateRole("clerk", "clerk", mayCreate: false);
        CreateRole("guest", "guest", mayCreate: false, mayWrite: false);

        using var proxy = NewProxy();
        using (var clerk = new RDBStorage(Provider, Through(proxy, "clerk", "clerk")))
        {
            Optuna.LoadStudy("granted", clerk, new RandomSampler(0)).Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 2);
            clerk.GetAllTrials(study).Should().HaveCount(2);
        }
        using (var guest = new RDBStorage(Provider, Through(proxy, "guest", "guest")))
        {
            Optuna.LoadStudy("granted", guest).BestValue.Should().BeInRange(0, 1);
            guest.Invoking(s => s.CreateNewTrial(study)).Should().Throw<StorageInternalError>();
        }

        // With a table missing it has to be created, and the server's refusal says which right is needed.
        EFCoreDbSession.Reset(Provider);
        ((Action)(() => _ = new RDBStorage(Provider, Through(proxy, "clerk", "clerk")))).Should().Throw<Exception>()
            .Which.ToString().Should().ContainAny("permission denied", "command denied");
    }

    /// <summary>Makes the whole server refuse or accept writes, as a demoted primary does.</summary>
    /// <param name="on">Whether writes are refused.</param>
    protected abstract void ReadOnlyServer(bool on);

    /// <summary>Creates a login with rights on Optuna's tables, replacing one of that name.</summary>
    /// <param name="name">The role.</param>
    /// <param name="password">Its password.</param>
    /// <param name="mayCreate">Whether it may create tables.</param>
    /// <param name="mayWrite">Whether it may change rows.</param>
    protected abstract void CreateRole(string name, string password, bool mayCreate = true, bool mayWrite = true);

    /// <summary>Gives a login another password; its sessions go on.</summary>
    /// <param name="name">The role.</param>
    /// <param name="password">The new password.</param>
    protected abstract void ChangePassword(string name, string password);
}

/// <summary>The outage suite on PostgreSQL, and what concerns PostgreSQL alone: several Optuna schemas in one database.</summary>
[TestClass]
public sealed class PostgreSqlOutageTests : EFCoreOutageTestsBase
{
    /// <inheritdoc />
    protected override RdbProvider Provider => RdbProvider.PostgreSql;

    /// <inheritdoc />
    protected override void ReadOnlyServer(bool on) => Admin(
        "SET default_transaction_read_only = off",
        on ? "ALTER SYSTEM SET default_transaction_read_only = on" : "ALTER SYSTEM RESET default_transaction_read_only",
        "SELECT pg_reload_conf()",
        "SELECT pg_sleep(0.2)"); // the sessions take the new setting over a moment later

    /// <inheritdoc />
    protected override void CreateRole(string name, string password, bool mayCreate = true, bool mayWrite = true)
    {
        Admin($"DO $$ BEGIN IF EXISTS (SELECT FROM pg_roles WHERE rolname = '{name}') THEN EXECUTE 'DROP OWNED BY {name}'; EXECUTE 'DROP ROLE {name}'; END IF; END $$",
            $"CREATE ROLE {name} LOGIN PASSWORD '{password}'",
            $"GRANT USAGE{(mayCreate ? ", CREATE" : "")} ON SCHEMA public TO {name}",
            $"GRANT SELECT{(mayWrite ? ", INSERT, UPDATE, DELETE" : "")} ON ALL TABLES IN SCHEMA public TO {name}",
            $"GRANT SELECT{(mayWrite ? ", USAGE" : "")} ON ALL SEQUENCES IN SCHEMA public TO {name}");
    }

    /// <inheritdoc />
    protected override void ChangePassword(string name, string password) => Admin($"ALTER ROLE {name} PASSWORD '{password}'");

    private static string InSchema(string searchPath)
        => new NpgsqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(RdbProvider.PostgreSql)) { SearchPath = searchPath }.ConnectionString;

    private static double Work(RDBStorage storage, string name)
    {
        var study = Optuna.CreateStudy(storage: storage, studyName: name, sampler: new RandomSampler(0), loadIfExists: true);
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 0.75 });
        study.Optimize(t =>
        {
            t.Report(1, 1);
            return t.SuggestFloat("x", 0, 1);
        }, nTrials: 2);
        study.Trials.Should().OnlyContain(t => t.State == TrialState.Complete);
        return study.BestValue;
    }

    /// <summary>
    ///     Two teams keep Optuna in a schema each of one database, and a third one is in <c>public</c> (DB-2). Creating the second
    ///     schema failed with "type studydirection does not exist"; with both in place every new process failed, in either schema.
    ///     A schema's name may need quoting.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void SeveralOptunaSchemasInOneDatabase_WorkSideBySide()
    {
        string[] schemas = { "team_a", "Team-B", "public" };
        Admin("DROP SCHEMA IF EXISTS team_a CASCADE", "DROP SCHEMA IF EXISTS \"Team-B\" CASCADE",
            "CREATE SCHEMA team_a", "CREATE SCHEMA \"Team-B\"");
        try
        {
            for (int round = 0; round < 2; round++)
            {
                foreach (string schema in schemas)
                {
                    // The second round opens every schema again when all three exist, which is what a new process meets.
                    using var storage = new RDBStorage(RdbProvider.PostgreSql, InSchema("\"" + schema + "\""));
                    Work(storage, "study of " + schema).Should().BeInRange(0, 1);
                    storage.GetAllStudies().Should().ContainSingle();
                }
            }

            // The user's own data source, mapped to the schema. On .NET 10 the bare names do as well, since the storage tells EF
            // Core the schema; Npgsql's EF Core 8 provider has nothing else to go by.
            var named = new NpgsqlDataSourceBuilder(InSchema("team_a"));
            RDBStorage.MapOptunaEnums(named, "team_a");
            using (var storage = new RDBStorage(named.Build(), ownsDataSource: true))
                Work(storage, "study of team_a");
#if !NET8_0
            var bare = new NpgsqlDataSourceBuilder(InSchema("team_a"));
            RDBStorage.MapOptunaEnums(bare);
            using (var storage = new RDBStorage(bare.Build(), ownsDataSource: true))
                Work(storage, "study of team_a");
#endif
        }
        finally
        {
            Admin("DROP SCHEMA IF EXISTS team_a CASCADE", "DROP SCHEMA IF EXISTS \"Team-B\" CASCADE");
        }
    }

    /// <summary>
    ///     A schema earlier in the search path gets its own tables while the process runs. Storages opened from then on use them,
    ///     as every other client does, and so need the types of that schema.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void ASchemaThatAppearsLater_IsNoticedByTheNextStorage()
    {
        Admin("DROP SCHEMA IF EXISTS late CASCADE", "CREATE SCHEMA late");
        try
        {
            using (var first = new RDBStorage(RdbProvider.PostgreSql, InSchema("public")))
                Work(first, "public");
            using (var both = new RDBStorage(RdbProvider.PostgreSql, InSchema("late,public")))
                both.GetAllStudies().Should().ContainSingle("the tables of public are found through the search path");
            using (var own = new RDBStorage(RdbProvider.PostgreSql, InSchema("late")))
                own.GetAllStudies().Should().BeEmpty();
            using (var both = new RDBStorage(RdbProvider.PostgreSql, InSchema("late,public")))
            {
                both.GetAllStudies().Should().BeEmpty("the tables of late come first now");
                Work(both, "late");
            }
        }
        finally
        {
            Admin("DROP SCHEMA IF EXISTS late CASCADE");
        }
    }

    /// <summary>The suite's address with two hosts, both of them the container, asking for the one that can be written to.</summary>
    /// <param name="application">Tells this address from the other tests', so that no data source is shared with them.</param>
    /// <returns>The connection string.</returns>
    private static string TwoHosts(string application)
    {
        var csb = new NpgsqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(RdbProvider.PostgreSql))
        {
            ApplicationName = application, TargetSessionAttributes = "read-write",
        };
        csb.Host = string.Create(CultureInfo.InvariantCulture, $"{csb.Host}:{csb.Port},{csb.Host}:{csb.Port}");
        return csb.ConnectionString;
    }

    /// <summary>
    ///     An address with several hosts, the usual form for a cluster without a virtual address, on a database that has no
    ///     tables yet. Npgsql reads the types of each host once, here before they exist, and the first study failed with "the
    ///     data type name 'studydirection' isn't present in your database"; the next start of the program worked, which is how
    ///     the first check of DB-9 missed it.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void SeveralHosts_CreateTheTablesAndUseThem()
    {
        using (var storage = new RDBStorage(RdbProvider.PostgreSql, TwoHosts("hosts-empty")))
            Work(storage, "first");

        // Once more in the same process, whose data source for this address has seen the database with other types.
        EFCoreDbSession.Reset(Provider);
        using (var storage = new RDBStorage(RdbProvider.PostgreSql, TwoHosts("hosts-empty")))
            Work(storage, "again");
    }

    /// <summary>
    ///     A host that the worker asked before the tables existed becomes the one in use later: a standby that lagged behind
    ///     when the first worker created the tables, and that takes over after a failover.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void AHostSeenBeforeTheTablesExisted_ServesTheWorkerLater()
    {
        using OutageProxy primary = NewProxy(), standby = NewProxy();
        var csb = new NpgsqlConnectionStringBuilder(Through(primary)) { ApplicationName = "hosts-late" };
        csb.Host = string.Create(CultureInfo.InvariantCulture, $"127.0.0.1:{primary.Port},127.0.0.1:{standby.Port}");
        using var storage = new RDBStorage(RdbProvider.PostgreSql, csb.ConnectionString);
        Work(storage, "on the primary");

        EFCoreDbSession.Reset(Provider);
        primary.Stop();
        storage.Invoking(s => s.GetAllStudies()).Should().Throw<Exception>("the standby has no tables at this moment");
        OpenDirectly().Dispose(); // creates them again

        Work(storage, "on the standby");
        storage.GetAllStudies().Should().ContainSingle();
    }

    /// <summary>
    ///     A data source with several hosts that the application built cannot be replaced by the storage. On the database's very
    ///     first use the storage creates the tables and then says what to do; a new data source works.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void SeveralHosts_InTheApplicationsDataSource_SayWhatToDoOnce()
    {
        NpgsqlDataSource Build()
        {
            var csb = new NpgsqlConnectionStringBuilder(TwoHosts("hosts-own")) { TargetSessionAttributes = null };
            var builder = new NpgsqlDataSourceBuilder(csb.ConnectionString);
            RDBStorage.MapOptunaEnums(builder);
            return builder.BuildMultiHost().WithTargetSession(TargetSessionAttributes.ReadWrite);
        }

        using (NpgsqlDataSource first = Build())
            ((Action)(() => _ = new RDBStorage(first))).Should().Throw<InvalidOperationException>()
                .WithMessage("*tables are in place*Build a new data source*");
        using var storage = new RDBStorage(Build(), ownsDataSource: true);
        Work(storage, "mine");
    }
}

/// <summary>The outage suite on MySQL, and what concerns MySQL alone: servers without strict mode, and data sources.</summary>
[TestClass]
public sealed class MySqlOutageTests : EFCoreOutageTestsBase
{
    /// <inheritdoc />
    protected override RdbProvider Provider => RdbProvider.MySql;

    /// <inheritdoc />
    protected override void ReadOnlyServer(bool on)
        => Admin(on ? "SET GLOBAL super_read_only = 1" : "SET GLOBAL super_read_only = 0", on ? "DO 0" : "SET GLOBAL read_only = 0");

    /// <inheritdoc />
    protected override void CreateRole(string name, string password, bool mayCreate = true, bool mayWrite = true)
        => Admin($"DROP USER IF EXISTS '{name}'@'%'", $"CREATE USER '{name}'@'%' IDENTIFIED BY '{password}'",
            $"GRANT SELECT{(mayWrite ? ", INSERT, UPDATE, DELETE" : "")}{(mayCreate ? ", CREATE, INDEX, REFERENCES" : "")} ON optuna.* TO '{name}'@'%'");

    /// <inheritdoc />
    protected override void ChangePassword(string name, string password) => Admin($"ALTER USER '{name}'@'%' IDENTIFIED BY '{password}'");

    /// <summary>
    ///     On a server without strict mode, as Amazon Aurora MySQL 3 starts, a value above 65,535 bytes was cut and stored, and
    ///     from then on nobody could load the study (DB-12). It is refused now, and the study stays readable. The option turns the
    ///     protection off.
    /// </summary>
    [TestMethod]
    [TestCategory("Integration")]
    public void AServerWithoutStrictMode_RefusesAValueThatDoesNotFit()
    {
        using DbConnection admin = AdminConnection();
        using DbCommand ask = admin.CreateCommand();
        ask.CommandText = "SELECT @@GLOBAL.sql_mode";
        string before = (string)ask.ExecuteScalar()!;
        string tooLong = new('a', 70_000), fits = new('b', 65_000);
        try
        {
            Admin("SET GLOBAL sql_mode = ''");
            using (var storage = OpenDirectly())
            {
                int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "strict");
                storage.Invoking(s => s.SetStudyUserAttr(study, "long", tooLong)).Should().Throw<StorageInternalError>()
                    .WithMessage("*exceeding max length. ");
                storage.SetStudyUserAttr(study, "long", fits);
                storage.GetStudyUserAttrs(study)["long"].Should().Be(fits);
                Optuna.LoadStudy("strict", storage).UserAttrs.Should().ContainKey("long");
            }
            using (var unprotected = new RDBStorage(Provider, EFCoreDbSession.ConnectionString(Provider),
                       new EFCoreRdbOptions { EnforceStrictMode = false }))
            {
                int study = unprotected.CreateNewStudy(new[] { StudyDirection.Minimize }, "cut");
                unprotected.SetStudyUserAttr(study, "long", tooLong);
                unprotected.Invoking(s => s.GetStudyUserAttrs(study)).Should().Throw<Exception>("the server kept the part that fits");
            }
        }
        finally
        {
            Admin($"SET GLOBAL sql_mode = '{before}'");
        }
    }

    /// <summary>Which modes count as strict; the mode is only set where none of them is there.</summary>
    /// <param name="mode">The server's mode.</param>
    /// <param name="strict">Whether it refuses values that do not fit.</param>
    [TestMethod]
    [DataRow("", false)]
    [DataRow("NO_ENGINE_SUBSTITUTION", false)]
    [DataRow("ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES,NO_ZERO_DATE", true)]
    [DataRow("STRICT_ALL_TABLES", true)]
    [DataRow("TRADITIONAL", true)]
    public void StrictModes_AreRecognized(string mode, bool strict) => MySqlStrictMode.IsStrict(mode).Should().Be(strict);

    /// <summary>
    ///     A <see cref="MySqlDataSource" /> of the application: its password provider is used, and the storage closes it only when
    ///     it was handed over. One without the two flags that EF Core's provider needs is refused with a message that names them.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    [TestCategory("Integration")]
    public async Task ADataSourceOfTheApplication_IsUsedAndDisposedOnlyWhenOwned()
    {
        var csb = new MySqlConnectionStringBuilder(EFCoreDbSession.ConnectionString(Provider)) { AllowUserVariables = true, UseAffectedRows = false };
        string password = csb.Password;
        csb.Password = "";
        MySqlDataSource Build() => new MySqlDataSourceBuilder(csb.ConnectionString)
            .UsePeriodicPasswordProvider((_, _) => ValueTask.FromResult(password), TimeSpan.FromMinutes(1), TimeSpan.FromSeconds(1)).Build();

        await using MySqlDataSource mine = Build();
        using (var storage = new RDBStorage(mine, new EFCoreRdbOptions { OutageTolerance = TimeSpan.Zero }))
        {
            var study = Optuna.CreateStudy(storage: storage, studyName: "mine");
            var trial = study.Ask();
            study.Tell(trial, Math.BitIncrement(1.0)).Value.Should().Be(Math.BitIncrement(1.0));
        }
        await using (var conn = await mine.OpenConnectionAsync())
            conn.State.Should().Be(System.Data.ConnectionState.Open);

        MySqlDataSource given = Build();
        using (var storage = new RDBStorage(given, ownsDataSource: true))
            storage.GetAllStudies().Should().ContainSingle();
        given.Invoking(d => d.OpenConnection()).Should().Throw<ObjectDisposedException>();

        await using var bare = new MySqlDataSource(EFCoreDbSession.ConnectionString(Provider));
        ((Action)(() => _ = new RDBStorage(bare))).Should().Throw<InvalidOperationException>().WithMessage("*AllowUserVariables*");
    }
}
