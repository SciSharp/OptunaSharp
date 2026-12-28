using System;
using System.Data.Common;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using MySqlConnector;
using Npgsql;
using OptunaSharp.Collections;
using OptunaSharp.Storages.EFCore;
using RDBStorage = OptunaSharp.Storages.EFCore.RDBStorage;

namespace OptunaSharp.Tests.Storage;

public abstract partial class EFCoreOutageTestsBase
{
    [TestMethod, TestCategory("Integration")]
    public void TransientCredentials_OnlyOverlappingConnectionsShareOneLookup()
    {
        string connection = EFCoreDbSession.ConnectionString(Provider);
        string secret = Provider == RdbProvider.PostgreSql
            ? new NpgsqlConnectionStringBuilder(connection).Password!
            : new MySqlConnectionStringBuilder(connection).Password;
        int calls = 0;
        using var ready = new ManualResetEventSlim();
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        async ValueTask<string> Provide(CancellationToken stop)
        {
            Interlocked.Increment(ref calls);
            ready.Set();
            await release.Task.WaitAsync(stop);
            return secret;
        }

        using DbDataSource source = Provider == RdbProvider.PostgreSql
            ? RdbDataSources.BuildPostgres(new NpgsqlConnectionStringBuilder(connection) { Pooling = false }.ConnectionString, Provide, default)
            : RdbDataSources.SharedMySql(new MySqlConnectionStringBuilder(connection) { Pooling = false }.ConnectionString, Provide);

        void Connect()
        {
            using var opened = source.OpenConnection();
        }
        using var start = new Barrier(4);
        Task[] workers = Enumerable.Range(0, 4).Select(_ => Task.Factory.StartNew(() =>
        {
            Assert.IsTrue(start.SignalAndWait(TimeSpan.FromSeconds(10)));
            Connect();
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
        try
        {
            Assert.IsTrue(ready.Wait(TimeSpan.FromSeconds(5)));
            SpinWait.SpinUntil(() => Volatile.Read(ref calls) > 1, 500);
        }
        finally { release.TrySetResult(); }
        Task.WaitAll(workers);
        Assert.AreEqual(1, calls);
        Connect();
        Assert.AreEqual(2, calls, "A finished password must not become a cache.");
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void TransientStartup_PasswordLookupCannotOutliveStartup()
    {
        using var existing = OpenDirectly();
        using var route = NewProxy();
        int entered = 0;
        using var cancelled = new ManualResetEventSlim();
        async System.Threading.Tasks.ValueTask<string> Password(CancellationToken token)
        {
            Interlocked.Increment(ref entered);
            using var notice = token.Register(cancelled.Set);
            await Task.Delay(4000, token);
            return "irrelevant";
        }
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var error = Record.Exception(() => Open(route, new EFCoreRdbOptions { PasswordProvider = Password }).Dispose());
        Assert.IsNotNull(error);
        Assert.AreEqual(1, entered);
        Assert.IsTrue(cancelled.Wait(TimeSpan.FromSeconds(1)), "Provider never received cancellation.");
        Assert.IsTrue(timer.Elapsed < TimeSpan.FromSeconds(3), "Waiting for credentials held the caller past the deadline.");
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void TransientStartup_ReachesWriterAfterBriefRouteLoss()
    {
        using var existing = OpenDirectly();
        int id = existing.CreateNewStudy(new[] { StudyDirection.Minimize }, "brief");
        using var route = NewProxy();
        route.StopFor(TimeSpan.FromMilliseconds(320));
        using var storage = Open(route);
        Assert.AreEqual(id, storage.GetStudyIdFromName("brief"));
        Assert.AreEqual(1, storage.GetAllStudies().Count);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void SessionProxy_VirtualSessionIdCanPublishUnderItsRealLock()
    {
        using var reader = OpenDirectly();
        using var proxy = NewProxy();
        proxy.SessionProxy = Provider;
        using var writer = Open(proxy);
        var study = Optuna.CreateStudy(storage: writer, studyName: "session");
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 0.25 });
        var trial = study.Ask();
        Assert.AreEqual(0.25, trial.SuggestFloat("x", 0, 1));
        double value = Math.BitIncrement(0.25);
        study.Tell(trial, value);
        var saved = Optuna.LoadStudy("session", reader).Trials.Single();
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(saved.Value!.Value));
    }

    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(false)]
    [DataRow(true)]
    public void DatabaseFence_PausedRetiredSamplerCannotStrandSuccessor(bool rerouted)
    {
        InstallFence();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var writer = Fenced();
        var paused = new ElectionSampler(() =>
        {
            entered.Set();
            release.Wait(TimeSpan.FromSeconds(20));
        });
        var old = Optuna.CreateStudy(storage: writer, studyName: "handoff", sampler: paused);
        old.Ask();
        var stale = Task.Factory.StartNew(() => Record.Exception(() => old.Tell(0, 7.5)),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(8)));
            Admin(Rotate);
            using var proxy = NewProxy();
            using var current = rerouted ? Open(proxy, new EFCoreRdbOptions { DatabaseFenceToken = 42 }) : Fenced(42);
            var study = Optuna.LoadStudy("handoff", current);
            double value = Math.BitIncrement(5.25);
            var winner = Task.Factory.StartNew(() => study.Tell(0, value),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            bool finished = winner.Wait(TimeSpan.FromSeconds(5));
            release.Set();
            var result = winner.WaitAsync(TimeSpan.FromSeconds(8)).GetAwaiter().GetResult();
            Assert.IsTrue(finished, "The new term was waiting for a retired sampler to return.");
            Assert.AreEqual(value, result.Value);
        }
        finally
        {
            release.Set();
            stale.WaitAsync(TimeSpan.FromSeconds(8)).GetAwaiter().GetResult();
        }
        Assert.IsInstanceOfType<InvalidOperationException>(stale.Result);
        using var observer = Fenced(42);
        var saved = Optuna.LoadStudy("handoff", observer).Trials.Single();
        Assert.AreEqual(Math.BitIncrement(5.25), saved.Value);
    }

    [TestMethod]
    [TestCategory("Integration")]
    [DataRow(false)]
    [DataRow(true)]
    public void DatabaseFence_RetiredHandleCannotResumeOnAnOlderRoute(bool useManager)
    {
        InstallFence();
        using var relay = NewProxy();
        string term = "writer/41";
        using var old = Open(relay, new EFCoreRdbOptions
        {
            DatabaseFenceToken = 41,
            PrimaryEpochProvider = useManager ? (_, _) => term : null
        });
        int id = old.CreateNewStudy(new[] { StudyDirection.Minimize }, "stale-route");
        Admin(Rotate);
        term = "writer/42";
        Assert.ThrowsExactly<InvalidOperationException>(() => old.GetStudyUserAttrs(id));
        // Model an endpoint returning the pre-election image after the client saw the new one.
        relay.Disconnect();
        term = "writer/41";
        Admin("UPDATE optunasharp_write_fence SET token = 41 WHERE fence_id = 1");
        Assert.IsInstanceOfType<InvalidOperationException>(Record.Exception(() => old.SetStudyUserAttr(id, "stale", true)));
        using var observer = OpenDirectly();
        Assert.IsFalse(observer.GetStudyUserAttrs(id).ContainsKey("stale"));
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_HeartbeatCannotCommitAcrossRotation()
    {
        InstallFence();
        using var relay = NewProxy();
        using var old = Open(relay, new EFCoreRdbOptions { DatabaseFenceToken = 41, HeartbeatInterval = 1 });
        int id = old.CreateNewStudy(new[] { StudyDirection.Minimize }, "heartbeat");
        int trial = old.CreateNewTrial(id);
        relay.BeforeForward("insert", () => Admin(Rotate));
        var error = Record.Exception(() => old.RecordHeartbeat(trial));
        using var admin = AdminConnection();
        using var count = admin.CreateCommand();
        count.CommandText = "SELECT COUNT(*) FROM trial_heartbeats";
        Assert.AreEqual(0L, Convert.ToInt64(count.ExecuteScalar()));
        Assert.IsInstanceOfType<InvalidOperationException>(error);
        using var next = Fenced(42);
        next.RecordHeartbeat(trial);
        Assert.AreEqual(1L, Convert.ToInt64(count.ExecuteScalar()));
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_FencedWorkersDoNotBootstrapMissingMetadata()
    {
        InstallFence();
        Admin("DELETE FROM alembic_version");
        Assert.ThrowsExactly<InvalidOperationException>(() => Fenced().Dispose());
        using var admin = AdminConnection();
        using var count = admin.CreateCommand();
        count.CommandText = "SELECT COUNT(*) FROM alembic_version";
        Assert.AreEqual(0L, Convert.ToInt64(count.ExecuteScalar()));
    }

    private const string Rotate = "UPDATE optunasharp_write_fence SET token = 42 WHERE fence_id = 1 AND token = 41";
    private bool _installedFence;

    private void InstallFence()
    {
        using var installer = OpenDirectly();
        Admin("CREATE TABLE optunasharp_write_fence (fence_id INTEGER PRIMARY KEY, token BIGINT NOT NULL)" +
              (Provider == RdbProvider.MySql ? " ENGINE=InnoDB" : ""));
        _installedFence = true;
        Admin("INSERT INTO optunasharp_write_fence VALUES (1, 41)");
    }

    /// <summary>Removes only the test's operator-managed table.</summary>
    [TestCleanup]
    public void RemoveFence()
    {
        if (_installedFence)
            Admin("DROP TABLE optunasharp_write_fence");
    }

    private RDBStorage Fenced(long token = 41)
        => new(Provider, EFCoreDbSession.ConnectionString(Provider), new EFCoreRdbOptions { DatabaseFenceToken = token });

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_RotationCannotPassACommitAlreadyOnTheWire()
    {
        InstallFence();
        using var proxy = NewProxy();
        using var writer = Open(proxy, new EFCoreRdbOptions { DatabaseFenceToken = 41 });
        using var peer = Fenced();
        int first = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "first");
        int other = peer.CreateNewStudy(new[] { StudyDirection.Minimize }, "peer");
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        proxy.BeforeForward("commit", () =>
        {
            entered.Set();
            release.Wait(TimeSpan.FromSeconds(15));
        });
        var pending = Task.Factory.StartNew(() => writer.SetStudyUserAttr(first, "saved", 7),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(8)), "COMMIT did not reach the relay.");
            peer.SetStudyUserAttr(other, "independent", 9);
            using var admin = AdminConnection();
            using var transaction = admin.BeginTransaction();
            using var command = admin.CreateCommand();
            command.Transaction = transaction;
            command.CommandText = "SELECT token FROM optunasharp_write_fence WHERE fence_id = 1 FOR UPDATE NOWAIT";
            var conflict = Record.Exception(() => command.ExecuteScalar());
            Assert.IsTrue(conflict is PostgresException { SqlState: "55P03" } or MySqlException { Number: 3572 or 1205 },
                $"A rotator could overtake an in-flight commit. Expected a lock conflict, got {conflict}.");
        }
        finally
        {
            release.Set();
            pending.WaitAsync(TimeSpan.FromSeconds(8)).GetAwaiter().GetResult();
        }
        Admin(Rotate);
        using var next = Fenced(42);
        Assert.AreEqual(7L, next.GetStudyUserAttrs(first)["saved"]);
        Assert.AreEqual(9L, next.GetStudyUserAttrs(other)["independent"]);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_StaleAuthorityCannotPublishAfterRotation()
    {
        InstallFence();
        using var proxy = NewProxy();
        bool rotate = false;
        using var writer = Open(proxy, new EFCoreRdbOptions
        {
            DatabaseFenceToken = 41,
            PrimaryEpochProvider = (_, tx) =>
            {
                if (tx is not null && rotate)
                {
                    rotate = false;
                    Admin(Rotate);
                }
                return "cached/41";
            }
        });
        int id = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "late");
        rotate = true;
        var error = Record.Exception(() => writer.SetStudyUserAttr(id, "retired", true));
        Assert.IsFalse(rotate);
        using var next = Fenced(42);
        Assert.IsFalse(next.GetStudyUserAttrs(id).ContainsKey("retired"));
        Assert.IsInstanceOfType<InvalidOperationException>(error, error?.ToString());
        next.SetStudyUserAttr(id, "current", true);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_ReconnectCannotReplayIntoANewTerm()
    {
        InstallFence();
        using var proxy = NewProxy();
        using var writer = Open(proxy, new EFCoreRdbOptions { DatabaseFenceToken = 41 });
        int id = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "replay");
        var loss = proxy.Lose("commit", reached: false, meanwhile: () => Admin(Rotate));
        var error = Record.Exception(() => writer.SetStudyUserAttr(id, "replayed", true));
        Assert.IsTrue(loss.Happened);
        using var next = Fenced(42);
        Assert.IsFalse(next.GetStudyUserAttrs(id).ContainsKey("replayed"));
        Assert.IsNotNull(error);
        Assert.IsInstanceOfType<InvalidOperationException>(Record.Exception(() => writer.GetStudyUserAttrs(id)));
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_RotatorDoesNotStrandWritersOrPoisonTheNextAttempt()
    {
        InstallFence();
        using var writer = Fenced();
        int id = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "pending");
        using var admin = AdminConnection();
        using var transaction = admin.BeginTransaction();
        using var command = admin.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = Rotate;
        Assert.AreEqual(1, command.ExecuteNonQuery());
        var pending = Task.Factory.StartNew(() => Record.Exception(() => writer.SetStudyUserAttr(id, "pending", true)),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        bool completed = pending.Wait(TimeSpan.FromSeconds(4));
        transaction.Rollback();
        var failure = pending.WaitAsync(TimeSpan.FromSeconds(6)).GetAwaiter().GetResult();
        Assert.IsTrue(completed, "Writer waited for a stalled election.");
        Assert.IsInstanceOfType<InvalidOperationException>(failure);
        Assert.IsFalse(writer.GetStudyUserAttrs(id).ContainsKey("pending"));
        writer.SetStudyUserAttr(id, "resumed", true);
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void DatabaseFence_NoImplicitEnrollmentOrMissingRowFallback()
    {
        InstallFence();
        if (Provider == RdbProvider.MySql)
        {
            Admin("ALTER TABLE optunasharp_write_fence ENGINE=MyISAM");
            Assert.ThrowsExactly<InvalidOperationException>(() => Fenced().Dispose());
            Admin("ALTER TABLE optunasharp_write_fence ENGINE=InnoDB");
        }
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => Fenced(0).Dispose());
        Assert.ThrowsExactly<InvalidOperationException>(() => Fenced(42).Dispose());
        using var writer = Fenced();
        Admin("DELETE FROM optunasharp_write_fence");
        Assert.ThrowsExactly<InvalidOperationException>(() => writer.CreateNewStudy(new[] { StudyDirection.Minimize }));
        Assert.ThrowsExactly<InvalidOperationException>(() => Fenced().Dispose());
    }

    [TestMethod]
    [TestCategory("Integration")]
    public void ElectionQueue_RetiredWaiterLeavesWhileOwnerIsStillBusy()
    {
        string term = "active";
        using var reached = new ManualResetEventSlim();
        using var owner = OpenDirectly();
        using var proxy = NewProxy();
        using var worker = Open(proxy, new EFCoreRdbOptions
        {
            PrimaryEpochProvider = (connection, _) =>
            {
                string seen = Volatile.Read(ref term);
                if (connection.ConnectionString.Contains("OptunaSharp-operations", StringComparison.Ordinal))
                    reached.Set();
                return seen;
            }
        });
        var sampler = new ElectionSampler();
        var study = Optuna.CreateStudy(storage: worker, studyName: "blocked", sampler: sampler);
        int trial = study.Ask().TrialId;
        Task<Exception?> pending;
        bool retired;
        using (owner.AcquireOperation("tell", trial, default))
        {
            pending = Task.Factory.StartNew(() => Record.Exception(() => study.Tell(0, 7.25)),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(reached.Wait(TimeSpan.FromSeconds(8)));
            Assert.IsFalse(pending.Wait(TimeSpan.FromMilliseconds(250)));
            Volatile.Write(ref term, "retired");
            retired = pending.Wait(TimeSpan.FromSeconds(4));
        }
        Assert.IsInstanceOfType<InvalidOperationException>(pending.WaitAsync(TimeSpan.FromSeconds(6)).GetAwaiter().GetResult());
        Assert.IsTrue(retired, "The obsolete waiter needed the old owner to release the lock.");
        Assert.AreEqual(0, sampler.Calls);
    }
}
