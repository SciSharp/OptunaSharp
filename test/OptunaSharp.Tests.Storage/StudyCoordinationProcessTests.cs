using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Collections;
using OptunaSharp.Samplers;
using OptunaSharp.StorageProbe;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;
using OptunaSharp.Storages.Grpc;
using OptunaSharp.Storages.EFCore;

namespace OptunaSharp.Tests.Storage;

[TestClass]
public sealed class StudyCoordinationProcessTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(20);
    private readonly string _dir = Directory.CreateTempSubdirectory("study-coordination-").FullName;
    private string? _endpoint;
    private OutageProxy? _route;
    private string Database => _endpoint ?? Path.Combine(_dir, "data");
    private string Alias => _endpoint ?? Path.Combine(_dir, ".", "data");

    private TestServer? Prepare(string kind)
    {
        if (kind is "postgres" or "mysql")
        {
            var provider = kind == "postgres" ? RdbProvider.PostgreSql : RdbProvider.MySql;
            EFCoreDbSession.EnsureAvailable(provider);
            EFCoreDbSession.Reset(provider);
            _endpoint = EFCoreDbSession.ConnectionString(provider);
        }
        if (kind is "shared-memory" or "uri-memory")
            _endpoint = Guid.NewGuid().ToString("N");
        if (kind == "grpc")
        {
            int port = TestServer.FreePort();
            _endpoint = port.ToString(System.Globalization.CultureInfo.InvariantCulture);
            return TestServer.Over(new InMemoryStorage(), port, options => options.MaxWorkers = 1);
        }
        if (kind is "redis" or "NRedisStack" or "ServiceStack")
        {
            RedisSession.EnsureReachable();
            _endpoint = RedisSession.UniquePrefix();
        }
        return null;
    }

    private BaseStorage Open(string kind)
        => kind is "NRedisStack" or "ServiceStack"
            ? new JournalStorage(RedisSession.Backends.Single(b => b.Name == kind).Create(Database, false))
            : StorageWorker.Open(kind, Database);

    [TestCleanup]
    public void Cleanup()
    {
        _route?.Dispose();
        Directory.Delete(_dir, recursive: true);
    }

    [TestMethod]
    [DataRow("postgres", false)]
    [DataRow("postgres", true)]
    [DataRow("mysql", false)]
    [DataRow("mysql", true)]
    [DataRow("shared-memory", false)]
    [DataRow("uri-memory", false)]
    [DataRow("sqlite", false)]
    [DataRow("sqlite", true)]
    [DataRow("journal", false)]
    [DataRow("journal", true)]
    [DataRow("grpc", false)]
    [DataRow("grpc", true)]
    [DataRow("redis", false)]
    [DataRow("redis", true)]
    [DataRow("NRedisStack", true)]
    [DataRow("ServiceStack", true)]
    public void ConcurrentEnqueues_SuppressClosePointsAcrossBackends(string kind, bool child)
    {
        using var server = Prepare(kind);
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared", sampler: new RandomSampler(7));
        Compete(kind, child, "enqueue", () =>
            study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.000005 }, skipIfExists: true));
        Assert.AreEqual(1, study.Trials.Count);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(Math.BitIncrement(1.0)),
            BitConverter.DoubleToInt64Bits(study.Ask().SuggestFloat("x", 0, 2)));
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.000005 });
        Assert.AreEqual(2, study.Trials.Count, "Explicit duplicates stay allowed.");
    }

    [TestMethod]
    [DataRow("postgres", false)]
    [DataRow("postgres", true)]
    [DataRow("mysql", false)]
    [DataRow("mysql", true)]
    [DataRow("shared-memory", false)]
    [DataRow("uri-memory", false)]
    [DataRow("sqlite", false)]
    [DataRow("sqlite", true)]
    [DataRow("journal", false)]
    [DataRow("journal", true)]
    [DataRow("grpc", false)]
    [DataRow("grpc", true)]
    [DataRow("redis", false)]
    [DataRow("redis", true)]
    [DataRow("NRedisStack", true)]
    [DataRow("ServiceStack", true)]
    public void CompetingTells_OnlyWinnerUpdatesTheSampler(string kind, bool child)
    {
        using var server = Prepare(kind);
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        var sampler = new CountingSampler();
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared", sampler: sampler);
        var trial = study.Ask();
        FrozenTrial? result = null;
        Compete(kind, child, "tell", () => result = study.Tell(trial, 7.5, skipIfFinished: true));
        Assert.AreEqual(0, sampler.Calls, "The losing caller ran AfterTrial with a value that was never stored.");
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(Math.BitIncrement(0.5)),
            BitConverter.DoubleToInt64Bits(result!.Value!.Value));
        Assert.AreEqual(result.Value, study.Trials.Single().Value);
    }

    [TestMethod]
    [DataRow("journal")]
    [DataRow("postgres")]
    [DataRow("mysql")]
    [DataRow("sqlite")]
    [DataRow("grpc")]
    [DataRow("redis")]
    public void PausedSampler_DoesNotBlockAnUnrelatedTrialOnTheSameStripe(string kind)
    {
        using var server = Prepare(kind);
        // A paused callback must not occupy the only connection for storage calls.
        if (kind == "postgres")
            _endpoint = new Npgsql.NpgsqlConnectionStringBuilder(Database) { MaxPoolSize = 1 }.ConnectionString;
        if (kind == "mysql")
            _endpoint = new MySqlConnector.MySqlConnectionStringBuilder(Database) { MaximumPoolSize = 1 }.ConnectionString;
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var first = Optuna.CreateStudy(storage: backend, studyName: "shared",
            sampler: new BlockingSampler(inside, release));
        var other = Optuna.LoadStudy("shared", backend, sampler: new RandomSampler(9));
        // The old per-backend lock used trial id modulo 64. A sampler awaiting the
        // result 64 trials ahead could permanently prevent its own dependency.
        int id = backend.GetStudyIdFromName("shared");
        for (int i = 0; i <= 64; i++)
            backend.CreateNewTrial(id);
        var owner = LongRunning(() => first.Tell(0, 1.5));
        Task? independent = null;
        try
        {
            Assert.IsTrue(inside.Wait(Limit));
            independent = LongRunning(() => other.Tell(64, 2.5));
            Assert.IsTrue(independent.Wait(TimeSpan.FromSeconds(3)),
                "An unrelated tell waited for the paused sampler.");
        }
        finally
        {
            release.Set();
            owner.WaitAsync(Limit).GetAwaiter().GetResult();
            independent?.WaitAsync(Limit).GetAwaiter().GetResult();
        }
        var trials = other.Trials;
        Assert.AreEqual(1.5, trials[0].Value);
        Assert.AreEqual(2.5, trials[64].Value);
    }

    [TestMethod]
    [DataRow("postgres")]
    [DataRow("mysql")]
    public void PausedRemoteCallbacks_DoNotExhaustThePoolNeededByAnotherTrial(string kind)
    {
        using var fixture = Prepare(kind);
        _endpoint = kind == "postgres"
            ? new Npgsql.NpgsqlConnectionStringBuilder(Database) { MaxPoolSize = 2 }.ConnectionString
            : new MySqlConnector.MySqlConnectionStringBuilder(Database) { MaximumPoolSize = 2 }.ConnectionString;
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        int port = TestServer.FreePort();
        using var server = TestServer.Over(backend, port, o => o.MaxWorkers = 1);
        using var left = new GrpcStorageProxy("127.0.0.1", port);
        using var right = new GrpcStorageProxy("127.0.0.1", port);
        using var a = new ManualResetEventSlim();
        using var b = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var first = Optuna.CreateStudy(storage: left, studyName: "shared", sampler: new BlockingSampler(a, release));
        var second = Optuna.LoadStudy("shared", right, sampler: new BlockingSampler(b, release));
        var peer = Optuna.LoadStudy("shared", backend, sampler: new RandomSampler(7));
        for (int i = 0; i < 3; i++)
            peer.Ask();
        var writingA = LongRunning(() => first.Tell(0, 1.25));
        var writingB = LongRunning(() => second.Tell(1, 2.25));
        Task? independent = null;
        try
        {
            Assert.IsTrue(a.Wait(Limit) && b.Wait(Limit));
            independent = LongRunning(() => peer.Tell(2, 3.25));
            Assert.IsTrue(independent.Wait(TimeSpan.FromSeconds(3)),
                "The two held sessions consumed the entire lock pool.");
        }
        finally
        {
            release.Set();
            Task.WhenAll(writingA, writingB, independent ?? Task.CompletedTask).WaitAsync(Limit).GetAwaiter().GetResult();
        }
        CollectionAssert.AreEqual(new double?[] { 1.25, 2.25, 3.25 }, peer.Trials.Select(t => t.Value).ToArray());
    }

    [TestMethod]
    [DataRow("shared-memory")]
    [DataRow("uri-memory")]
    [DataRow("sqlite")]
    [DataRow("journal")]
    [DataRow("postgres")]
    [DataRow("mysql")]
    [DataRow("redis")]
    public void IndependentGrpcServers_SerializeTellsThroughTheirSharedStore(string kind)
    {
        using var fixture = Prepare(kind);
        var left = Open(kind);
        using var leftLifetime = left as IDisposable;
        var right = Open(kind);
        using var rightLifetime = right as IDisposable;
        int a = TestServer.FreePort();
        using var serverA = TestServer.Over(left, a, o => o.MaxWorkers = 1);
        int b = TestServer.FreePort();
        using var serverB = TestServer.Over(right, b, o => o.MaxWorkers = 1);
        using var first = new GrpcStorageProxy("127.0.0.1", a);
        using var second = new GrpcStorageProxy("127.0.0.1", b);
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        var owner = Optuna.CreateStudy(storage: first, studyName: "shared", sampler: new BlockingSampler(inside, release));
        owner.Ask();
        owner.Ask();
        var counter = new CountingSampler();
        var peer = Optuna.LoadStudy("shared", second, sampler: counter);
        var writing = LongRunning(() => owner.Tell(0, Math.BitIncrement(1.0)));
        Task? waiting = null;
        Task? independent = null;
        try
        {
            Assert.IsTrue(inside.Wait(Limit));
            waiting = LongRunning(() =>
            {
                started.Set();
                peer.Tell(0, 9.0, skipIfFinished: true);
            });
            Assert.IsTrue(started.Wait(Limit));
            Assert.IsFalse(SpinWait.SpinUntil(() => waiting.IsCompleted, TimeSpan.FromMilliseconds(500)),
                "The second proxy allowed a competing sampler into the same trial.");
            independent = LongRunning(() => peer.Tell(1, 2.5));
            Assert.IsTrue(independent.Wait(TimeSpan.FromSeconds(5)), "The blocked RPC starved the other trial.");
        }
        finally
        {
            release.Set();
            Task.WhenAll(writing, waiting ?? Task.CompletedTask, independent ?? Task.CompletedTask)
                .WaitAsync(Limit).GetAwaiter().GetResult();
        }
        Assert.AreEqual(1, counter.Calls);
        Assert.AreEqual(Math.BitIncrement(1.0), peer.Trials[0].Value);
        Assert.AreEqual(2.5, peer.Trials[1].Value);
    }

    [TestMethod]
    [DataRow("postgres")]
    [DataRow("mysql")]
    [DataRow("grpc")]
    public void DroppedSession_CannotPublishAfterACompetitorTakesOver(string kind)
    {
        using var server = Prepare(kind);
        var direct = Open(kind);
        using var lifetime = direct as IDisposable;
        var peer = Optuna.CreateStudy(storage: direct, studyName: "shared", sampler: new RandomSampler(6));
        peer.Ask();
        _endpoint = Relay(kind);
        var behindRelay = Open(kind);
        using var relayedLifetime = behindRelay as IDisposable;
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var owner = Optuna.LoadStudy("shared", behindRelay, sampler: new BlockingSampler(inside, release));
        Exception? failure = null;
        var writing = LongRunning(() =>
        {
            try { owner.Tell(0, 3.75); }
            catch (Exception error) { failure = error; }
        });
        try
        {
            Assert.IsTrue(inside.Wait(Limit));
            _route!.Disconnect();
            var second = LongRunning(() => peer.Tell(0, Math.BitIncrement(5.0)));
            second.WaitAsync(TimeSpan.FromSeconds(8)).GetAwaiter().GetResult();
        }
        finally
        {
            release.Set();
            writing.WaitAsync(Limit).GetAwaiter().GetResult();
        }
        Assert.IsNotNull(failure);
        Assert.IsFalse(failure is UpdateFinishedTrialError,
            "The old owner tried to publish after losing its session.");
        Assert.AreEqual(Math.BitIncrement(5.0), peer.Trials[0].Value);
    }

    private sealed class BlockingSampler(ManualResetEventSlim inside, ManualResetEventSlim release) : RandomSampler(7)
    {
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
        {
            inside.Set();
            Assert.IsTrue(release.Wait(Limit));
        }
    }

    [TestMethod]
    [DataRow("journal")]
    [DataRow("postgres")]
    [DataRow("mysql")]
    [DataRow("sqlite")]
    [DataRow("grpc")]
    [DataRow("redis")]
    public void LosingTheOwner_DoesNotStrandAWaitingProcess(string kind)
    {
        using var server = Prepare(kind);
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared", sampler: new RandomSampler(17));
        study.Ask();
        study.Ask();

        using var process = Start(kind, "tell");
        using var started = new ManualResetEventSlim();
        Task? blocked = null;
        Task? independent = null;
        bool waited = false, unrelatedFinished = false;
        try
        {
            WaitInside(process);
            blocked = LongRunning(() =>
            {
                started.Set();
                study.Tell(0, 7.25);
            });
            Assert.IsTrue(started.Wait(Limit));
            independent = LongRunning(() => study.Tell(1, 2.25));
            unrelatedFinished = independent.Wait(TimeSpan.FromSeconds(5));
            waited = !SpinWait.SpinUntil(() => blocked.IsCompleted, TimeSpan.FromMilliseconds(300));
        }
        finally
        {
            if (!process.HasExited)
                process.Kill();
            process.WaitForExit();
            blocked?.WaitAsync(Limit).GetAwaiter().GetResult();
            independent?.WaitAsync(Limit).GetAwaiter().GetResult();
        }
        Assert.IsTrue(waited, "Two processes entered the same tell.");
        Assert.IsTrue(unrelatedFinished, "The other trial could not finish while the owner was paused.");
        CollectionAssert.AreEqual(new[] { 7.25, 2.25 }, study.Trials.Select(t => t.Value!.Value).ToArray());
    }

    [TestMethod]
    [DataRow("redis")]
    [DataRow("NRedisStack")]
    [DataRow("ServiceStack")]
    public void SupersededRedisOwner_CannotPublishOrRemoveItsSuccessor(string kind)
    {
        using var server = Prepare(kind);
        using var raw = RedisSession.RawConnection();
        var db = raw.GetDatabase();
        var backend = Open(kind);
        using var lifetime = backend as IDisposable;
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared",
            sampler: new BlockingSampler(inside, release));
        int id = study.Ask().TrialId;
        string key = $"{Database}:optunasharp:tell:{id}";
        var writer = LongRunning(() => study.Tell(0, 2.25));
        try
        {
            Assert.IsTrue(inside.Wait(Limit));
            db.StringSet(key, "successor", TimeSpan.FromMinutes(1));
        }
        finally { release.Set(); }
        try
        {
            Assert.ThrowsExactly<InvalidOperationException>(() => writer.WaitAsync(Limit).GetAwaiter().GetResult());
            Assert.AreEqual(TrialState.Running, backend.GetTrial(id).State);
            Assert.AreEqual("successor", (string?)db.StringGet(key));
        }
        finally { db.KeyDelete(key); }
    }

    [TestMethod]
    public void InjectedRedisManager_CoordinatesWithAClientOnAnotherHost()
    {
        using var fixture = Prepare("redis");
        using var manager = ServiceStackJournalRedisBackend.CreateManager(RedisUrl.Parse(RedisSession.Url));
        using var adapter = new ServiceStackJournalRedisBackend(manager, prefix: Database);
        var backend = new JournalStorage(adapter);
        var counter = new CountingSampler();
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared", sampler: counter);
        study.Ask();
        Compete("redis", true, "tell", () => study.Tell(0, 7.5, skipIfFinished: true));
        Assert.AreEqual(0, counter.Calls);
        Assert.AreEqual(Math.BitIncrement(0.5), study.Trials.Single().Value);
    }

    [TestMethod]
    public void LongRedisCallback_RenewsOwnershipWhilePaused()
    {
        using var server = Prepare("redis");
        using var raw = RedisSession.RawConnection();
        var db = raw.GetDatabase();
        var backend = Open("redis");
        using var lifetime = backend as IDisposable;
        var study = Optuna.CreateStudy(storage: backend, studyName: "shared", sampler: new RandomSampler(7));
        int id = study.Ask().TrialId;
        string key = $"{Database}:optunasharp:tell:{id}";
        using var process = Start("redis", "tell");
        try
        {
            WaitInside(process);
            var token = db.StringGet(key);
            var remaining = db.KeyTimeToLive(key);
            Assert.IsTrue(token.HasValue && remaining.HasValue && remaining < Limit);
            Thread.Sleep(remaining.Value + TimeSpan.FromMilliseconds(500));
            Assert.AreEqual(token, db.StringGet(key));
        }
        finally
        {
            if (!process.HasExited)
                process.StandardInput.WriteLine("release");
            Finish(process);
        }
        Assert.AreEqual(Math.BitIncrement(0.5), study.Trials.Single().Value);
    }

    [TestMethod]
    public void OperationLock_IsVisibleInTheDotNet8GlobalNamespace()
    {
        string key = Guid.NewGuid().ToString("N");
        using var owner = new StudyOperationScope(key, "tell", 31);
        // Both targets must agree even when the newer runtime has a per-user runtime directory.
        string name = $"OptunaSharp-{key}-tell-31";
#if NET10_0_OR_GREATER
        using var observer = Mutex.OpenExisting(name,
            new NamedWaitHandleOptions { CurrentUserOnly = false, CurrentSessionOnly = false });
#else
        using var observer = Mutex.OpenExisting("Global\\" + name);
#endif
        bool entered = false;
        LongRunning(() =>
        {
            entered = observer.WaitOne(0);
            if (entered)
                observer.ReleaseMutex();
        }).WaitAsync(Limit).GetAwaiter().GetResult();
        Assert.IsFalse(entered, "The operation lock must exclude a peer using the global namespace.");
    }

    // Pause the owner inside GetTrials or AfterTrial, after reading the old state.
    // An unguarded contender now has a whole turn to write before the owner resumes.
    private void Compete(string kind, bool child, string operation, Action compete)
    {
        using var started = new ManualResetEventSlim();
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var process = child ? Start(kind, operation) : null;
        string ownerKind = kind == "uri-memory" ? "shared-memory" : kind;
        var owner = child ? null : LongRunning(() => StorageWorker.Run(ownerKind, Alias, operation, () =>
        {
            inside.Set();
            Assert.IsTrue(release.Wait(Limit));
        }));
        Task? contender = null;
        try
        {
            if (process is not null)
                WaitInside(process);
            else
                Assert.IsTrue(inside.Wait(Limit));
            contender = LongRunning(() =>
            {
                started.Set();
                compete();
            });
            Assert.IsTrue(started.Wait(Limit));
            SpinWait.SpinUntil(() => contender.IsCompleted, TimeSpan.FromMilliseconds(500));
        }
        finally
        {
            release.Set();
            if (process is not null)
            {
                if (!process.HasExited)
                    process.StandardInput.WriteLine("release");
                Finish(process);
            }
            else
                owner!.WaitAsync(Limit).GetAwaiter().GetResult();
            contender?.WaitAsync(Limit).GetAwaiter().GetResult();
        }
    }

    [TestMethod]
    [DataRow(false, false)]
    [DataRow(true, false)]
    [DataRow(false, true)]
    [DataRow(true, true)]
    public void GrpcCache_DropsReusedIdsAfterAnExternalReplacement(bool serverCache, bool filtered)
    {
        using var raw = (OptunaSharp.Storages.RDBStorage)Open("sqlite");
        BaseStorage backend = serverCache ? new CachedStorage(raw) : raw;
        int port = TestServer.FreePort();
        using var server = TestServer.Over(backend, port);
        using var client = new GrpcStorageProxy("127.0.0.1", port);
        int id = raw.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        raw.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.5));
        raw.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 2.5));
        Assert.AreEqual(2, client.GetAllTrials(id).Count);

        using var replacement = Start("sqlite", "replace");
        Finish(replacement);
        Assert.AreEqual(id, raw.GetStudyIdFromName("shared"));
        var refreshed = client.GetAllTrials(id, states: filtered ? new[] { TrialState.Complete } : null);
        Assert.AreEqual(1, refreshed.Count);
        Assert.AreEqual(Math.BitIncrement(3.0), refreshed.Single().Value);
        int next = raw.CreateNewTrial(id);
        Assert.AreEqual(next, client.GetAllTrials(id).Last().TrialId);
        Assert.AreEqual(TrialState.Running, client.GetAllTrials(id).Last().State);
    }

    [TestMethod]
    public void GrpcCache_DropsCompletedRowsWhenAnotherServerReusesAnEndpoint()
    {
        int port = TestServer.FreePort();
        using var client = new GrpcStorageProxy("127.0.0.1", port);
        int id;
        var original = new InMemoryStorage();
        using (var server = TestServer.Over(original, port))
        {
            id = original.CreateNewStudy(new[] { StudyDirection.Minimize });
            original.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 7.25));
            Assert.AreEqual(7.25, client.GetAllTrials(id).Single().Value);
        }
        var replacement = new InMemoryStorage();
        Assert.AreEqual(id, replacement.CreateNewStudy(new[] { StudyDirection.Minimize }));
        using var restarted = TestServer.Over(replacement, port);
        Assert.AreEqual(0, client.GetAllTrials(id).Count);
        replacement.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 8.25));
        Assert.AreEqual(8.25, client.GetAllTrials(id).Single().Value);
    }

    [TestMethod]
    public void ConcurrentDownloadProcesses_OnlyThePublisherReportsSuccess()
    {
        const int rounds = 12;
        var workers = new List<Process>();
        try
        {
            for (int i = 0; i < 4; i++)
                workers.Add(Start("download", rounds.ToString(System.Globalization.CultureInfo.InvariantCulture)));
            for (int i = 0; i < rounds; i++)
            {
                foreach (var worker in workers)
                    WaitInside(worker);
                foreach (var worker in workers)
                    worker.StandardInput.WriteLine("release");
                var winners = new List<int>();
                foreach (var worker in workers)
                {
                    var reply = worker.StandardOutput.ReadLineAsync().WaitAsync(Limit).GetAwaiter().GetResult();
                    if (reply == "won")
                        winners.Add(worker.Id);
                    else
                        Assert.AreEqual("lost", reply);
                }
                Assert.AreEqual(1, winners.Count, $"Unexpected number of successful transfers in round {i}.");
                CollectionAssert.AreEqual(BitConverter.GetBytes(winners[0]), File.ReadAllBytes(Database + i));
            }
            foreach (var worker in workers)
                Finish(worker);
            Assert.AreEqual(rounds, Directory.GetFiles(_dir).Length);
        }
        finally
        {
            foreach (var worker in workers)
            {
                if (!worker.HasExited)
                    worker.Kill();
                worker.WaitForExit();
                worker.Dispose();
            }
        }
    }

    private static Task LongRunning(Action work) => Task.Factory.StartNew(work,
        CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

    private string Relay(string kind)
    {
        if (kind == "postgres")
        {
            var options = new Npgsql.NpgsqlConnectionStringBuilder(Database);
            _route = new OutageProxy(options.Host!, options.Port);
            options.Host = "127.0.0.1";
            options.Port = _route.Port;
            return options.ConnectionString;
        }
        else if (kind == "mysql")
        {
            var options = new MySqlConnector.MySqlConnectionStringBuilder(Database);
            _route = new OutageProxy(options.Server, (int)options.Port);
            options.Server = "127.0.0.1";
            options.Port = (uint)_route.Port;
            return options.ConnectionString;
        }
        else if (kind == "grpc")
        {
            _route = new OutageProxy("127.0.0.1", int.Parse(Database, System.Globalization.CultureInfo.InvariantCulture));
            return _route.Port.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        throw new ArgumentOutOfRangeException(nameof(kind));
    }

    private Process Start(string kind, string operation)
    {
        var info = new ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet")
        {
            WorkingDirectory = _dir,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        info.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "OptunaSharp.StorageProbe.dll"));
        // The child uses StackExchange.Redis even when the parent uses another adapter.
        info.ArgumentList.Add(kind is "NRedisStack" or "ServiceStack" ? "redis" : kind);
        // Give the process a different route to the very same server. The two
        // clients cannot rely on matching host-local mutex names, even on CI.
        string endpoint = _endpoint ?? "./data";
        if (kind is "postgres" or "mysql")
        {
            info.Environment["OPTUNASHARP_PROBE_CONNECTION"] = Relay(kind);
            endpoint = "-";
        }
        else if (kind == "grpc")
            endpoint = Relay(kind);
        else if (kind is "redis" or "ServiceStack" or "NRedisStack")
        {
            var uri = new UriBuilder(RedisSession.Url);
            _route = new OutageProxy(uri.Host, uri.Port < 0 ? 6379 : uri.Port);
            uri.Host = "127.0.0.1";
            uri.Port = _route.Port;
            info.Environment["OPTUNASHARP_REDIS_URL"] = uri.Uri.AbsoluteUri;
        }
        info.ArgumentList.Add(endpoint);
        info.ArgumentList.Add(operation);
        return Process.Start(info)!;
    }

    private static void WaitInside(Process process)
    {
        string? line = process.StandardOutput.ReadLineAsync().WaitAsync(Limit).GetAwaiter().GetResult();
        Assert.AreEqual("inside", line, process.HasExited ? process.StandardError.ReadToEnd() : line);
    }

    private static void Finish(Process process)
    {
        if (!process.WaitForExit((int)Limit.TotalMilliseconds))
        {
            process.Kill();
            process.WaitForExit();
            Assert.Fail("Storage worker did not exit.");
        }
        Assert.AreEqual(0, process.ExitCode, process.StandardError.ReadToEnd());
    }

    private sealed class CountingSampler() : RandomSampler(7)
    {
        public int Calls;
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
            => Interlocked.Increment(ref Calls);
    }
}
