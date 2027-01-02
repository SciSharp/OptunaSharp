using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     The journal on servers that are set up differently: a cluster, a cache that throws away keys, a user with few rights, a server with a small
///     limit for values; and the snapshots, which are the largest thing it stores (production review 2026-12-25: NET-1, NET-6, NET-9,
///     NET-10, NET-20). Every case self-skips when Docker or Redis is missing.
/// </summary>
[TestClass]
[TestCategory("Integration")]
public class RedisServerKindsTests
{
    [TestMethod]
    [DataRow("StackExchange")]
    [DataRow("NRedisStack")]
    public void RefusedLoopbackConnection_DoesNotWaitForTheConnectDeadline(string client)
    {
        using var stopped = new OutageProxy("127.0.0.1", 0);
        stopped.Stop();
        string url = $"redis://127.0.0.1:{stopped.Port}/0";
        for (int attempt = 0; attempt < 3; attempt++)
        {
            var clock = Stopwatch.StartNew();
            JournalRedisBackend backend = client == "NRedisStack"
                ? new NRedisStackJournalRedisBackend(url)
                : new StackExchangeJournalRedisBackend(url);
            using var owned = (IDisposable)backend;
            var opening = clock.Elapsed;
            var error = Record.Exception(() => new JournalStorage(backend));
            var elapsed = clock.Elapsed;
            Console.WriteLine($"Connect {opening.TotalMilliseconds:F0} ms, opening {elapsed.TotalMilliseconds:F0} ms.");
            Assert.IsInstanceOfType<RedisException>(error);
            Assert.IsTrue(elapsed < TimeSpan.FromSeconds(4),
                $"Refused connection took {elapsed} including {opening} constructing the client.");
        }
    }

    /// <summary>The three clients, for tests that all must pass.</summary>
    public static IEnumerable<object[]> Clients => new[] { "StackExchange", "NRedisStack", "ServiceStack" }.Select(client => new object[] { client });

    private static JournalRedisBackend Backend(string client, string url, string prefix, bool cluster = false)
    {
        TimeSpan quiet = TimeSpan.FromMilliseconds(250), look = TimeSpan.FromMilliseconds(300), fill = TimeSpan.FromSeconds(1);
        return client switch
        {
            "StackExchange" => new StackExchangeJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill },
            "NRedisStack" => new NRedisStackJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill },
            "ServiceStack" => new ServiceStackJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill },
            _ => throw new ArgumentOutOfRangeException(nameof(client), client, null),
        };
    }

    private static string Url(PrivateRedis server, string login = "") => $"redis://{login}{server.Host}:{server.Port}/0";

    private static void Objective(Study study, double x)
    {
        var trial = study.Ask();
        study.Tell(trial, trial.SuggestFloat("x", x, x) * x);
    }

    private static List<double> Results(Study study)
        => study.Trials.Where(t => t.State == TrialState.Complete && t.Value == (double)t.Params["x"]! * (double)t.Params["x"]!)
            .Select(t => (double)t.Params["x"]!).ToList();

    // ------------------------------------------------------------------ cluster

    /// <summary>
    ///     A journal in a cluster, with and without a hash tag. A script that touched keys of two slots would be refused here, so this also shows that
    ///     the scripts are only used where they may be.
    /// </summary>
    /// <param name="client">The client package.</param>
    /// <param name="prefix">The journal's prefix.</param>
    [TestMethod]
    [DataRow("StackExchange", "{study}")]
    [DataRow("StackExchange", "study")]
    [DataRow("NRedisStack", "a{b}c")]
    [DataRow("NRedisStack", "{}study")]
    public void InACluster_ManyWorkersShareAStudy(string client, string prefix)
    {
        using PrivateRedis server = PrivateRedis.Cluster();
        Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend(client, Url(server), prefix, cluster: true), snapshotInterval: 10));
        Task.WaitAll(Enumerable.Range(0, 4).Select(w => Task.Factory.StartNew(() =>
        {
            var study = Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(server), prefix, cluster: true), snapshotInterval: 10), sampler: new RandomSampler(w));
            for (int i = 0; i < 10; i++)
                Objective(study, 100 * w + i);
            study.SetUserAttr($"worker {w}", Enumerable.Repeat("x", 100).Cast<object?>().ToList());
        }, TaskCreationOptions.LongRunning)).ToArray());

        var all = Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(server), prefix, cluster: true)));
        Results(all).Should().BeEquivalentTo(Enumerable.Range(0, 4).SelectMany(w => Enumerable.Range(0, 10).Select(i => 100.0 * w + i)));
        all.UserAttrs.Should().HaveCount(4);
        server.Db.KeyExists(RedisJournalProtocol.OwnSnapshotKey(prefix)).Should().BeTrue();
    }

    /// <summary>
    ///     A writer has taken a number and died before it wrote the record, which leaves every reader waiting in Python's Optuna. Here the place is
    ///     filled after a while, and a writer that comes late after all gets another number.
    /// </summary>
    [TestMethod]
    public void ANumberWithoutARecord_DoesNotStopTheStudy()
    {
        using PrivateRedis server = PrivateRedis.Cluster();
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend("StackExchange", Url(server), "p", cluster: true)));
        Objective(study, 1);
        long number = server.Db.StringIncrement(RedisJournalProtocol.LogNumberKey("p"));

        var clock = Stopwatch.StartNew();
        Objective(study, 2);
        clock.Elapsed.TotalSeconds.Should().BeInRange(0.9, 6);

        string filler = (string)server.Db.StringGet(RedisJournalProtocol.LogKey("p", number))!;
        filler.Should().Be($"{{\"op_code\": 2, \"worker_id\": \"optunasharp\", \"study_id\": -1, \"user_attr\": {{\"optunasharp:missing_record\": {number}}}}}");
        log.Lines.Where(line => line.Contains($"Record {number} of the journal")).Should().HaveCount(2)
            .And.Contain(line => line.Contains("may be waiting for its own connection; this worker waits for it for 1 s."))
            .And.Contain(line => line.Contains("never came. Its place has been filled"));
        Results(study).Should().Equal(1, 2);
        Results(Optuna.LoadStudy("s", new JournalStorage(Backend("StackExchange", Url(server), "p", cluster: true)))).Should().Equal(1, 2);
    }

    /// <summary>
    ///     The node with the counter has failed over to a replica that was behind, so that it gives out numbers for the second time. No record is
    ///     written over, and no worker reads one twice.
    /// </summary>
    [TestMethod]
    public void ACounterThatWasSetBack_CostsNoRecord()
    {
        using PrivateRedis server = PrivateRedis.Cluster();
        JournalStorage Open() => new(Backend("StackExchange", Url(server), "p", cluster: true));
        var a = Optuna.CreateStudy(studyName: "s", storage: Open());
        Objective(a, 1);
        var b = Optuna.LoadStudy("s", Open());
        Objective(b, 2);
        long last = (long)server.Db.StringGet(RedisJournalProtocol.LogNumberKey("p"));
        List<string> before = Enumerable.Range(0, (int)last + 1).Select(i => (string)server.Db.StringGet(RedisJournalProtocol.LogKey("p", i))!).ToList();

        server.Db.StringSet(RedisJournalProtocol.LogNumberKey("p"), last - 5);
        Objective(a, 3); // has read less than the counter says no more
        server.Db.StringSet(RedisJournalProtocol.LogNumberKey("p"), 2);
        Objective(Optuna.LoadStudy("s", Open()), 4); // knows only what the counter tells
        Objective(b, 5);

        Enumerable.Range(0, before.Count).Select(i => (string)server.Db.StringGet(RedisJournalProtocol.LogKey("p", i))!).Should().Equal(before);
        foreach (Study study in new[] { a, b, Optuna.LoadStudy("s", Open()) })
            Results(study).Should().Equal(1, 2, 3, 4, 5);
    }

    /// <summary>
    ///     Another node has lost some of the last records, which leaves gaps in the middle of the journal. A worker that had read them puts them back
    ///     as soon as it knows that a connection was disturbed; when somebody has written in their place, the journal is repaired as after a
    ///     failover of a single server.
    /// </summary>
    /// <param name="overwritten">Whether another record stands in the place of a lost one.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void RecordsThatOneNodeHasLost_ComeBack(bool overwritten)
    {
        using PrivateRedis server = PrivateRedis.Cluster();
        using var log = new LogCapture();
        var commands = new HookedCommands(server.Db);
        var a = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(new HookedBackend(commands, "p", cluster: true)));
        Objective(a, 1);
        Objective(a, 2);
        var running = a.Ask();
        running.SuggestFloat("x", 3, 3);
        long last = (long)server.Db.StringGet(RedisJournalProtocol.LogNumberKey("p"));
        List<string?> before = Enumerable.Range(0, (int)last + 1).Select(i => (string?)server.Db.StringGet(RedisJournalProtocol.LogKey("p", i))).ToList();

        foreach (long number in new[] { last, last - 1, last - 3 })
            server.Db.KeyDelete(RedisJournalProtocol.LogKey("p", number));
        if (overwritten)
            server.Db.StringSet(RedisJournalProtocol.LogKey("p", last - 1), "{\"op_code\": 2, \"worker_id\": \"other\", \"study_id\": 0, \"user_attr\": {\"by\": \"other\"}}");
        commands.Disruptions++;
        a.Tell(running, 9);

        var fresh = Optuna.LoadStudy("s", new JournalStorage(Backend("StackExchange", Url(server), "p", cluster: true)));
        foreach (Study study in new[] { a, fresh })
        {
            Results(study).Should().BeEquivalentTo([1.0, 2, 3]);
            study.Trials.Should().OnlyContain(t => t.State == TrialState.Complete);
        }
        fresh.UserAttrs.ContainsKey("by").Should().Be(overwritten);
        if (!overwritten)
        {
            Enumerable.Range(0, before.Count).Select(i => (string?)server.Db.StringGet(RedisJournalProtocol.LogKey("p", i))).Should().Equal(before);
            log.Lines.Should().ContainSingle(line => line.Contains("has come back without 3 records")).Which.Should().Contain("for example {p}");
        }
    }

    /// <summary>ServiceStack.Redis cannot use a cluster. The message says so, and what can.</summary>
    /// <param name="answer">What a node says to a client that asks it for another node's key.</param>
    [TestMethod]
    [DataRow("MOVED 3999 10.0.0.2:6379")]
    [DataRow("CROSSSLOT Keys in request don't hash to the same slot")]
    public void ServiceStackOnACluster_IsToldWhatToUse(string answer)
    {
        using var manager = new ServiceStack.Redis.RedisManagerPool("localhost:1");
        IRedisCommands commands = new ServiceStackRedisCommands(manager, ownsManager: false, "cache:6379");
        Exception failure = commands.CannotOpen("Redis at cache:6379", new ServiceStack.Redis.RedisResponseException(answer));
        failure.Should().BeOfType<ServiceStack.Redis.RedisException>().Which.Message.Should().StartWith("Redis at cache:6379 is a cluster")
            .And.Contain("OptunaSharp.Storage.StackExchange.Redis");
        commands.Classify(new ServiceStack.Redis.RedisResponseException(answer)).Should().Be(StorageFailure.Permanent);
    }

    // ------------------------------------------------------------------ a cache that throws keys away

    /// <summary>A server that may throw away any key is announced when a storage is opened; one that may not, or does not tell, is not.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void ACache_IsAnnounced(string client)
    {
        using var server = new PrivateRedis("--maxmemory", "100mb", "--maxmemory-policy", "allkeys-lru");
        using var log = new LogCapture();
        JournalRedisBackend backend = Backend(client, Url(server), "p");
        _ = new JournalStorage(backend);
        _ = new JournalStorage(backend);
        log.Lines.Should().ContainSingle(line => line.Contains("throws away keys of its own choice")).Which.Should().Contain("maxmemory-policy allkeys-lru").And.Contain("noeviction");

        int lines = log.Lines.Length;
        server.Do("CONFIG SET maxmemory-policy volatile-lru");
        _ = new JournalStorage(Backend(client, Url(server), "p"));
        server.Do("CONFIG SET maxmemory-policy allkeys-lru");
        server.Do("CONFIG SET maxmemory 0");
        _ = new JournalStorage(Backend(client, Url(server), "p"));
        log.Lines.Should().HaveCount(lines);
    }

    /// <summary>The server has thrown away the counter only. It is found again; without it a new worker would begin an empty study.</summary>
    /// <param name="cluster">Whether the journal is written in two steps.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ALostCounter_IsFoundAgain(bool cluster)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend("StackExchange", RedisSession.Url, prefix, cluster)));
        Enumerable.Range(1, 40).ToList().ForEach(i => Objective(study, i));

        db.KeyDelete(RedisJournalProtocol.LogNumberKey(prefix));
        var fresh = Optuna.LoadStudy("s", new JournalStorage(Backend("StackExchange", RedisSession.Url, prefix, cluster)));
        Results(fresh).Should().Equal(Enumerable.Range(1, 40).Select(i => (double)i));
        db.KeyDelete(RedisJournalProtocol.LogNumberKey(prefix));
        Objective(study, 41);
        Objective(fresh, 42);
        Results(study).Should().Equal(Enumerable.Range(1, 42).Select(i => (double)i));
        if (!cluster)
            log.Lines.Where(line => line.Contains("had lost the journal's counter")).Should().NotBeEmpty();
    }

    /// <summary>
    ///     Records are missing in the middle, because somebody or the server has thrown them away. A new worker is told instead of waiting for ever, or
    ///     of filling the gaps, which would shift the numbers of all later trials.
    /// </summary>
    /// <param name="counterToo">Whether the counter is gone as well.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ATornJournal_IsRefused(bool counterToo)
    {
        using var server = new PrivateRedis("--maxmemory", "100mb", "--maxmemory-policy", "allkeys-lru");
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend("StackExchange", Url(server), "p")));
        for (int i = 0; i < 5; i++)
            Objective(study, i);
        server.Db.KeyDelete(RedisJournalProtocol.LogKey("p", 7));
        if (counterToo)
            server.Db.KeyDelete(RedisJournalProtocol.LogNumberKey("p"));
        var clock = Stopwatch.StartNew();
        FluentActions.Invoking(() => new JournalStorage(Backend("StackExchange", Url(server), "p"))).Should().Throw<StorageInternalError>()
            .WithMessage($"Redis at {server.Host}:{server.Port} has thrown away a part of the journal with the prefix \"p\": record 7 is missing while later ones exist.*allkeys-lru*");
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(5));
    }

    /// <summary>A user who may do little more than Python's Optuna needs can do everything, including a snapshot that does not fit into one piece.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void AUserWithFewRights_CanWork(string client)
    {
        using var server = new PrivateRedis();
        // EVAL and what the scripts call, GETRANGE for snapshots; the rest is what the client libraries need to connect.
        string own = client == "ServiceStack" ? "+info +role +auth +client|setname" : "+evalsha +script|load +echo +ping +info +cluster";
        server.Do($"ACL SETUSER worker on >secret ~p:* &* +eval +get +set +setnx +incr +getrange {own}");
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend(client, Url(server, "worker:secret@"), "p"), snapshotInterval: 20));
        for (int i = 0; i < 25; i++)
        {
            var trial = study.Ask();
            trial.SetUserAttr("log", new string('x', 80_000)); // a snapshot of 1.6 MB at trial 20
            study.Tell(trial, trial.SuggestFloat("x", i, i) * i);
        }
        log.Lines.Should().NotContain(line => line.Contains("snapshot"));
        ((long)server.Db.StringLength(RedisJournalProtocol.OwnSnapshotKey("p"))).Should().BeGreaterThan(1_500_000);
        Results(Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(server, "worker:secret@"), "p")))).Should().HaveCount(25);
    }

    // ------------------------------------------------------------------ snapshots

    /// <summary>
    ///     A large snapshot is written and read in pieces, and nothing of them stays behind. That a new worker uses it is shown by a journal whose
    ///     first records are gone.
    /// </summary>
    /// <param name="client">The client package.</param>
    /// <param name="cluster">Whether the journal is in a cluster and spread over its nodes.</param>
    [TestMethod]
    [DataRow("StackExchange", false)]
    [DataRow("StackExchange", true)]
    [DataRow("ServiceStack", false)]
    public void ALargeSnapshot_TravelsInPieces(string client, bool cluster)
    {
        using PrivateRedis server = cluster ? PrivateRedis.Cluster() : new PrivateRedis();
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend(client, Url(server), "p", cluster), snapshotInterval: 30));
        for (int i = 0; i < 40; i++)
        {
            var trial = study.Ask();
            trial.SetUserAttr("log", new string((char)('a' + i % 26), 100_000));
            study.Tell(trial, trial.SuggestFloat("x", i, i) * i);
        }

        ((long)server.Db.StringLength(RedisJournalProtocol.OwnSnapshotKey("p"))).Should().BeGreaterThan(2_900_000);
        server.Db.KeyTimeToLive(RedisJournalProtocol.OwnSnapshotKey("p")).Should().BeNull("the pieces had a lifetime, the snapshot has none");
        // The mark tells from which history the snapshot was taken. Where the keys are spread over a cluster nothing can compare the two in one step.
        string[] kept = cluster ? [RedisJournalProtocol.OwnSnapshotKey("p")] : [RedisJournalProtocol.OwnSnapshotKey("p"), RedisJournalProtocol.SnapshotMarkKey("p")];
        ((string[])server.Do("KEYS *snapshot*")!).Should().BeEquivalentTo(kept, "nothing of the pieces stays behind");
        for (int i = 0; i < 50; i++)
            server.Db.KeyDelete(RedisJournalProtocol.LogKey("p", i));
        var fresh = Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(server), "p", cluster)));
        Results(fresh).Should().Equal(Enumerable.Range(0, 40).Select(i => (double)i));
        fresh.Trials.Should().OnlyContain(t => ((string)t.UserAttrs["log"]!) == new string((char)('a' + t.Number % 26), 100_000));
    }

    /// <summary>Another worker saves a new snapshot while one is being read. The result is one of the two, never a mixture.</summary>
    [TestMethod]
    public void ASnapshotThatIsReplacedWhileItIsRead_IsReadAgain()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var commands = new HookedCommands(db);
        var backend = new HookedBackend(commands, prefix);
        byte[] Snapshot(byte content) => Enumerable.Repeat(content, 3_000_000).ToArray();
        backend.SaveSnapshot(Snapshot(1));

        int reads = 0;
        commands.AfterGetRange = _ =>
        {
            if (++reads == 2)
                new HookedBackend(new HookedCommands(db), prefix).SaveSnapshot(Snapshot(2));
        };
        backend.LoadSnapshot().Should().Equal(Snapshot(2));

        // Replaced after every single read. The pieces grow with the speed of the line, so the second or third time one is enough.
        byte next = 3;
        commands.AfterGetRange = _ => new HookedBackend(new HookedCommands(db), prefix).SaveSnapshot(Snapshot(next++));
        byte[] read = new HookedBackend(commands, prefix).LoadSnapshot()!;
        read.Should().HaveCount(3_000_000);
        read.Distinct().Should().ContainSingle();
    }

    /// <summary>
    ///     The parts of a snapshot are gone while it is being saved, as after a failover, or in a cache that needs the room. The old snapshot stays, and the
    ///     key that the next part has made does not: it would have no lifetime.
    /// </summary>
    [TestMethod]
    public void ASnapshotWhosePartsAreLost_LeavesNothingBehind()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var commands = new HookedCommands(db);
        var backend = new HookedBackend(commands, prefix);
        backend.SaveSnapshot([1, 2, 3]);

        var parts = new List<string>();
        commands.AfterPart = key =>
        {
            parts.Add(key);
            if (parts.Count > 1)
                return;
            db.KeyTimeToLive(key).Should().BeCloseTo(TimeSpan.FromMinutes(10), TimeSpan.FromSeconds(30));
            db.KeyDelete(key);
        };
        ((Action)(() => backend.SaveSnapshot(new byte[3_000_000]))).Should().Throw<StorageInternalError>().WithMessage("*did not keep the parts of the snapshot*");
        parts.Should().HaveCount(2, "the second part has made the key anew, and that was noticed").And.OnlyContain(key => key.StartsWith(RedisJournalProtocol.OwnSnapshotKey(prefix) + ":"));
        SpinWait.SpinUntil(() => !db.KeyExists(parts[0]), TimeSpan.FromSeconds(5)).Should().BeTrue("it would stay for ever otherwise");
        backend.LoadSnapshot().Should().Equal(1, 2, 3);
    }

    /// <summary>The server refuses a value of that size. The study goes on without a snapshot, and the log says so.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void ASnapshotThatTheServerRefuses_IsAWarning(string client)
    {
        using var server = new PrivateRedis("--proto-max-bulk-len", "1mb");
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend(client, Url(server), "p"), snapshotInterval: 10));
        for (int i = 0; i < 25; i++)
        {
            var trial = study.Ask();
            trial.SetUserAttr("log", new string('x', 150_000));
            study.Tell(trial, trial.SuggestFloat("x", i, i) * i);
        }
        Results(study).Should().HaveCount(25);
        study.Trials.Should().OnlyContain(t => t.State == TrialState.Complete);
        log.Lines.Where(line => line.Contains("The snapshot of the journal has not been saved (")).Should().HaveCount(2)
            .And.OnlyContain(line => line.Contains("Nothing is lost"));
        Results(Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(server), "p")))).Should().HaveCount(25);
    }

    /// <summary>
    ///     A snapshot is only stored as long as the server has the history it was taken from. One of a lost history would begin new workers with trials
    ///     that do not exist.
    /// </summary>
    /// <param name="size">The snapshot's size, for the two ways of storing one.</param>
    [TestMethod]
    [DataRow(1000)]
    [DataRow(1_500_000)]
    public void ASnapshotOfALostHistory_IsNotStored(int size)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        IServerJournal journal = new HookedBackend(new HookedCommands(db), prefix);
        Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend("StackExchange", RedisSession.Url, prefix)));
        var tail = new JournalTail();
        journal.ReadOn(tail).Should().HaveCount(1);

        journal.SaveSnapshot(new byte[size], tail);
        db.StringLength(RedisJournalProtocol.OwnSnapshotKey(prefix)).Should().Be(size);
        db.StringSet(RedisJournalProtocol.LogKey(prefix, 0), "{\"op_code\": 0}");
        journal.SaveSnapshot(new byte[size + 1], tail);
        db.StringLength(RedisJournalProtocol.OwnSnapshotKey(prefix)).Should().Be(size);
    }

    /// <summary>
    ///     The journal is gone and its last snapshot is not, as after somebody has deleted keys, or a node of a cluster was replaced. What the snapshot
    ///     contains is written back.
    /// </summary>
    /// <param name="cluster">Whether the journal is in a cluster and spread over its nodes.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void AJournalThatIsGone_IsRestoredFromItsSnapshot(bool cluster)
    {
        using PrivateRedis server = cluster ? PrivateRedis.Cluster() : new PrivateRedis();
        var commands = new HookedCommands(server.Db);
        var study = Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(new HookedBackend(commands, "p", cluster), snapshotInterval: 10));
        for (int i = 0; i < 15; i++)
            Objective(study, i);
        foreach (string key in ((string[])server.Do("KEYS p:log*")!))
            server.Db.KeyDelete(key);
        commands.Disruptions++; // all that a worker sees of a node that was replaced

        var fresh = Optuna.LoadStudy("s", new JournalStorage(Backend("StackExchange", Url(server), "p", cluster), snapshotInterval: 10));
        Results(fresh).Should().Equal(Enumerable.Range(0, 10).Select(i => (double)i));
        Objective(fresh, 100);
        Results(study).Should().BeEquivalentTo(Enumerable.Range(0, 15).Select(i => (double)i).Append(100), "the first worker knows more than the snapshot");
        Results(fresh).Should().HaveCount(16);
        fresh.Trials.Count(t => t.State == TrialState.Running).Should().Be(0, "trial 10 was running in the snapshot, and its worker has told its end again");
    }
}
