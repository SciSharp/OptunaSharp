using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using DotNet.Testcontainers.Builders;
using DotNet.Testcontainers.Containers;
using OptunaSharp.Collections;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

namespace OptunaSharp.Tests.Storage;

/// <summary>A Redis server of a test's own, whose settings it may change and which it may break.</summary>
internal sealed class PrivateRedis : IDisposable
{
    private readonly IContainer _container;
    private readonly ConnectionMultiplexer _connection;

    /// <summary>Starts a server without persistence. Skips the test when Docker is missing.</summary>
    /// <param name="args">More arguments for <c>redis-server</c>.</param>
    public PrivateRedis(params string[] args) : this(cluster: false, args)
    {
    }

    /// <summary>A cluster of one node that owns every slot. It refuses what a cluster refuses, for example a script with keys of two slots.</summary>
    /// <returns>The server.</returns>
    public static PrivateRedis Cluster() => new(cluster: true, []);

    private PrivateRedis(bool cluster, string[] args)
    {
        try
        {
            _container = new ContainerBuilder()
                .WithImage("redis:7-alpine")
                .WithCommand(["redis-server", "--save", "", .. cluster ? ["--cluster-enabled", "yes"] : args])
                .WithPortBinding(6379, assignRandomHostPort: true)
                .WithWaitStrategy(Wait.ForUnixContainer().UntilMessageIsLogged("Ready to accept connections"))
                .Build();
            _container.StartAsync().GetAwaiter().GetResult();
        }
        catch (Exception e)
        {
            if (Environment.GetEnvironmentVariable("OPTUNASHARP_REDIS_REQUIRED") is "1" or "true" or "TRUE" or "yes")
                throw;
            Assert.Inconclusive("Docker is not available, so the test cannot start a Redis server of its own: " + e.Message);
            throw;
        }
        Host = _container.Hostname;
        Port = _container.GetMappedPublicPort(6379);
        if (cluster)
        {
            // Before anybody connects: a client library spends seconds on a cluster without slots. The node must be reached by the address that it
            // tells its clients, also from outside of Docker's network.
            Inside("config set cluster-announce-ip 127.0.0.1");
            Inside($"config set cluster-announce-port {Port}");
            Inside("cluster addslotsrange 0 16383");
            SpinWait.SpinUntil(() => Inside("cluster info").Contains("cluster_state:ok"), TimeSpan.FromSeconds(20)).Should().BeTrue();
        }
        _connection = ConnectionMultiplexer.Connect($"{Host}:{Port},allowAdmin=true,connectTimeout=15000,abortConnect=false");
    }

    /// <summary>The host to connect to.</summary>
    public string Host { get; }

    /// <summary>The port to connect to.</summary>
    public int Port { get; }

    /// <summary>The server's address for other containers.</summary>
    public string InnerAddress => _container.IpAddress;

    /// <summary>The test's own view of the data.</summary>
    public IDatabase Db => _connection.GetDatabase();

    /// <summary>Runs a command as an operator would.</summary>
    /// <param name="command">The command and its arguments, separated by spaces.</param>
    /// <returns>The reply.</returns>
    public RedisResult Do(string command)
    {
        string[] words = command.Split(' ');
        return Db.Execute(words[0], words[1..].Cast<object>().ToArray());
    }

    /// <summary>Runs a command with <c>redis-cli</c> in the container, which gets through when no client library does.</summary>
    /// <param name="command">The command and its arguments, separated by spaces.</param>
    /// <returns>What it printed.</returns>
    public string Inside(string command)
    {
        ExecResult result = _container.ExecAsync(["redis-cli", .. command.Split(' ')]).GetAwaiter().GetResult();
        result.ExitCode.Should().Be(0, result.Stderr);
        return result.Stdout;
    }

    /// <summary>Removes the server.</summary>
    public void Dispose()
    {
        _connection.Dispose();
        _container.DisposeAsync().AsTask().GetAwaiter().GetResult();
    }
}

/// <summary>
///     What a worker on Redis does when the server is away, does not serve, loses an answer, or is not the one it was (production review
///     2026-12-25: NET-1, NET-9, NET-10, NET-11, NET-18, NET-20). The server is the suite's own behind an <see cref="OutageProxy" />, or a
///     private one where the test changes its settings. Every case self-skips when there is none.
/// </summary>
[TestClass]
[TestCategory("Integration")]
public class RedisOutageTests
{
    private static readonly string[] _clients = { "StackExchange", "NRedisStack", "ServiceStack" };

    /// <summary>The three clients, for tests that all must pass.</summary>
    public static IEnumerable<object[]> Clients => _clients.Select(client => new object[] { client });

    [TestMethod]
    [DataRow("set", false)]
    [DataRow("append", true)]
    [DataRow("rename", true)]
    public void TransientSnapshot_RecoversWholeBytes(string command, bool reached)
    {
        using var route = NewProxy();
        var backend = Backend("StackExchange", Url(route), RedisSession.UniquePrefix());
        using var lifetime = backend as IDisposable;
        var body = new byte[command == "set" ? 100 : 512 * 1024];
        new Random(13).NextBytes(body);
        var lost = route.Lose(command, reached);
        backend.SaveSnapshot(body);
        Assert.IsTrue(lost.Happened);
        CollectionAssert.AreEqual(body, backend.LoadSnapshot());
    }

    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void TransientStartup_RedisRetriesInterruptedSnapshotRead(string client)
    {
        using var route = NewProxy();
        string prefix = "initial-" + Guid.NewGuid().ToString("N");
        var backend = Backend(client, Url(route), prefix);
        using var lifetime = backend as IDisposable;
        var lost = route.Lose("getrange", reached: false);
        var storage = new JournalStorage(backend);
        Assert.IsTrue(lost.Happened);
        Assert.AreEqual(0, storage.GetAllStudies().Count);
    }

    [TestMethod]
    [DataRow("StackExchange", "")]
    [DataRow("NRedisStack", "")]
    [DataRow("StackExchange", "{}")]
    public void TransientAllocation_LostCounterReplyDoesNotConsumeTwoNumbers(string client, string tag)
    {
        using var route = NewProxy();
        using var direct = RedisSession.RawConnection();
        string prefix = tag + RedisSession.UniquePrefix();
        var backend = Backend(client, Url(route), prefix, cluster: true);
        using var lifetime = backend as IDisposable;
        var storage = new JournalStorage(backend);
        var lost = route.Lose("incr", reached: true);
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "once");
        Assert.IsTrue(lost.Happened);
        Assert.AreEqual(0L, (long)direct.GetDatabase().StringGet(RedisJournalProtocol.LogNumberKey(prefix)));
        Assert.AreEqual(1, Records(direct.GetDatabase(), prefix).Count);
        Assert.AreEqual(id, storage.GetStudyIdFromName("once"));
    }

    private static OutageProxy NewProxy()
    {
        RedisSession.EnsureReachable();
        RedisEndpoint server = RedisUrl.Parse(RedisSession.Url);
        return new OutageProxy(server.Host, server.Port);
    }

    private static JournalRedisBackend Backend(string client, string url, string prefix, bool cluster = false, TimeSpan? tolerance = null)
    {
        TimeSpan quiet = TimeSpan.FromMilliseconds(250), look = TimeSpan.FromMilliseconds(300), fill = TimeSpan.FromSeconds(1);
        return client switch
        {
            "StackExchange" => new StackExchangeJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill, OutageTolerance = tolerance },
            "NRedisStack" => new NRedisStackJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill, OutageTolerance = tolerance },
            "ServiceStack" => new ServiceStackJournalRedisBackend(url, cluster, prefix) { QuietTime = quiet, LookAfter = look, FillAfter = fill, OutageTolerance = tolerance },
            _ => throw new ArgumentOutOfRangeException(nameof(client), client, null),
        };
    }

    private static string Url(OutageProxy proxy, string options = "") => $"redis://127.0.0.1:{proxy.Port}/0{options}";

    private static string Url(PrivateRedis server, string options = "") => $"redis://{server.Host}:{server.Port}/0{options}";

    private static List<string> Records(IDatabase db, string prefix)
    {
        long last = (long?)db.StringGet(RedisJournalProtocol.LogNumberKey(prefix)) ?? -1;
        return Enumerable.Range(0, (int)last + 1).Select(i => (string?)db.StringGet(RedisJournalProtocol.LogKey(prefix, i)) ?? "(missing)").ToList();
    }

    private static List<int> Operations(IDatabase db, string prefix)
        => Records(db, prefix).Select(record => (int)(long)((OrderedDict<string, object?>)PyJson.Loads(record)!)["op_code"]!).ToList();

    /// <summary>
    ///     The connection breaks in the middle of a write, once for each kind of write. Whether the server had carried it out or not, the record is
    ///     in the journal exactly once.
    /// </summary>
    /// <param name="client">The client package.</param>
    /// <param name="reached">Whether the server got the command, so that only its answer is lost.</param>
    /// <param name="forgotten">Whether the server then also loses the record, because it fails over at that moment.</param>
    [TestMethod]
    [DataRow("StackExchange", true, false)]
    [DataRow("StackExchange", false, false)]
    [DataRow("StackExchange", true, true)]
    [DataRow("NRedisStack", true, false)]
    [DataRow("ServiceStack", true, false)]
    [DataRow("ServiceStack", false, false)]
    [DataRow("ServiceStack", true, true)]
    public void AWriteWhoseAnswerIsLost_IsDoneOnce(string client, bool reached, bool forgotten)
    {
        using OutageProxy proxy = NewProxy();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var storage = new JournalStorage(Backend(client, Url(proxy), prefix));

        // What one script writes goes to a replica in one step, so the records of a batch are lost together.
        void Breaking(string word, Action write, int records = 1)
        {
            OutageProxy.Loss loss = proxy.Lose(word, reached, forgotten
                ? () =>
                {
                    long last = db.StringDecrement(RedisJournalProtocol.LogNumberKey(prefix), records) + records;
                    for (int i = 0; i < records; i++)
                        db.KeyDelete(RedisJournalProtocol.LogKey(prefix, last - i));
                }
                : null);
            write();
            loss.Happened.Should().BeTrue($"the write of \"{word}\" must have met the break");
        }

        Study study = null!;
        Breaking("study_name", () => study = Optuna.CreateStudy(studyName: "s", storage: storage));
        Breaking("user_attr", () => study.SetUserAttr("a", 1));
        Trial trial = null!;
        Breaking("datetime_start", () => trial = study.Ask());
        Breaking("param_name", () => trial.SuggestFloat("x", 2, 2));
        Breaking("intermediate_value", () => trial.Report(0.5, 1));
        Breaking("system_attr", () => storage.SetTrialSystemAttrs(trial.TrialId, new OrderedDict<string, object?> { ["b"] = 1, ["c"] = 2 }), records: 2);
        Breaking("datetime_complete", () => study.Tell(trial, 4));
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.0 });
        Trial claimed = null!;
        Breaking("datetime_start", () => claimed = study.Ask()); // a claim
        claimed.SuggestFloat("x", 0, 9).Should().Be(1.0);

        Operations(db, prefix).Should().Equal(0, 2, 4, 5, 7, 9, 9, 6, 4, 6, 5);
        study.Trials.Select(t => (t.State, t.Value)).Should().Equal((TrialState.Complete, 4), (TrialState.Running, null));
    }

    /// <summary>
    ///     The server says that it has a record, and dies before its replica has it, and before the worker has read it back: the one moment in which no
    ///     worker remembers the record.
    /// </summary>
    [TestMethod]
    public void ARecordThatIsAcknowledgedAndNotKept_IsWrittenAgain()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var commands = new HookedCommands(db);
        var storage = new JournalStorage(new HookedBackend(commands, prefix));
        int forgotten = 0;
        // After every second append the server loses what was appended, once.
        int appends = 0;
        commands.AfterAppend = records =>
        {
            if (++appends % 2 == 0)
                return;
            forgotten += records;
            long last = db.StringDecrement(RedisJournalProtocol.LogNumberKey(prefix), records) + records;
            for (int i = 0; i < records; i++)
                db.KeyDelete(RedisJournalProtocol.LogKey(prefix, last - i));
        };

        var study = Optuna.CreateStudy(studyName: "s", storage: storage);
        study.SetUserAttr("a", 1);
        var trial = study.Ask();
        trial.SuggestFloat("x", 2, 2);
        storage.SetTrialSystemAttrs(trial.TrialId, new OrderedDict<string, object?> { ["b"] = 1, ["c"] = 2 });
        study.Tell(trial, 4);
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.0 });
        var claimed = study.Ask();
        claimed.SuggestFloat("x", 0, 9).Should().Be(1.0);
        Optuna.CreateStudy(studyName: "t", storage: storage);
        Optuna.DeleteStudy("t", storage);

        forgotten.Should().Be(12);
        Operations(db, prefix).Should().Equal(0, 2, 4, 5, 9, 9, 6, 4, 6, 5, 0, 1);
        study.Trials.Select(t => (t.State, t.Value)).Should().Equal((TrialState.Complete, 4), (TrialState.Running, null));
    }

    /// <summary>
    ///     The server is away for a while. The workers wait, keep their trials, store the results, and say so in two lines each.
    /// </summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void WhileTheServerIsAway_WorkersKeepTheirTrials(string client)
    {
        using OutageProxy proxy = NewProxy();
        string prefix = RedisSession.UniquePrefix();
        using var log = new LogCapture();
        Optuna.CreateStudy(studyName: "s", storage: new JournalStorage(Backend(client, Url(proxy), prefix)));
        var errors = new ConcurrentQueue<Exception>();
        using var running = new Barrier(5);
        var workers = Enumerable.Range(0, 4).Select(w => new Thread(() =>
        {
            try
            {
                var study = Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(proxy), prefix)), sampler: new RandomSampler(w));
                for (int i = 0; i < 6; i++)
                {
                    var trial = study.Ask();
                    double x = trial.SuggestFloat("x", -1, 1);
                    if (i == 2)
                        running.SignalAndWait(); // everybody has a trial when the server goes
                    Thread.Sleep(20);
                    study.Tell(trial, x * x);
                }
            }
            catch (Exception e)
            {
                errors.Enqueue(e);
                running.RemoveParticipant();
            }
        })).ToList();
        workers.ForEach(t => t.Start());
        running.SignalAndWait();
        proxy.StopFor(TimeSpan.FromSeconds(client == "ServiceStack" ? 4 : 1.5)); // that library tries by itself for a second each time
        workers.ForEach(t => t.Join());

        errors.Should().BeEmpty();
        var trials = Optuna.LoadStudy("s", new JournalStorage(Backend(client, Url(proxy), prefix))).Trials;
        trials.Should().HaveCount(24).And.OnlyContain(t => t.State == TrialState.Complete && t.Value == (double)t.Params["x"]! * (double)t.Params["x"]!);
        string server = $"Redis at 127.0.0.1:{proxy.Port}";
        log.Lines.Where(line => line.Contains(server) && line.Contains("does not answer")).Should().HaveCount(4)
            .And.OnlyContain(line => line.Contains("Running trials are kept"));
        log.Lines.Where(line => line.Contains($"{server} answers again after")).Should().HaveCount(4);
    }

    /// <summary>
    ///     The server is there and cannot serve: it is full, misses its replicas, or runs somebody's endless script. These errors arrive inside the
    ///     journal's own scripts, in Redis's words.
    /// </summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void WhileTheServerCannotServe_WorkersWaitAsWell(string client)
    {
        using var server = new PrivateRedis("--lua-time-limit", "50");
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(storage: new JournalStorage(Backend(client, Url(server), "p")));

        void Meanwhile(string code, Action begin, Action end)
        {
            int lines = log.Lines.Length;
            begin();
            Task later = Task.Delay(client == "ServiceStack" ? 3000 : 700).ContinueWith(_ => end()); // see above
            var trial = study.Ask();
            study.Tell(trial, trial.SuggestFloat("x", 0, 1));
            later.Wait();
            log.Lines.Skip(lines).Where(line => line.Contains("does not answer (" + code)).Should().ContainSingle();
        }

        Meanwhile("OOM", () => server.Do("CONFIG SET maxmemory 1"), () => server.Do("CONFIG SET maxmemory 0"));
        Meanwhile("NOREPLICAS", () => server.Do("CONFIG SET min-replicas-to-write 1"), () => server.Do("CONFIG SET min-replicas-to-write 0"));
        Task endless = null!;
        Meanwhile("BUSY",
            () =>
            {
                endless = Task.Run(() => Record.Exception(() => server.Db.ScriptEvaluate("while true do end")));
                Thread.Sleep(200);
            },
            () => server.Inside("script kill")); // a new connection would be refused as long as the script runs
        endless.Wait();
        study.Trials.Should().HaveCount(3).And.OnlyContain(t => t.State == TrialState.Complete);
    }

    /// <summary>
    ///     A planned failover: the old server stays up as a replica and keeps the connections, the service's name points to the new one. A client that
    ///     holds on to its connection would be refused for ever.
    /// </summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void AServerThatHasBecomeAReplica_IsLeftForTheNewOne(string client)
    {
        using PrivateRedis old = new(), next = new();
        next.Do($"REPLICAOF {old.InnerAddress} 6379");
        using var proxy = new OutageProxy(old.Host, old.Port);
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(storage: new JournalStorage(Backend(client, Url(proxy), "p")));
        var trial = study.Ask();
        trial.SuggestFloat("x", 0, 1);
        SpinWait.SpinUntil(() => Records(next.Db, "p").SequenceEqual(Records(old.Db, "p")), TimeSpan.FromSeconds(20)).Should().BeTrue();

        next.Do("REPLICAOF NO ONE");
        old.Do($"REPLICAOF {next.InnerAddress} 6379");
        proxy.Redirect(next.Host, next.Port);
        var clock = Stopwatch.StartNew();
        study.Tell(trial, 1);

        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(15));
        Operations(next.Db, "p").Should().Equal(0, 4, 5, 6);
        log.Lines.Should().NotContain(line => line.Contains("did not come back"));
    }

    /// <summary>A server that has fallen silent is met by the client's time limit, and the log says it in a few words.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DataRow("StackExchange")]
    [DataRow("NRedisStack")]
    public void AServerThatFallsSilent_IsReportedInAFewWords(string client)
    {
        using OutageProxy proxy = NewProxy();
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(storage: new JournalStorage(
            Backend(client, Url(proxy, "?socket_timeout=0.5"), RedisSession.UniquePrefix())));
        var trial = study.Ask();
        proxy.Freeze();
        Task.Delay(1500).ContinueWith(_ => proxy.Disconnect());
        study.Tell(trial, 1);
        study.Trials.Should().ContainSingle().Which.Value.Should().Be(1);
        log.Lines.Single(line => line.Contains("does not answer")).Should().Contain("does not answer (no answer within 0.5 s). Running trials are kept");
    }

    /// <summary>A tolerance of zero is Python's behavior: the first failure ends the operation.</summary>
    [TestMethod]
    public void WithoutTolerance_TheFirstFailureIsThrown()
    {
        using OutageProxy proxy = NewProxy();
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(storage: new JournalStorage(
            Backend("StackExchange", Url(proxy, "?socket_timeout=0.5"), RedisSession.UniquePrefix(), tolerance: TimeSpan.Zero)));
        proxy.Stop();
        var clock = Stopwatch.StartNew();
        study.Invoking(s => s.Ask()).Should().Throw<RedisConnectionException>();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(4));
        log.Lines.Should().NotContain(line => line.Contains("does not answer"));
        FluentActions.Invoking(() => Backend("StackExchange", Url(proxy), "p", tolerance: TimeSpan.FromSeconds(-1))).Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>Opening a storage does not wait, and the message begins with the reason: nobody listens, or the password is wrong or missing.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DynamicData(nameof(Clients))]
    public void OpeningNeverWaits_AndTheMessageBeginsWithTheReason(string client)
    {
        using var server = new PrivateRedis("--requirepass", "secret");
        using var nobody = new OutageProxy(server.Host, server.Port);
        nobody.Stop();
        using var log = new LogCapture();

        string Opening(string url)
        {
            var clock = Stopwatch.StartNew();
            Exception failure = Record.Exception(() => new JournalStorage(Backend(client, url, "p")))!;
            clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(4)); // ServiceStack.Redis tries by itself for one second
            failure.Should().BeAssignableTo(client == "ServiceStack" ? typeof(ServiceStack.Redis.RedisException) : typeof(RedisException));
            return failure.Message;
        }

        // StackExchange.Redis 2.x does not hand on what the socket said, and sends the next command before it looks at the answer to a password.
        Opening(Url(nobody)).Should().MatchRegex($"^Redis at 127.0.0.1:{nobody.Port} cannot be used: (Connection refused|no connection to 127.0.0.1:{nobody.Port})\\.$");
        Opening(Url(server)).Should().StartWith($"Redis at {server.Host}:{server.Port} cannot be used: NOAUTH");
        Opening($"redis://:wrong@{server.Host}:{server.Port}/0").Should().MatchRegex($"^Redis at {server.Host}:{server.Port} cannot be used: (WRONGPASS|NOAUTH)");
        log.Lines.Should().BeEmpty("a failed opening is told by its exception");
    }
}

/// <summary>Runs an action and returns what it threw.</summary>
internal static class Record
{
    /// <summary>Runs the action.</summary>
    /// <param name="action">The action.</param>
    /// <returns>The exception, or null when there was none.</returns>
    public static Exception? Exception(Action action)
    {
        try
        {
            action();
            return null;
        }
        catch (Exception e)
        {
            return e;
        }
    }
}

/// <summary>A backend on commands that a test can watch and disturb.</summary>
internal sealed class HookedBackend : JournalRedisBackend
{
    /// <summary>Creates the backend, with times that suit a test.</summary>
    /// <param name="commands">The commands.</param>
    /// <param name="prefix">The journal's prefix.</param>
    /// <param name="cluster">Whether to work as on a cluster.</param>
    public HookedBackend(HookedCommands commands, string prefix, bool cluster = false) : base(commands, cluster, prefix)
    {
        QuietTime = TimeSpan.FromMilliseconds(250);
        LookAfter = TimeSpan.FromMilliseconds(300);
        FillAfter = TimeSpan.FromSeconds(1);
    }
}

/// <summary>The journal's commands on a connection of the test's, with places to interfere.</summary>
/// <param name="db">The connection.</param>
internal sealed class HookedCommands(IDatabase db) : IRedisCommands
{
    /// <summary>Runs after the server has acknowledged an append; gets the number of records.</summary>
    public Action<int>? AfterAppend { get; set; }

    /// <summary>Runs after each part of a value has been read; gets the key.</summary>
    public Action<string>? AfterGetRange { get; set; }

    /// <summary>Runs after a part of a value has been stored; gets the key.</summary>
    public Action<string>? AfterPart { get; set; }

    /// <summary>What to report as the number of disturbances.</summary>
    public int Disruptions { get; set; }

    public string Address => "the test";

    public bool RepeatsCommands => false;

    public byte[][] Evaluate(string script, string? route, params byte[][] args)
    {
        var reply = (byte[][])db.ScriptEvaluate(script, route is null ? [] : [route], Array.ConvertAll(args, arg => (RedisValue)arg))!;
        if (script == RedisJournalProtocol.AppendLogScript)
            AfterAppend?.Invoke(args.Length - 5);
        return reply;
    }

    public byte[]? Get(string key) => db.StringGet(key);

    public byte[]?[] GetMany(IReadOnlyList<string> keys) => keys.Select(key => (byte[]?)db.StringGet(key)).ToArray();

    public byte[] GetRange(string key, long start, long end)
    {
        byte[] part = (byte[]?)db.StringGetRange(key, start, end) ?? [];
        AfterGetRange?.Invoke(key);
        return part;
    }

    public void Set(string key, byte[] value) => db.StringSet(key, value);

    public bool SetIfAbsent(string key, byte[] value) => db.StringSet(key, value, when: When.NotExists);

    public long Append(string key, byte[] value)
    {
        long length = db.StringAppend(key, value);
        AfterPart?.Invoke(key);
        return length;
    }

    public long Increment(string key) => db.StringIncrement(key);

    public StorageFailure Classify(Exception failure) => StorageFailure.Permanent;

    public void Renew()
    {
    }

    public Exception CannotOpen(string server, Exception failure) => failure;
}
