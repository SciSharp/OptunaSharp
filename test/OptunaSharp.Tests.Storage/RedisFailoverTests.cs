using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using NumSharp;                          // KeyError
using OptunaSharp.Collections;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages.Journal;
using StackExchange.Redis;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     What workers do when Redis comes back without the last records, as after a failover to a replica that was behind: they put back what they
///     had read, and every trial keeps its own values. The loss is made on a real server, by a script that cuts the end off the journal in one
///     step, so that it looks to the workers exactly like the replica's shorter history. Every case self-skips when Redis is unreachable.
/// </summary>
[TestClass]
[TestCategory("Integration")]
public class RedisFailoverTests
{
    // The time that production gives all workers of a fleet to put their part back. These tests have few workers, all of them awake.
    private static readonly TimeSpan _quiet = TimeSpan.FromMilliseconds(250);

    /// <summary>Opens a storage of its own on the journal, as a worker process does.</summary>
    /// <param name="client">The client package.</param>
    /// <param name="prefix">The journal's prefix.</param>
    /// <param name="snapshotInterval">How many trials apart a snapshot is saved.</param>
    /// <returns>The storage.</returns>
    private static JournalStorage Open(string client, string prefix, int snapshotInterval = 100_000)
        => new(Backend(client, prefix), snapshotInterval);

    /// <summary>
    ///     With a waiting time of zero nobody puts anything back. A worker that had read the lost records ends, and says why; it does not go on
    ///     under numbers that others use, as Python's does. The next one reads the journal as the server has it, also when a snapshot of
    ///     the lost history is still there.
    /// </summary>
    /// <param name="snapshot">Whether a snapshot survives that knows more than the journal.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void WithoutWaiting_AWorkerEnds_AndTheNextOneReadsWhatIsThere(bool snapshot)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        JournalStorage OpenWithoutWaiting() => new(
            new StackExchangeJournalRedisBackend(RedisSession.Url, prefix: prefix) { QuietTime = _quiet, OutageTolerance = TimeSpan.Zero },
            snapshotInterval: snapshot ? 2 : 100_000);
        Study study = Optuna.CreateStudy(studyName: "s", storage: OpenWithoutWaiting(), sampler: new RandomSampler(1));
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 5);
        (RedisKey Key, RedisValue Value)[] kept = new[] { RedisJournalProtocol.OwnSnapshotKey(prefix), RedisJournalProtocol.SnapshotMarkKey(prefix) }
            .Select(key => ((RedisKey)key, db.StringGet(key))).ToArray();
        kept.Should().OnlyContain(pair => pair.Value.HasValue == snapshot);

        Lose(db, prefix, 7); // two trials, of three records each, and the end of the one before
        if (snapshot)
            foreach ((RedisKey key, RedisValue value) in kept)
                db.StringSet(key, value);
        List<string> left = Records(db, prefix);

        study.Invoking(s => s.Ask()).Should().Throw<StorageInternalError>()
            .WithMessage("Redis at * has come back without the last records of the journal*Start it again*");
        Records(db, prefix).Should().Equal(left, "nothing is put back");

        Study next = Optuna.LoadStudy("s", OpenWithoutWaiting(), sampler: new RandomSampler(2));
        next.Trials.Select(t => t.State).Should().Equal(TrialState.Complete, TrialState.Complete, TrialState.Running);
        next.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 2);
        next.Trials.Should().HaveCount(5);
        study.Invoking(s => s.Ask()).Should().Throw<StorageInternalError>("the old worker still holds the lost history");
    }

    private static JournalRedisBackend Backend(string client, string prefix) => client switch
    {
        "StackExchange" => new StackExchangeJournalRedisBackend(RedisSession.Url, prefix: prefix) { QuietTime = _quiet },
        "NRedisStack" => new NRedisStackJournalRedisBackend(RedisSession.Url, prefix: prefix) { QuietTime = _quiet },
        "ServiceStack" => new ServiceStackJournalRedisBackend(RedisSession.Url, prefix: prefix) { QuietTime = _quiet },
        _ => throw new ArgumentOutOfRangeException(nameof(client), client, null),
    };

    /// <summary>Cuts the last records off a journal, in one step, and the snapshot with them when it contains one of them.</summary>
    /// <param name="db">The server.</param>
    /// <param name="prefix">The journal's prefix.</param>
    /// <param name="count">How many records to lose.</param>
    /// <returns>The number of the last record that is left.</returns>
    private static long Lose(IDatabase db, string prefix, int count)
    {
        // The snapshot goes first. A worker may save one in between; that one is then ahead of the journal, which a real replica cannot
        // have but a cluster can, and the workers must get along with it as well.
        var snapshot = (byte[]?)db.StringGet(RedisJournalProtocol.OwnSnapshotKey(prefix));
        long last = (long?)db.StringGet(RedisJournalProtocol.LogNumberKey(prefix)) ?? -1;
        if (snapshot is not null && JournalStorageReplayResult.TryDeserialize(snapshot)!.LogNumberRead > last - count + 1)
            db.KeyDelete(RedisJournalProtocol.OwnSnapshotKey(prefix));
        return (long)db.ScriptEvaluate(
            """
            local counter = ARGV[1] .. ':log_number'
            local last = tonumber(redis.call('get', counter) or '-1')
            local left = math.max(-1, last - tonumber(ARGV[2]))
            for i = left + 1, last do redis.call('del', ARGV[1] .. ':log:' .. i) end
            if left < 0 then redis.call('del', counter) else redis.call('set', counter, left) end
            return left
            """, values: [prefix, count]);
    }

    /// <summary>The journal as it is stored.</summary>
    /// <param name="db">The server.</param>
    /// <param name="prefix">The journal's prefix.</param>
    /// <returns>The records' texts.</returns>
    private static List<string> Records(IDatabase db, string prefix)
    {
        long last = (long?)db.StringGet(RedisJournalProtocol.LogNumberKey(prefix)) ?? -1;
        return Enumerable.Range(0, (int)last + 1).Select(i => (string?)db.StringGet(RedisJournalProtocol.LogKey(prefix, i)) ?? "(missing)").ToList();
    }

    private static double Value(FrozenTrial trial) => (double)trial.Params["x"]! * (double)trial.Params["x"]! + (double)trial.Params["y"]!;

    /// <summary>
    ///     A fleet at work while the server loses its last records again and again. Every result that a worker was told is stored must be there in
    ///     the end, once, under the parameters it belongs to.
    /// </summary>
    /// <param name="client">The client package.</param>
    /// <param name="snapshotInterval">How many trials apart a snapshot is saved.</param>
    [TestMethod]
    [DataRow("StackExchange", 100_000)]
    [DataRow("StackExchange", 7)]
    [DataRow("NRedisStack", 7)]
    public void AFleet_LosesNoResult_HoweverOftenTheServerForgetsTheLastRecords(string client, int snapshotInterval)
    {
        RedisSession.EnsureReachable();
        const int workers = 6;
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        Optuna.CreateStudy(studyName: "s", storage: Open(client, prefix, snapshotInterval));

        var told = new ConcurrentBag<double>();
        var errors = new ConcurrentQueue<Exception>();
        using var start = new Barrier(workers + 1);
        bool stop = false;
        int losses = 0, lost = 0;
        var threads = Enumerable.Range(0, workers).Select(w => new Thread(() =>
        {
            try
            {
                var random = new Random(w);
                var study = Optuna.LoadStudy("s", Open(client, prefix, snapshotInterval), sampler: new RandomSampler(w));
                start.SignalAndWait();
                while (!Volatile.Read(ref stop))
                {
                    var trial = study.Ask();
                    double x = trial.SuggestFloat("x", -10, 10);
                    trial.SetUserAttr("worker", w);
                    // Most trials are short; some are still running when several losses have passed.
                    Thread.Sleep(random.Next(10) == 0 ? random.Next(300, 900) : random.Next(5));
                    double y = trial.SuggestFloat("y", -10, 10);
                    trial.SetUserAttr("product", x * y);
                    study.Tell(trial, x * x + y);
                    told.Add(x * x + y);
                }
                start.SignalAndWait();
                _ = study.Trials; // the last loss is noticed at the next operation, which a worker at work always has
            }
            catch (Exception e)
            {
                errors.Enqueue(e);
                start.RemoveParticipant();
            }
        })).ToList();
        threads.ForEach(t => t.Start());

        start.SignalAndWait();
        // Another seed gives another run: OPTUNASHARP_FLEET_SEED.
        var failures = new Random(int.TryParse(Environment.GetEnvironmentVariable("OPTUNASHARP_FLEET_SEED"), out int seed) ? seed : 42);
        for (DateTime end = DateTime.UtcNow.AddSeconds(8); DateTime.UtcNow < end && errors.IsEmpty; losses++)
        {
            Thread.Sleep(failures.Next(100, 900));
            int count = failures.Next(1, 60);
            lost += count;
            Lose(db, prefix, count);
        }
        Volatile.Write(ref stop, true);
        start.SignalAndWait();
        threads.ForEach(t => t.Join());

        errors.Should().BeEmpty();
        var trials = Optuna.LoadStudy("s", Open(client, prefix)).Trials;
        Console.WriteLine($"{losses} losses of {lost} records in all; {told.Count} results told, {trials.Count} trials stored, " +
            $"{trials.Count(t => t.State == TrialState.Running)} of them running");
        trials.Where(t => t.State == TrialState.Complete).Select(t => t.Value!.Value).Should().BeEquivalentTo(told);
        trials.Should().OnlyContain(t => t.State == TrialState.Complete || t.State == TrialState.Running);
        foreach (FrozenTrial trial in trials.Where(t => t.State == TrialState.Complete))
        {
            trial.Value.Should().Be(Value(trial), "trial {0} keeps its own values", trial.Number);
            trial.UserAttrs["product"].Should().Be((double)trial.Params["x"]! * (double)trial.Params["y"]!);
        }
        losses.Should().BeGreaterThan(5);
    }

    private sealed class RollbackSampler(Action rollback) : RandomSampler(3)
    {
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
            => rollback();
    }

    [TestMethod]
    [DataRow("StackExchange")]
    [DataRow("NRedisStack")]
    [DataRow("ServiceStack")]
    public void RepairDuringTell_ARepairRecordCannotReleaseTheOwnersToken(string client)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        var db = mux.GetDatabase();
        var storage = Open(client, prefix);
        var sampler = new RollbackSampler(() =>
        {
            // The replica lost our last attribute and a different worker filled its
            // slot. Recovery must append one repair record before the real result.
            Lose(db, prefix, 1);
            Open(client, prefix).SetTrialSystemAttr(0, "concurrent", true);
        });
        var study = Optuna.CreateStudy(storage: storage, studyName: "shared", sampler: sampler);
        var trial = study.Ask();
        trial.SetUserAttr("original", true);
        study.Tell(trial, Math.BitIncrement(0.5));

        var stored = Optuna.LoadStudy("shared", Open(client, prefix)).Trials.Single();
        Assert.AreEqual(Math.BitIncrement(0.5), stored.Value);
        Assert.AreEqual(true, stored.UserAttrs["original"]);
        Assert.AreEqual(true, stored.SystemAttrs["concurrent"]);
    }

    private static int Objective(Study study, double x, double y)
    {
        var trial = study.Ask();
        trial.SetUserAttr("made for", x);
        study.Tell(trial, trial.SuggestFloat("x", x, x) * x + trial.SuggestFloat("y", y, y));
        return trial.Number;
    }

    /// <summary>The finished trials as (x, y, value), in their order.</summary>
    private static List<(double X, double Y, double Value)> Results(Study study)
        => study.Trials.Where(t => t.State == TrialState.Complete)
            .Select(t => ((double)t.Params["x"]!, (double)t.Params["y"]!, t.Value!.Value)).ToList();

    /// <summary>
    ///     Nobody has written since: the records are put back exactly as they were, so that every worker, Python's included, finds the journal it
    ///     knows, and the running trial goes on.
    /// </summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DataRow("StackExchange")]
    [DataRow("NRedisStack")]
    [DataRow("ServiceStack")]
    public void LostRecords_ArePutBackAsTheyWere(string client)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        using var log = new LogCapture();
        var storage = Open(client, prefix);
        var study = Optuna.CreateStudy(storage: storage);
        Objective(study, 1, 2);
        Objective(study, 3, 4);
        var trial = study.Ask();
        double x = trial.SuggestFloat("x", 5, 5);
        List<string> before = Records(db, prefix);
        object history = storage.History;

        Lose(db, prefix, 7);
        trial.SetUserAttr("marker", 1);

        List<string> after = Records(db, prefix);
        after.Take(before.Count).Should().Equal(before);
        after.Should().HaveCount(before.Count + 1);
        after[^1].Should().Contain("marker");
        study.Tell(trial, x * x + trial.SuggestFloat("y", 6, 6));
        Results(study).Should().Equal((1, 2, 3), (3, 4, 13), (5, 6, 31));
        storage.History.Should().BeSameAs(history, "it is the same history again, so that no cache has to go");
        log.Lines.Where(line => line.Contains("has come back without")).Should().ContainSingle()
            .Which.Should().Contain("without the last 7 records of the journal").And.EndWith("They have been put back from this worker's memory.");
    }

    /// <summary>
    ///     A worker that opened the journal after the loss has written already. The trials of the others are found again, or put back behind the
    ///     new ones, and everything that is stored under an old id or number reaches its own trial.
    /// </summary>
    /// <param name="client">The client package.</param>
    /// <param name="byNumber">Whether the results are told by the trial's number, as an application does that only remembers that.</param>
    [TestMethod]
    [DataRow("StackExchange", false)]
    [DataRow("StackExchange", true)]
    [DataRow("ServiceStack", false)]
    public void WhenOthersHaveWrittenSince_EveryTrialKeepsItsOwnValues(string client, bool byNumber)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        using var log = new LogCapture();
        var a = Optuna.CreateStudy(studyName: "s", storage: Open(client, prefix));
        var b = Optuna.LoadStudy("s", Open(client, prefix));
        Objective(a, 1, 1);
        int records = Records(db, prefix).Count;
        var slow = a.Ask(); // trial 1, on worker a
        double x = slow.SuggestFloat("x", 2, 2);
        Objective(b, 3, 3); // trial 2, finished by worker b
        var other = b.Ask(); // trial 3, on worker b
        other.SuggestFloat("x", 4, 4);
        _ = a.Trials; // worker a has read all that

        Lose(db, prefix, Records(db, prefix).Count - records);
        var c = Optuna.LoadStudy("s", Open(client, prefix)); // a new worker, which knows nothing of trials 1 to 3
        Objective(c, 7, 7);
        var running = c.Ask();
        running.SuggestFloat("x", 8, 8);

        // Both old trials go on, although the journal's trials 1 and 2 are the new worker's now.
        double y = slow.SuggestFloat("y", 2, 2);
        slow.SetUserAttr("late", "a");
        if (byNumber)
            a.Tell(slow.Number, x * x + y);
        else
            a.Tell(slow, x * x + y);
        b.Tell(other, 16 + other.SuggestFloat("y", 4, 4));
        c.Tell(running, 64 + running.SuggestFloat("y", 8, 8));
        Objective(a, 9, 9);

        foreach (Study study in new[] { a, b, c, Optuna.LoadStudy("s", Open(client, prefix)) })
        {
            Results(study).Should().BeEquivalentTo(new[] { (1.0, 1.0, 2.0), (2, 2, 6), (3, 3, 12), (4, 4, 20), (7, 7, 56), (8, 8, 72), (9, 9, 90) });
            study.Trials.Should().OnlyContain(t => t.State == TrialState.Complete).And.HaveCount(7);
            study.Trials.Select(t => t.Number).Should().Equal(0, 1, 2, 3, 4, 5, 6);
            study.Trials.Single(t => t.UserAttrs.ContainsKey("late")).Value.Should().Be(6);
        }
        log.Lines.Where(line => line.Contains("trial 1 goes on as trial")).Should().ContainSingle();
    }

    /// <summary>Redis without persistence has restarted. The workers write the whole study anew, with all it had.</summary>
    /// <param name="client">The client package.</param>
    [TestMethod]
    [DataRow("StackExchange")]
    [DataRow("ServiceStack")]
    public void WhenTheServerIsEmpty_TheStudyIsWrittenAnew(string client)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var study = Optuna.CreateStudy(studyName: "s", storage: Open(client, prefix), directions: [StudyDirection.Minimize, StudyDirection.Maximize]);
        study.SetUserAttr("owner", new OrderedDict<string, object?> { ["team"] = "a", ["tags"] = new List<object?> { 1L, null, 2.5, "ä" } });
        study.SetMetricNames(["loss", "accuracy"]);
        for (int i = 0; i < 3; i++)
        {
            var t = study.Ask();
            study.Tell(t, [t.SuggestFloat("x", -3, 3, log: false), t.SuggestInt("k", 1, 9) + t.SuggestCategorical("c", new[] { 1L, 2L })]);
        }
        var failed = study.Ask();
        failed.SuggestFloat("x", -3, 3);
        study.Tell(failed, state: TrialState.Fail);
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.5 }, userAttrs: new OrderedDict<string, object?> { ["why"] = "asked for" });
        var running = study.Ask(); // takes the enqueued one
        study.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 0.5 });
        List<FrozenTrial> before = study.Trials.Select(t => t.DeepCopy()).ToList();

        db.KeyDelete(Enumerable.Range(0, Records(db, prefix).Count).Select(i => (RedisKey)RedisJournalProtocol.LogKey(prefix, i))
            .Append(RedisJournalProtocol.LogNumberKey(prefix)).ToArray());

        List<FrozenTrial> after = study.Trials;
        after.Should().Equal(before, "every trial is back with its id, number, times, parameters, attributes and values");
        var fresh = Optuna.LoadStudy("s", Open(client, prefix));
        fresh.Trials.Should().Equal(before);
        fresh.Directions.Should().Equal(StudyDirection.Minimize, StudyDirection.Maximize);
        PyJson.Dumps(fresh.UserAttrs["owner"]).Should().Be(PyJson.Dumps(study.UserAttrs["owner"]));
        fresh.MetricNames.Should().Equal("loss", "accuracy");
        running.SuggestFloat("x", -3, 3).Should().Be(1.5);
        study.Tell(running, [1.0, 2.0]);
        fresh.Ask().SuggestFloat("x", -3, 3).Should().Be(0.5, "the trial that was still waiting is waiting again, once");
        fresh.Trials.Should().HaveCount(6);
    }

    /// <summary>
    ///     The server is empty, and before this worker comes back another one has created a study of its own, which has taken the first place.
    ///     Each study object goes on with its own study.
    /// </summary>
    [TestMethod]
    public void WhenAnotherStudyHasTakenThePlace_EveryStudyObjectKeepsItsStudy()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var storage = Open("StackExchange", prefix);
        var first = Optuna.CreateStudy(studyName: "first", storage: storage);
        var second = Optuna.CreateStudy(studyName: "second", storage: storage, direction: StudyDirection.Maximize);
        Objective(first, 1, 1);
        Objective(second, 2, 2);
        Objective(first, 3, 3);
        Lose(db, prefix, 1000);
        var foreign = Optuna.CreateStudy(studyName: "foreign", storage: Open("StackExchange", prefix));
        Objective(foreign, 7, 7);

        Objective(second, 4, 4);
        Objective(first, 5, 5);
        first.SetUserAttr("is", "first");
        second.SetUserAttr("is", "second");

        // The first trial of all had its place taken; the others got theirs back.
        Results(first).Should().BeEquivalentTo(new[] { (1.0, 1.0, 2.0), (3, 3, 12), (5, 5, 30) });
        Results(second).Should().Equal((2, 2, 6), (4, 4, 20));
        Results(foreign).Should().Equal((7, 7, 56));
        storage.GetAllStudies().Select(s => (s.StudyName, s.StudyId)).Should().OnlyHaveUniqueItems().And.Contain(("first", first.StudyId))
            .And.Contain(("second", second.StudyId)).And.HaveCount(3);
        var foreignHere = Optuna.LoadStudy("foreign", storage);
        Objective(foreignHere, 8, 8);
        Results(foreign).Should().Equal((7, 7, 56), (8, 8, 72));
        foreach (string name in new[] { "first", "second", "foreign" })
        {
            storage.GetStudyNameFromId(storage.GetStudyIdFromName(name)).Should().Be(name);
            Results(Optuna.LoadStudy(name, Open("StackExchange", prefix))).Should().Equal(Results(Optuna.LoadStudy(name, storage)));
        }
        first.UserAttrs["is"].Should().Be("first");
        second.Direction.Should().Be(StudyDirection.Maximize);
        Optuna.CreateStudy(studyName: "later", storage: storage).Trials.Should().BeEmpty();
        Optuna.DeleteStudy("foreign", storage);
        foreign.Invoking(s => s.Trials).Should().Throw<KeyError>();
        Results(first).Should().HaveCount(3);
    }

    /// <summary>
    ///     A study that never had a trial comes back when the server loses its deletion, because nothing tells the other workers that it was deleted. The storage
    ///     that has deleted it can begin it anew all the same. A study of that name that somebody else has created stays, and so does one that is in use.
    /// </summary>
    /// <param name="snapshotInterval">How many studies or trials apart a snapshot is saved; the worker goes over to the new history from it.</param>
    [TestMethod]
    [DataRow(100_000)]
    [DataRow(1)]
    public void AnEmptyStudyThatIsBack_DoesNotKeepItsNameFromItsOwner(int snapshotInterval)
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        JournalStorage mine = Open("StackExchange", prefix, snapshotInterval), theirs = Open("StackExchange", prefix, snapshotInterval);
        Optuna.CreateStudy(studyName: "first", storage: theirs);
        int written = 0;
        void DeleteAndLoseIt()
        {
            Optuna.DeleteStudy("s", mine);
            Lose(db, prefix, 1);
            Optuna.CreateStudy(studyName: "written since " + written++, storage: theirs); // so that the lost record cannot simply be put back
        }

        Optuna.CreateStudy(studyName: "s", storage: mine);
        theirs.GetAllStudies().Should().HaveCount(2);
        DeleteAndLoseIt();
        Optuna.CreateStudy(studyName: "s", storage: mine).Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 2);
        Optuna.LoadStudy("s", theirs).Trials.Should().HaveCount(2);
        theirs.GetAllStudies().Count(s => s.StudyName == "s").Should().Be(1);

        // In use: another worker has enqueued a trial in the study that is back.
        Optuna.DeleteStudy("s", mine);
        Optuna.CreateStudy(studyName: "s", storage: mine);
        theirs.GetAllStudies();
        DeleteAndLoseIt();
        Optuna.LoadStudy("s", theirs).EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.0 });
        mine.GetAllStudies().Count(s => s.StudyName == "s").Should().Be(1);
        mine.Invoking(storage => Optuna.CreateStudy(studyName: "s", storage: storage)).Should().Throw<DuplicatedStudyError>();
        Optuna.LoadStudy("s", mine).Trials.Should().ContainSingle("the enqueued trial is still there").Which.State.Should().Be(TrialState.Waiting);

        // Somebody else's: created after this storage has deleted its own.
        Optuna.DeleteStudy("s", mine);
        Optuna.CreateStudy(studyName: "s", storage: theirs);
        mine.Invoking(storage => Optuna.CreateStudy(studyName: "s", storage: storage)).Should().Throw<DuplicatedStudyError>();
    }

    /// <summary>
    ///     Two workers create a study of the same name, and the server loses the first creation in between. The first worker is told that the name is taken, as
    ///     it would have been without the loss; it does not take the other one's study for its own.
    /// </summary>
    [TestMethod]
    public void AStudyCreatedByAnotherWorker_AfterALoss_IsNotTakenForOnesOwn()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        JournalStorage mine = Open("StackExchange", prefix), theirs = Open("StackExchange", prefix);
        Optuna.CreateStudy(studyName: "first", storage: mine);
        Optuna.CreateStudy(studyName: "second", storage: mine);
        Lose(db, prefix, 1);
        Optuna.CreateStudy(studyName: "s", storage: theirs);

        // The loss is noticed at this very operation, so it is written a second time.
        mine.Invoking(storage => Optuna.CreateStudy(studyName: "s", storage: storage)).Should().Throw<DuplicatedStudyError>();
        Optuna.CreateStudy(studyName: "s", storage: mine, loadIfExists: true).Should().NotBeNull();
        mine.GetAllStudies().Select(s => s.StudyName).Should().BeEquivalentTo("first", "s", "second");
    }

    /// <summary>
    ///     An enqueued trial was taken by two workers, because the server lost the first claim. Both go on, and both results are kept, each under
    ///     a trial of its own.
    /// </summary>
    [TestMethod]
    public void AClaimThatIsLost_AndTakenByAnotherWorker_BecomesATrialOfItsOwn()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var a = Optuna.CreateStudy(studyName: "s", storage: Open("StackExchange", prefix));
        var b = Optuna.LoadStudy("s", Open("StackExchange", prefix));
        a.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 1.0 });
        a.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 2.0 });
        int records = Records(db, prefix).Count;
        var mine = a.Ask(); // the first one
        mine.SuggestFloat("x", 0, 9).Should().Be(1.0);
        Lose(db, prefix, Records(db, prefix).Count - records);

        var theirs = b.Ask(); // the first one as well
        theirs.SuggestFloat("x", 0, 9).Should().Be(1.0);
        a.Tell(mine, 10);
        b.Tell(theirs, 20);

        foreach (Study study in new[] { a, b })
        {
            study.Trials.Select(t => (t.State, t.Value, X: t.Params.GetValueOrDefault("x"))).Should().Equal(
                (TrialState.Complete, 20, 1.0), (TrialState.Waiting, null, null), (TrialState.Complete, 10, 1.0));
        }
        var next = a.Ask();
        next.SuggestFloat("x", 0, 9).Should().Be(2.0, "the other enqueued trial is still there for whoever asks next");
        a.Tell(next, 30);
        a.Trials.Select(t => t.Value).Should().Equal(20, 30, 10);
    }

    /// <summary>
    ///     A trial that has moved still runs under its old number when the journal's own trial of that number is waiting to be taken. The worker
    ///     leaves it to others for as long as the numbers could be confused.
    /// </summary>
    [TestMethod]
    public void AWaitingTrialWithTheNumberOfAMovedOne_IsTakenOnlyWhenThatHasEnded()
    {
        RedisSession.EnsureReachable();
        string prefix = RedisSession.UniquePrefix();
        using var mux = RedisSession.RawConnection();
        IDatabase db = mux.GetDatabase();
        var a = Optuna.CreateStudy(studyName: "s", storage: Open("StackExchange", prefix));
        var mine = a.Ask(); // trial 0
        mine.SuggestFloat("x", 1, 1);
        Lose(db, prefix, 2);
        var b = Optuna.LoadStudy("s", Open("StackExchange", prefix));
        b.EnqueueTrial(new OrderedDict<string, object?> { ["x"] = 5.0 }); // trial 0 of the new history

        var next = a.Ask(); // must not be the enqueued one, whose id is the one that `mine` holds
        next.SuggestFloat("x", 0, 9).Should().NotBe(5.0);
        a.Tell(next, 2);
        a.Tell(mine, 1);
        var enqueued = a.Ask();
        enqueued.SuggestFloat("x", 0, 9).Should().Be(5.0);
        a.Tell(enqueued, 5);

        b.Trials.Select(t => t.Value).Should().BeEquivalentTo(new double?[] { 5, 1, 2 });
        b.Trials.Single(t => t.Value == 1).Params["x"].Should().Be(1.0);
    }
}
