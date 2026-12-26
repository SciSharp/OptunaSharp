using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Internal;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     The parts that repair a journal after its server has come back without the last records, each for itself and without a server: what a storage
///     remembers (<see cref="JournalTail" />), what is missing (<see cref="JournalStorageReplayResult.CompareWith" />), and where everything is
///     afterwards (<see cref="JournalPlaces" />). How a fleet fares with them is tried in <c>OptunaSharp.Tests.Storage</c>, in a simulation and on real
///     servers.
/// </summary>
[TestClass]
public class JournalRepairTests
{
    private const string Float = "{\\\"name\\\": \\\"FloatDistribution\\\", \\\"attributes\\\": {\\\"step\\\": null, \\\"low\\\": 0.0, \\\"high\\\": 9.0, \\\"log\\\": false}}";

    private static byte[] Bytes(string text) => Encoding.UTF8.GetBytes(text);

    private static string Sha(byte[] bytes) => Convert.ToHexString(SHA1.HashData(bytes)).ToLowerInvariant();

    // ------------------------------------------------------------------ what a storage remembers

    /// <summary>The server computes the same hash from its own records, so it must cover exactly the records that it says it covers.</summary>
    [TestMethod]
    public void TheMark_CoversTheLastRecords()
    {
        var tail = new JournalTail();
        tail.Mark.Should().BeEmpty("nothing has been read");
        for (int i = 0; i < 3; i++)
            tail.Add(Bytes($"record {i};"));
        tail.Mark.Should().Be("3:" + Sha(Bytes("record 0;record 1;record 2;")));
        for (int i = 3; i < 20; i++)
            tail.Add(Bytes($"record {i};"));
        tail.Mark.Should().Be("8:" + Sha(Bytes(string.Concat(Enumerable.Range(12, 8).Select(i => $"record {i};")))));
        tail.MarkAt(5).Should().Be("6:" + Sha(Bytes(string.Concat(Enumerable.Range(0, 6).Select(i => $"record {i};")))));
    }

    /// <summary>
    ///     A worker may have to repeat what it has written in one call, and the same bytes may get the same numbers again. So the mark goes back to a record
    ///     that is not of that call. It covers no more than it has to, because the server computes it at every operation.
    /// </summary>
    [TestMethod]
    public void TheMark_GoesBackBeyondTheLastCall()
    {
        string[] records = [Study("s"), Trial(0, 1), Param(0, "x", 1), Param(0, "y", 2), Attr(0, "a", 1), Attr(0, "b", 2), Attr(0, "c", 3), Attr(0, "d", 4), Finish(0, 1, 9)];
        var tail = new JournalTail();
        foreach (string record in records)
            tail.Add(Bytes(record));
        int Covered(long last) => tail.MarkAt(last)[0] - '0';
        Enumerable.Range(0, records.Length).Select(number => Covered(number)).Should().Equal(1, 2, 3, 3, 3, 3, 4, 5, 3);
        tail.MarkAt(7).Should().Be("5:" + Sha(Bytes(string.Concat(records[3..8]))));

        // Other workers' records in between end a call as well, whatever the operation. Rustuna writes no blanks.
        tail.Add(Bytes(Attr(0, "e", 5)));
        tail.Add(Bytes(Attr(0, "f", 6).Replace("\"worker_id\": \"w\"", "\"worker_id\": \"v\"")));
        tail.Add(Bytes(Attr(0, "g", 7)));
        Covered(11).Should().Be(3);
        for (int i = 0; i < 5; i++)
            tail.Add(Bytes($"{{\"op_code\":8,\"worker_id\":\"r\",\"trial_id\":0,\"user_attr\":{{\"{i}\":0}}}}"));
        Covered(16).Should().Be(6);
    }

    /// <summary>Of a long record the server hashes the beginning and the end, and so must the storage.</summary>
    [TestMethod]
    public void TheMark_TakesLongRecordsByTheirEnds()
    {
        byte[] full = Bytes(new string('a', 1024)), large = Bytes(new string('b', 5000) + new string('c', 60));
        var tail = new JournalTail();
        tail.Add(full);
        tail.Add(large);
        tail.Mark.Should().Be("2:" + Sha([.. full, .. large[..1024], .. large[^64..]]));
    }

    /// <summary>The memory is bounded by number and by size, and always holds the last records without a gap.</summary>
    [TestMethod]
    public void TheMemory_ForgetsTheOldestRecords()
    {
        var tail = new JournalTail(100);
        tail.First.Should().Be(100);
        for (int i = 100; i < 10_600; i++)
            tail.Add(BitConverter.GetBytes(i));
        (tail.First, tail.Next).Should().Be((600, 10_600));
        tail.TryGet(599, out _).Should().BeFalse();
        tail.TryGet(10_600, out _).Should().BeFalse();
        foreach (int number in new[] { 600, 601, 5000, 10_599 })
        {
            tail.TryGet(number, out byte[] record).Should().BeTrue();
            BitConverter.ToInt32(record).Should().Be(number);
        }

        var large = new JournalTail();
        for (int i = 0; i < 20; i++)
            large.Add(new byte[1024 * 1024]);
        (large.First, large.Next).Should().Be((4, 20), "16 MB are kept");
    }

    /// <summary>A record of its own that the server has acknowledged has to come back at its number. When it does not, the storage hears of it, once.</summary>
    [TestMethod]
    public void AnOwnRecordThatDoesNotComeBack_IsALoss()
    {
        var tail = new JournalTail();
        tail.Expect(1, Bytes("mine"));
        tail.Add(Bytes("another's"));
        tail.LastWasExpected.Should().BeFalse();
        tail.Add(Bytes("mine"));
        tail.LastWasExpected.Should().BeTrue();
        tail.TakeLoss().Should().BeFalse();

        tail.Expect(2, Bytes("mine again"));
        tail.Add(Bytes("another's in its place"));
        tail.TakeLoss().Should().BeTrue();
        tail.TakeLoss().Should().BeFalse("it is told once");

        tail.Expect(3, Bytes("never read"));
        tail.TakeLoss().Should().BeTrue("the journal ends before it");

        tail.Expect(3, Bytes("of an operation that has failed"));
        tail.Forget();
        tail.TakeLoss().Should().BeFalse();
    }

    // ------------------------------------------------------------------ what is missing

    private static string Study(string name, int direction = 1, string worker = "w")
        => $"{{\"op_code\": 0, \"worker_id\": \"{worker}\", \"study_name\": \"{name}\", \"directions\": [{direction}]}}";

    private static string Delete(int study) => $"{{\"op_code\": 1, \"worker_id\": \"w\", \"study_id\": {study}}}";

    private static string StudyAttr(int study, string key, int value) => $"{{\"op_code\": 2, \"worker_id\": \"w\", \"study_id\": {study}, \"user_attr\": {{\"{key}\": {value}}}}}";

    private static string Time(int microsecond) => string.Create(CultureInfo.InvariantCulture, $"2026-12-25T10:00:00.{microsecond:D6}+00:00");

    private static string Trial(int study, int start, string worker = "w")
        => $"{{\"op_code\": 4, \"worker_id\": \"{worker}\", \"study_id\": {study}, \"datetime_start\": \"{Time(start)}\"}}";

    private static string Enqueued(int study, int x)
        => $"{{\"op_code\": 4, \"worker_id\": \"w\", \"study_id\": {study}, \"datetime_start\": null, \"state\": 4, \"value\": null, \"values\": null, " +
            $"\"distributions\": {{}}, \"params\": {{}}, \"user_attrs\": {{}}, \"system_attrs\": {{\"fixed_params\": {{\"x\": {x}}}}}, \"intermediate_values\": {{}}}}";

    private static string Param(int trial, string name, int value)
        => $"{{\"op_code\": 5, \"worker_id\": \"w\", \"trial_id\": {trial}, \"param_name\": \"{name}\", \"param_value_internal\": {value}.0, \"distribution\": \"{Float}\"}}";

    private static string Claim(int trial, int start, string worker = "w")
        => $"{{\"op_code\": 6, \"worker_id\": \"{worker}\", \"trial_id\": {trial}, \"state\": 0, \"values\": null, \"datetime_start\": \"{Time(start)}\"}}";

    private static string Finish(int trial, int value, int end)
        => $"{{\"op_code\": 6, \"worker_id\": \"w\", \"trial_id\": {trial}, \"state\": 1, \"values\": [{value}.0], \"datetime_complete\": \"{Time(end)}\"}}";

    private static string Report(int trial, int step, int value)
        => $"{{\"op_code\": 7, \"worker_id\": \"w\", \"trial_id\": {trial}, \"step\": {step}, \"intermediate_value\": {value}.0}}";

    private static string Attr(int trial, string key, int value) => $"{{\"op_code\": 8, \"worker_id\": \"w\", \"trial_id\": {trial}, \"user_attr\": {{\"{key}\": {value}}}}}";

    /// <summary>What a journal with these records gives.</summary>
    private static JournalStorageReplayResult Replay(params string[] records)
    {
        var state = new JournalStorageReplayResult("nobody");
        state.ApplyLogs(records.Select(record => (OrderedDict<string, object?>)PyJsonUtf8.Loads(Bytes(record))!));
        return state;
    }

    /// <summary>
    ///     Writes into a journal what it lacks, in as many rounds as it takes, the way a storage does it: every record goes through its text.
    /// </summary>
    /// <param name="found">The journal as the server has it.</param>
    /// <param name="known">The state that the worker remembers.</param>
    /// <param name="written">The trials that the worker has written to.</param>
    /// <param name="writtenAttrs">The study attributes that it has written.</param>
    /// <returns>Where everything is in the end, and the rounds' amounts.</returns>
    private static (JournalRepair Repair, List<string> Rounds) Complete(
        JournalStorageReplayResult found, JournalStorageReplayResult known, int[]? written = null, params (int, bool, string)[] writtenAttrs)
        => Complete(found, known, Own(written ?? [], writtenAttrs));

    private static JournalOwnWork Own(int[] trials, (int, bool, string)[] attrs, params int[] studies)
    {
        var own = new JournalOwnWork();
        own.Trials.UnionWith(trials);
        own.StudyAttrs.UnionWith(attrs);
        own.Studies.UnionWith(studies);
        return own;
    }

    private static (JournalRepair Repair, List<string> Rounds) Complete(JournalStorageReplayResult found, JournalStorageReplayResult known, JournalOwnWork own)
    {
        var rounds = new List<string>();
        while (true)
        {
            JournalRepair repair = found.CompareWith(known, "repair", own);
            if (repair.Records.Count == 0)
                return (repair, rounds);
            rounds.Add(repair.Missing.ToString());
            rounds.Count.Should().BeLessThan(5, "every round has to bring the two closer");
            found.ApplyLogs(repair.Records.Select(record => (OrderedDict<string, object?>)PyJsonUtf8.Loads(Bytes(PyJson.Dumps(record)))!).ToList());
        }
    }

    private static List<double?> Values(JournalStorageReplayResult state, int study) => state.GetAllTrials(study, null).Select(t => t.Value).ToList();

    /// <summary>A journal that has everything gets nothing. All workers of a fleet make this comparison, so nothing may come twice.</summary>
    [TestMethod]
    public void WhatIsThere_IsNotWrittenAgain()
    {
        string[] journal =
        [
            Study("s"), StudyAttr(0, "a", 1), Trial(0, 1), Param(0, "x", 3), Report(0, 7, 5), Attr(0, "k", 1), Finish(0, 9, 11), Enqueued(0, 4), Enqueued(0, 4),
            Trial(0, 2), Claim(1, 3),
        ];
        var (repair, rounds) = Complete(Replay(journal), Replay(journal), written: [0, 1, 2, 3]);
        rounds.Should().BeEmpty();
        repair.Trials.Should().Equal(0, 1, 2, 3);
        repair.Studies.Should().Equal(new Dictionary<int, int> { [0] = 0 });
        // A journal that is ahead of the worker is no reason to write either.
        Complete(Replay(journal), Replay(journal[..6])).Rounds.Should().BeEmpty();
    }

    /// <summary>
    ///     The places of the first lost trials are taken by new ones. The later ones get their old places back, so that as few ids as possible change,
    ///     and the first ones come behind them.
    /// </summary>
    [TestMethod]
    public void LostTrials_GetTheirPlacesBack_WhereTheyAreFree()
    {
        string[] kept = [Study("s"), Trial(0, 1), Finish(0, 100, 11), Trial(0, 2)];
        JournalStorageReplayResult known = Replay([.. kept, Finish(1, 101, 12), .. Enumerable.Range(2, 4).SelectMany(i => new[] { Trial(0, 1 + i), Finish(i, 100 + i, 11 + i) })]);
        JournalStorageReplayResult found = Replay([.. kept, Trial(0, 50), Finish(2, 200, 60), Trial(0, 51), Finish(3, 201, 61)]);

        var (repair, rounds) = Complete(found, known);

        rounds.Should().Equal("4 trials, 1 single value");
        repair.Trials.Should().Equal(0, 1, 6, 7, 4, 5);
        Values(found, 0).Should().Equal(100, 101, 200, 201, 104, 105, 102, 103);
    }

    /// <summary>Two workers can start a trial in the same microsecond. Their parameters tell the two apart.</summary>
    [TestMethod]
    public void TrialsOfTheSameMicrosecond_AreToldApartByTheirParameters()
    {
        JournalStorageReplayResult known = Replay(Study("s"), Trial(0, 1), Trial(0, 1), Param(0, "x", 3), Param(1, "x", 4), Attr(1, "k", 1));
        JournalStorageReplayResult found = Replay(Study("s"), Trial(0, 9), Trial(0, 1), Param(1, "x", 4), Trial(0, 1), Param(2, "x", 3));
        var (repair, _) = Complete(found, known);
        repair.Trials.Should().Equal(2, 1);
        found.GetTrial(1).UserAttrs.Should().ContainKey("k");
        found.GetTrial(2).UserAttrs.Should().BeEmpty();
    }

    /// <summary>
    ///     Before they have parameters, two trials of the same microsecond are told apart by the workers that run them. Otherwise one worker would go on in
    ///     the other one's trial. A repair writes the records of others, so its records name the worker, for the next repair.
    /// </summary>
    [TestMethod]
    public void TrialsOfTheSameMicrosecond_AreToldApartByTheirWorkers()
    {
        JournalStorageReplayResult known = Replay(Study("s"), Trial(0, 1, "a"), Trial(0, 1, "b"), Param(1, "x", 4), Finish(1, 5, 20));
        JournalStorageReplayResult found = Replay(Study("s"), Trial(0, 1, "b"));

        var (repair, rounds) = Complete(found, known);

        rounds.Should().Equal("1 trial, 2 single values");
        repair.Trials.Should().Equal(1, 0);
        Values(found, 0).Should().Equal(5, null);
        (found.RunnerOf(0), found.RunnerOf(1)).Should().Be(("b", "a"));
        found.FindUntouched(0, found.GetTrial(1).DatetimeStart!.Value, "a").Should().Be(1);
        found.FindUntouched(0, found.GetTrial(1).DatetimeStart!.Value, "b").Should().BeNull("the trial that is there belongs to another worker");

        // A trial that has ended does not turn up in the one that another worker is still running, and the other way round.
        Complete(Replay(Study("s"), Trial(0, 1, "a")), Replay(Study("s"), Trial(0, 1, "b"), Param(0, "x", 4), Finish(0, 5, 20))).Repair.Trials.Should().Equal(1);
        Complete(Replay(Study("s"), Trial(0, 1, "a"), Finish(0, 5, 20)), Replay(Study("s"), Trial(0, 1, "b"))).Repair.Trials.Should().Equal(1);
        // One worker's trials can have the same time where its clock goes in steps.
        Complete(Replay(Study("s"), Trial(0, 1), Param(0, "x", 3), Finish(0, 5, 20)), Replay(Study("s"), Trial(0, 1), Param(0, "x", 4), Finish(0, 6, 21)))
            .Repair.Trials.Should().Equal(1);
    }

    /// <summary>The same for a waiting trial that two workers have claimed at the same moment, one of them in the history that is lost.</summary>
    [TestMethod]
    public void AClaimedTrial_BelongsToTheWorkerThatHasIt()
    {
        string[] waiting = [Study("s"), Enqueued(0, 7)];
        JournalStorageReplayResult known = Replay([.. waiting, Claim(0, 1, "a")]);

        JournalStorageReplayResult claimed = Replay([.. waiting, Claim(0, 1, "b")]);
        Complete(claimed, known).Repair.Trials.Should().Equal(1);
        (claimed.RunnerOf(0), claimed.RunnerOf(1)).Should().Be(("b", "a"));

        JournalStorageReplayResult free = Replay(waiting);
        Complete(free, known).Repair.Trials.Should().Equal(0);
        free.RunnerOf(0).Should().Be("a");
        (free.CanBeRunBy(0, "a"), free.CanBeRunBy(0, "b"), free.CanBeRunBy(0, null)).Should().Be((true, false, true));

        // The snapshot of an older version does not tell who runs a trial. Whoever goes over from another history knows it from there.
        JournalStorageReplayResult restored = Restored(free, old: true);
        restored.RunnerOf(0).Should().BeNull();
        restored.CanBeRunBy(0, "b").Should().BeTrue("nothing speaks against it");
        restored.RememberWorkersOf(known, Complete(restored, known).Repair);
        restored.RunnerOf(0).Should().Be("a");
    }

    /// <summary>A snapshot tells who runs the last thousand trials, because a repair may have to start from it.</summary>
    [TestMethod]
    public void ASnapshot_TellsWhoRunsTheLastTrials()
    {
        JournalStorageReplayResult state = Replay([Study("s"), .. Enumerable.Range(0, 1200).Select(i => i == 1100 ? Enqueued(0, 1) : Trial(0, i, "w" + i % 7))]);
        JournalStorageReplayResult restored = Restored(Restored(state));
        restored.GetAllTrials(0, null).Should().Equal(state.GetAllTrials(0, null));
        Enumerable.Range(0, 1201).Select(restored.RunnerOf).Should().Equal(Enumerable.Range(0, 1201).Select(i => i is < 200 or 1100 or 1200 ? null : "w" + i % 7));

        // So a worker that has lost its trial does not take the one that another worker has started at the same moment for it.
        JournalStorageReplayResult found = Restored(Replay(Study("s"), Trial(0, 1, "b"), Param(0, "x", 3)));
        Complete(found, Replay(Study("s"), Trial(0, 1, "a"))).Repair.Trials.Should().Equal(1);
    }

    /// <summary>
    ///     A running trial gets what it lacks. Where the journal has another value, the worker's own is the newer one for its own trials, and the
    ///     journal's for those of others, whose workers are alive and know better. A finished trial gets nothing.
    /// </summary>
    /// <param name="mine">Whether the worker has written to the trial.</param>
    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void ARunningTrial_GetsWhatItLacks(bool mine)
    {
        string[] kept = [Study("s"), StudyAttr(0, "a", 1), Trial(0, 1), Attr(0, "k", 1), Trial(0, 2), Finish(1, 5, 20)];
        JournalStorageReplayResult known = Replay([.. kept[..5], Param(0, "x", 3), Report(0, 7, 5), Attr(0, "k", 2), Attr(0, "new", 3), StudyAttr(0, "a", 2), Attr(1, "late", 1)]);
        JournalStorageReplayResult found = Replay(kept);

        Complete(found, known, mine ? [0, 1] : [], mine ? [(0, false, "a")] : []);

        FrozenTrial trial = found.GetTrial(0);
        trial.Params["x"].Should().Be(3.0);
        trial.IntermediateValues[7].Should().Be(5);
        Convert.ToInt32(trial.UserAttrs["new"], CultureInfo.InvariantCulture).Should().Be(3);
        Convert.ToInt32(trial.UserAttrs["k"], CultureInfo.InvariantCulture).Should().Be(mine ? 2 : 1);
        Convert.ToInt32(found.GetStudy(0).UserAttrs["a"], CultureInfo.InvariantCulture).Should().Be(mine ? 2 : 1);
        found.GetTrial(1).UserAttrs.Should().BeEmpty("the trial was finished with everything it had");
    }

    /// <summary>
    ///     A storage finds a study of its own that nobody has used, to clear it away when it is back after its deletion was lost. It has to know its own
    ///     again after another worker has put the study back and after a snapshot, and must not find any other.
    /// </summary>
    [TestMethod]
    public void AnUnusedStudy_IsFoundByItsCreator()
    {
        JournalStorageReplayResult state = Replay(
            Study("other"), Study("mine", worker: "a-1"), Study("used", worker: "a-1"), Enqueued(2, 5), Study("theirs", worker: "b-1"), Study("gone", worker: "a-2"), Delete(4));
        foreach (JournalStorageReplayResult known in new[] { state, Restored(state), Restored(Restored(state)) })
        {
            known.FindUnused("mine", "a-").Should().Be(1);
            known.FindUnused("mine", "b-").Should().BeNull("another storage has created it");
            known.FindUnused("used", "a-").Should().BeNull("somebody has enqueued a trial");
            known.FindUnused("gone", "a-").Should().BeNull();
            (known.CanBeCreatedBy(1, "a-1"), known.CanBeCreatedBy(1, "a-2"), known.CanBeCreatedBy(3, "a-1")).Should().Be((true, false, false));

            // Put back by a worker that knows it, into a journal that has lost everything.
            JournalStorageReplayResult found = Replay(Study("since", worker: "a-1"));
            JournalRepair repair = Complete(found, known).Repair;
            found.FindUnused("mine", "a-").Should().Be(repair.StudyNow(1));
            found.FindUnused("theirs", "repair").Should().BeNull("the one who has put it back is not its creator");
        }

        // A state from an older snapshot gets to know it when the storage goes over to it, and an unknown creator is nobody.
        JournalStorageReplayResult old = Replay($"{{\"op_code\": 0, \"worker_id\": \"x\", \"creator\": null, \"study_name\": \"mine\", \"directions\": [1]}}");
        old.FindUnused("mine", "").Should().BeNull();
        old.CanBeCreatedBy(0, "anybody").Should().BeTrue("nothing speaks against it");
        JournalStorageReplayResult knows = Replay(Study("mine", worker: "a-1"));
        old.RememberWorkersOf(knows, Complete(old, knows).Repair);
        old.FindUnused("mine", "a-").Should().Be(0);
    }

    /// <summary>An enqueued trial has no start time. It is recognized by what it was enqueued with, also when it has been taken since.</summary>
    [TestMethod]
    public void EnqueuedTrials_AreRecognizedByTheirAttributes()
    {
        JournalStorageReplayResult known = Replay(Study("s"), Enqueued(0, 1), Enqueued(0, 2), Enqueued(0, 3), Claim(0, 5));
        JournalStorageReplayResult found = Replay(Study("s"), Enqueued(0, 3), Enqueued(0, 1), Claim(1, 9), Param(1, "x", 1));
        var (repair, rounds) = Complete(found, known);
        // The first one was claimed by this worker and, after the loss, by another one. Two workers have it, so it becomes two trials.
        rounds.Should().Equal("2 trials");
        repair.Trials[2].Should().Be(0);
        found.GetAllTrials(0, null).Select(t => (t.State, X: PyJson.Dumps(((OrderedDict<string, object?>)t.SystemAttrs["fixed_params"]!)["x"])))
            .Should().BeEquivalentTo(new[] { (TrialState.Waiting, "3"), (TrialState.Running, "1"), (TrialState.Running, "1"), (TrialState.Waiting, "2") });
    }

    /// <summary>The server has come back empty: the studies are created first and get their trials in a second round, when their ids are known.</summary>
    [TestMethod]
    public void AnEmptyJournal_GetsTheStudiesFirst()
    {
        JournalStorageReplayResult known = Replay(Study("a"), Study("b", 2), Trial(1, 1), Trial(0, 2), Finish(0, 7, 9), StudyAttr(1, "k", 1));
        JournalStorageReplayResult found = Replay(Study("other"), Trial(0, 50));
        var (repair, rounds) = Complete(found, known);
        rounds.Should().Equal("2 studies", "2 trials, 1 single value");
        repair.Studies.Should().Equal(new Dictionary<int, int> { [0] = 1, [1] = 2 });
        repair.Trials.Should().Equal(2, 1);
        found.GetAllStudies().Select(s => (s.StudyName, s.Directions[0])).Should().Equal(
            ("other", StudyDirection.Minimize), ("a", StudyDirection.Minimize), ("b", StudyDirection.Maximize));
        Values(found, 2).Should().Equal(7);
    }

    /// <summary>A study that was deleted after the server came back stays deleted, although this worker still knows it.</summary>
    [TestMethod]
    public void ADeletedStudy_IsNotCreatedAgain()
    {
        string[] kept = [Study("a"), Study("b"), Trial(0, 1), Finish(0, 3, 4)];
        var (repair, rounds) = Complete(Replay([.. kept, Delete(0)]), Replay([.. kept, Trial(1, 2)]));
        rounds.Should().Equal("1 trial");
        repair.Studies.Should().Equal(new Dictionary<int, int> { [1] = 1 });
        // Also when the worker has not read for so long that it remembers the study without its trials, and by another id.
        Complete(Replay([.. kept, Delete(0)]), Replay(kept[..2])).Rounds.Should().BeEmpty();
        Complete(Replay([Study("b"), Study("a"), Trial(1, 1), Delete(1)]), Replay(Study("a"), Study("b"))).Rounds.Should().BeEmpty();
        Complete(Replay(Study("a"), Study("b"), Delete(0)), Replay(Study("a"), Study("b"))).Rounds.Should().BeEmpty("nobody ever used it");
        // It has begun the study anew once, and somebody else has done so again since. A worker that knows as much as the journal does puts its study back.
        string[] again = [Study("a"), Trial(0, 1), Delete(0), Study("a")];
        Complete(Replay([.. again, Delete(1)]), Replay(again)).Rounds.Should().BeEmpty();
        Complete(Replay(again[..3]), Replay(again)).Rounds.Should().Equal("1 study");
        Complete(Replay([Study("b"), Study("a"), Delete(1)]), Replay(Study("a"), Delete(0), Study("a"))).Rounds.Should().Equal("1 study");
        // Whoever has created the study himself knows how it stands, whatever the numbers say.
        Complete(Replay([.. again, Delete(1)]), Replay(again), Own([], [], studies: 1)).Rounds.Should().Equal("1 study");
    }

    /// <summary>
    ///     The news of a deletion comes when the repair has just created the study once more. It is cleared away, but not when somebody has begun to use it,
    ///     and not a study that somebody else has created.
    /// </summary>
    [TestMethod]
    public void AStudyPutBackByMistake_IsClearedAway()
    {
        string[] old = [Study("s"), Trial(0, 1), Finish(0, 3, 4)];
        JournalStorageReplayResult Found(params string[] more) => Replay([.. old, Delete(0), Study("s"), .. more]);
        JournalOwnWork own = Own([], []);
        Complete(Found(), Replay(old), own).Rounds.Should().BeEmpty();
        own.PutBack.Add(1);
        Complete(Found(Trial(1, 9)), Replay(old), own).Rounds.Should().BeEmpty();
        Complete(Found(Delete(1), Study("s")), Replay(old), own).Rounds.Should().BeEmpty("somebody has begun the study anew once more");
        JournalStorageReplayResult found = Found();
        Complete(found, Replay(old), own).Rounds.Should().Equal("the deletion of a study");
        found.GetAllStudies().Should().BeEmpty();
    }

    /// <summary>A record of this worker's that was lost comes back during another operation. It counts, but its refusal is not that operation's failure.</summary>
    [TestMethod]
    public void AnOldRecordOfOnesOwn_RaisesNoError()
    {
        var state = new JournalStorageReplayResult("me-");
        bool expected = true;
        state.IsExpected = () => expected;
        void Apply(params string[] records) => state.ApplyLogs(records.Select(
            record => (OrderedDict<string, object?>)PyJsonUtf8.Loads(Bytes(record.Replace("\"worker_id\": \"w\"", $"\"worker_id\": \"{state.WorkerId}\"")))!));

        Apply(Study("s"), Trial(0, 1), Finish(0, 2, 3));
        state.LastCreatedTrialIdByThisProcess.Should().Be(0);
        expected = false;
        Apply(Finish(0, 2, 3), Param(0, "x", 1), Study("s"), Trial(0, 5));
        state.LastCreatedTrialIdByThisProcess.Should().Be(0);
        state.GetAllTrials(0, null).Should().HaveCount(2);
        expected = true;
        ((Action)(() => Apply(Finish(0, 2, 3)))).Should().Throw<UpdateFinishedTrialError>();
    }

    /// <summary>What a storage has done itself moves along with everything else.</summary>
    [TestMethod]
    public void OwnWork_FollowsARepair()
    {
        JournalOwnWork own = Own([0, 1, 2], [(0, false, "a"), (1, true, "b")], 0, 1);
        own.Follow(Moved(new() { [0] = 3 }, 5, -1, 2));
        own.Trials.Should().BeEquivalentTo([5, 2]);
        own.Studies.Should().Equal(3);
        own.StudyAttrs.Should().Equal((3, false, "a"));
    }

    /// <summary>
    ///     The server has lost a deletion, and what came after it: a new study of the same name. The new trials must not get in among the old ones.
    ///     Other studies that are unknown here, or that only look alike, are left alone.
    /// </summary>
    [TestMethod]
    public void ALostDeletion_IsRepeated()
    {
        string[] kept = [Study("s"), Trial(0, 1), Finish(0, 3, 4), Study("copy"), Trial(1, 1), Finish(1, 3, 4)];
        JournalStorageReplayResult known = Replay([.. kept, Delete(0), Study("s"), Trial(2, 7), Finish(2, 8, 9)]);
        JournalStorageReplayResult found = Replay([.. kept, Study("unknown"), Trial(2, 1), Finish(2, 3, 4)]);

        var (repair, rounds) = Complete(found, known);

        rounds.Should().Equal("the deletion of a study", "1 study", "1 trial");
        found.GetAllStudies().Select(s => s.StudyName).Should().Equal("copy", "unknown", "s");
        repair.Studies.Should().Equal(new Dictionary<int, int> { [1] = 1, [2] = 3 });
        Values(found, 3).Should().Equal(8);
    }

    /// <summary>
    ///     The other way round: this worker does not know yet that its study was deleted and that a new one has the name. Its old trials must not get into
    ///     the new study, wherever that is.
    /// </summary>
    /// <param name="attrs">Whether both studies begin with the same enqueued trial, as scripts do that always try the defaults first.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ANewStudyOfTheSameName_GetsNoOldTrials(bool attrs)
    {
        string[] first = attrs ? [Enqueued(0, 1), Claim(0, 1)] : [Trial(0, 1)];
        string[] second = attrs ? [Enqueued(1, 1)] : [];
        string[] kept = [Study("s"), .. first, Finish(0, 3, 4)];
        JournalStorageReplayResult known = Replay([.. kept, Trial(0, 5)]);
        JournalStorageReplayResult found = Replay([.. kept, Delete(0), Study("s"), .. second]);
        var (repair, rounds) = Complete(found, known);
        rounds.Should().BeEmpty();
        repair.Studies.Should().BeEmpty();
        found.GetAllTrials(1, null).Should().HaveCount(second.Length);

        // The worker that has begun anew finds the old study again, put back under another id by one that did not know.
        JournalStorageReplayResult back = Replay([Study("other"), Study("s"), .. first.Select(r => r.Replace("\"study_id\": 0", "\"study_id\": 1")), Finish(0, 3, 4)]);
        Complete(back, Replay([.. kept, Delete(0), Study("s"), .. second])).Rounds.Should().Equal(["the deletion of a study", "1 study", .. attrs ? ["1 trial"] : Array.Empty<string>()]);
        back.GetAllStudies().Select(s => (s.StudyName, s.StudyId)).Should().Equal(("other", 0), ("s", 2));
        back.GetAllTrials(2, null).Should().HaveCount(second.Length);
    }

    /// <summary>A study renamed by copying it and deleting the original: the copy's trials have the original's times, and it must survive.</summary>
    [TestMethod]
    public void ARenamedStudy_IsNotTakenForTheDeletedOne()
    {
        string[] journal = [Study("old"), Trial(0, 1), Finish(0, 3, 4), Study("new"), Trial(1, 1), Finish(1, 3, 4), Delete(0)];
        Complete(Replay(journal), Replay(journal)).Rounds.Should().BeEmpty();
        JournalStorageReplayResult found = Replay(journal[..6]);
        Complete(found, Replay(journal)).Rounds.Should().Equal("the deletion of a study");
        found.GetAllStudies().Select(s => s.StudyName).Should().Equal("new");
        // Into an empty journal comes the new one, with the news that the old one is gone. A worker that still has both keeps to that.
        JournalStorageReplayResult empty = Replay();
        Complete(empty, Replay(journal)).Rounds.Should().Equal("the deletion of a study, 1 study", "1 trial");
        Complete(empty, Replay(journal[..6])).Rounds.Should().BeEmpty();
        empty.GetAllStudies().Select(s => s.StudyName).Should().Equal("new");
        // The other way round the old one is there for a while.
        empty = Replay();
        Complete(empty, Replay(journal[..6])).Rounds.Should().Equal("2 studies", "2 trials");
        Complete(empty, Replay(journal)).Rounds.Should().Equal("the deletion of a study");
        empty.GetAllStudies().Select(s => s.StudyName).Should().Equal("new");
        empty.GetAllTrials(1, null).Should().HaveCount(1);
    }

    /// <summary>
    ///     The server has come back empty. One worker knows that the study was deleted and begun anew; another one has been busy since before that. The
    ///     new study gets none of the old trials, whoever comes first, and a third worker that reads the journal from a snapshot is not misled.
    /// </summary>
    /// <param name="oldFirst">Whether the worker that knows nothing of the deletion comes first.</param>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void AfterATotalLoss_OldTrialsStayOutOfTheNewStudy(bool oldFirst)
    {
        string[] old = [Study("s"), Trial(0, 1), Finish(0, 3, 4), Trial(0, 5)];
        JournalStorageReplayResult knows = Replay([.. old, Delete(0), Study("s"), Trial(1, 7), Finish(2, 8, 9)]);
        JournalStorageReplayResult busy = Replay(old);
        JournalStorageReplayResult found = Replay();
        Complete(found, oldFirst ? busy : knows);
        Complete(found, oldFirst ? knows : busy);
        Complete(found, busy).Rounds.Should().BeEmpty();
        Complete(found, knows).Rounds.Should().BeEmpty();
        FrozenStudy study = found.GetAllStudies().Should().ContainSingle().Subject;
        Values(found, study.StudyId).Should().Equal(8);

        // A snapshot knows it as well, whether the study was deleted in this journal or only told of.
        JournalStorageReplayResult restored = Restored(found);
        Complete(restored, busy).Rounds.Should().BeEmpty();
        Complete(restored, knows).Rounds.Should().BeEmpty();
        Complete(restored, Restored(knows)).Rounds.Should().BeEmpty();
    }

    /// <summary>What a worker gets from a journal's snapshot.</summary>
    /// <param name="state">The journal's state.</param>
    /// <param name="old">Whether the snapshot is one of an older version, without the names of deleted studies.</param>
    private static JournalStorageReplayResult Restored(JournalStorageReplayResult state, bool old = false)
        => JournalStorageReplayResult.TryDeserialize(old ? state.SerializeV1() : state.Serialize())!;

    /// <summary>Deleted studies travel in a snapshot in a place where older versions do not look: an entry of the table that no trial refers to.</summary>
    [TestMethod]
    public void ASnapshot_TellsOfDeletedStudies()
    {
        string[] journal = [Study("s"), Trial(0, 1), Param(0, "x", 3), Study("t"), Trial(1, 2), Delete(0), Study("s"), Trial(2, 5), Param(2, "x", 4)];
        JournalStorageReplayResult state = Replay(journal), restored = Restored(state);
        restored.GetAllTrials(2, null).Should().Equal(state.GetAllTrials(2, null));
        restored.GetAllStudies().Select(s => s.StudyName).Should().Equal("t", "s");
        // A worker that knows the first study of the name is told by the snapshot that it is gone.
        Complete(restored, Replay([.. journal[..3], Trial(0, 9)])).Rounds.Should().BeEmpty();
        // A snapshot that has nothing to tell is what it always was.
        Encoding.Latin1.GetString(Replay(Study("s"), Enqueued(0, 1)).Serialize()).Should().NotContain("deleted_study");
        Encoding.Latin1.GetString(state.Serialize()).Should().Contain("deleted_study");
    }

    /// <summary>
    ///     A snapshot of an older version has the trials of a deleted study, but not its name. Where the name matters nothing is written on a guess; the
    ///     storage reads the whole journal then.
    /// </summary>
    [TestMethod]
    public void WhereANameIsMissing_NothingIsGuessed()
    {
        bool IsUnsure(JournalStorageReplayResult found, JournalStorageReplayResult known)
        {
            JournalRepair repair = Restored(found, old: true).CompareWith(known, "repair", new JournalOwnWork());
            if (repair.Unsure)
                repair.Records.Should().BeEmpty();
            return repair.Unsure;
        }

        // The study with these trials was deleted: the worker's own, or the original of its copy?
        JournalStorageReplayResult busy = Replay(Study("s"), Trial(0, 1), Finish(0, 3, 4), Trial(0, 5));
        IsUnsure(Replay(Study("s"), Trial(0, 1), Finish(0, 3, 4), Delete(0), Study("s")), busy).Should().BeTrue();
        IsUnsure(Replay(Study("s"), Trial(0, 1), Finish(0, 3, 4), Study("other"), Delete(1)), busy).Should().BeFalse("the deleted one was another study");

        // A new study that is still empty has the id that a deleted one of another name had.
        JournalStorageReplayResult known = Replay(Study("a"), Study("b"));
        JournalStorageReplayResult found = Replay(Study("a"), Study("other"), Delete(1));
        IsUnsure(found, known).Should().BeTrue();
        Complete(found, known).Rounds.Should().Equal("1 study");
        found.GetAllStudies().Select(s => s.StudyName).Should().Equal("a", "b");
    }

    /// <summary>Another worker has created a study of the same name with other directions. The lost trials do not fit into it, and nothing is guessed.</summary>
    [TestMethod]
    public void AStudyWithOtherDirections_IsAnError()
    {
        Action compare = () => Complete(Replay(Study("s", 2)), Replay(Study("s"), Trial(0, 1)));
        compare.Should().Throw<StorageInternalError>().WithMessage("*other directions*");
    }

    // ------------------------------------------------------------------ where everything is afterwards

    private static JournalRepair Moved(Dictionary<int, int> studies, params int[] trials)
    {
        var repair = new JournalRepair { Trials = trials };
        foreach (var (id, place) in studies)
            repair.Studies[id] = place;
        return repair;
    }

    /// <summary>
    ///     An objective keeps the id it was given, however often its trial moves. A new trial that gets a number which somebody still holds for a moved
    ///     one is handed out under another id.
    /// </summary>
    [TestMethod]
    public void AnId_FollowsItsTrial()
    {
        var places = new JournalPlaces();
        places.Follow(Replay(Study("s"), Trial(0, 1), Trial(0, 2), Trial(0, 3)), Moved(new() { [0] = 0 }, 0, 4, -1));
        (places.Trial(0), places.Trial(1), places.Trial(2), places.Trial(77)).Should().Be((0, 4, -1, 77));
        (places.HasMoved(0), places.HasMoved(1), places.HasMoved(2)).Should().Be((false, true, true));
        places.TryGetByNumber(0, 1, out int id).Should().BeTrue();
        id.Should().Be(1);
        places.TryGetByNumber(0, 0, out _).Should().BeFalse();

        places.TrialId(3).Should().Be(3, "nobody holds that number");
        int substitute = places.TrialId(1);
        substitute.Should().BeGreaterThan(1_000_000_000, "no journal gives out such ids");
        places.TrialId(1).Should().Be(substitute);
        places.Trial(substitute).Should().Be(1);

        // The second loss: the trials in the places 1 and 4 change places.
        places.Follow(Replay(Study("s"), Trial(0, 1), Trial(0, 5), Trial(0, 6), Trial(0, 7), Trial(0, 2)), Moved(new() { [0] = 0 }, 0, 4, 2, 3, 1));
        places.Trial(1).Should().Be(1, "the trial that was first in place 1 is there again");
        places.Trial(substitute).Should().Be(4);
        places.TrialId(4).Should().Be(substitute, "who asks for it once more gets the id he has");

        places.Release(2);
        places.TrialId(2).Should().Be(2, "nobody holds the number any more");
    }

    /// <summary>The same for studies, whose ids an application may hold for as long as it runs.</summary>
    [TestMethod]
    public void AStudysId_StaysAsLongAsTheStudyLives()
    {
        var places = new JournalPlaces();
        places.Follow(Replay(Study("a"), Study("b")), Moved(new() { [0] = 1, [1] = 2 }));
        (places.Study(0), places.Study(1)).Should().Be((1, 2));
        (places.StudyId(1), places.StudyId(2)).Should().Be((0, 1));
        int foreign = places.StudyId(0);
        foreign.Should().BeGreaterThan(1_000_000_000, "the journal's study 0 is another one, and the number belongs to study a here");
        places.Study(foreign).Should().Be(0);

        places.Follow(Replay(Study("other"), Study("a"), Study("b")), Moved(new() { [0] = 2, [1] = 0 }));
        (places.Study(0), places.Study(foreign), places.Study(1)).Should().Be((0, 2, -1), "b is gone");
        places.StudyId(0).Should().Be(0);
        places.StudyId(2).Should().Be(foreign);
    }
}
