using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using AwesomeAssertions;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     Journal-specific behavior beyond the conformance suite: the on-disk JSON-lines format,
///     replay-from-scratch equivalence, multi-instance synchronization through the shared file,
///     partial-line tolerance, and the file locks.
/// </summary>
[TestClass]
public class JournalStorageTests
{
    private string _path = null!;

    [TestInitialize]
    public void SetUp()
        => _path = Path.Combine(Path.GetTempPath(), $"optunasharp-journal-{Guid.NewGuid():N}.log");

    [TestCleanup]
    public void TearDown()
    {
        foreach (var f in Directory.GetFiles(Path.GetTempPath(), Path.GetFileName(_path) + "*"))
        {
            try
            {
                File.Delete(f);
            }
            catch (IOException)
            {
            }
        }
    }

    private JournalStorage NewStorage()
        => new(new JournalFileBackend(_path, lockObj: new JournalFileOpenLock(_path)));

    private sealed class DerivedOpenLock(string path) : JournalFileOpenLock(path) { }

    [TestMethod]
    [DoNotParallelize]
    public void RelativeJournal_RebindsAtAppendAndEnumerationAfterChangingDirectory()
    {
        string original = Environment.CurrentDirectory;
        var first = Directory.CreateTempSubdirectory();
        var second = Directory.CreateTempSubdirectory();
        const string file = "journal-λ.log";
        try
        {
            Environment.CurrentDirectory = first.FullName;
            var backend = new JournalFileBackend(file, new JournalFileOpenLock(file));
            backend.AppendLogs(new[] { new OrderedDict<string, object?> { ["value"] = "first" } });
            var records = backend.ReadLogs(0);
            Assert.AreEqual("first", records.Single()["value"]);

            Environment.CurrentDirectory = second.FullName;
            backend.AppendLogs(new[] { new OrderedDict<string, object?> { ["value"] = "second" } });
            Assert.AreEqual("second", records.Single()["value"]);
            Environment.CurrentDirectory = first.FullName;
            Assert.AreEqual("first", records.Single()["value"]);
        }
        finally
        {
            Environment.CurrentDirectory = original;
            foreach (var directory in new[] { first, second })
            {
                File.Delete(Path.Combine(directory.FullName, file));
                directory.Delete();
            }
        }
    }

    [TestMethod]
    public void ParameterLine_PreservesEscapesAndSignedZeroAcrossBufferBoundaries()
    {
        var backend = new JournalFileBackend(_path);
        static OrderedDict<string, object?> Parameter(string name) => new()
        {
            ["param_name"] = name,
            ["param_value_internal"] = -0.0
        };
        const string suffix = "\0\n\"\\\u007fπ\uD800x\uDC00🚀";
        int overhead = PyJson.DumpsCompact(Parameter(suffix)).Length + 1;
        using var expected = new MemoryStream();
        int cursor = 0;
        foreach (int length in new[] { 1023, 1024, 1025, 8192, 65535, 65536, 65537 })
        {
            var log = Parameter(new string('x', length - overhead) + suffix);
            byte[] line = Encoding.UTF8.GetBytes(PyJson.DumpsCompact(log) + "\n");
            Assert.AreEqual(length, line.Length);
            expected.Write(line);
            var replay = backend.AppendAndVerifyRecord(log, cursor++);
            Assert.AreSame(log, replay.Single());
            Assert.AreSame(log, replay.Single());
        }
        CollectionAssert.AreEqual(expected.ToArray(), File.ReadAllBytes(_path));
        var cold = new JournalFileBackend(_path).ReadLogs(0).ToArray();
        Assert.AreEqual(cursor, cold.Length);
        foreach (var log in cold)
            Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits((double)log["param_value_internal"]!));
    }

    [TestMethod]
    public void ParameterLine_ReplayRequiresTheExactTerminator()
    {
        var backend = new JournalFileBackend(_path);
        var record = new OrderedDict<string, object?> { ["param_name"] = "x" };
        var pending = backend.AppendAndVerifyRecord(record, 0);
        string payload = PyJson.DumpsCompact(record);
        File.WriteAllText(_path, payload);
        Assert.AreEqual(0, pending.Count());
        File.WriteAllText(_path, payload + "\r\n");
        Assert.AreNotSame(record, pending.Single());
        File.WriteAllText(_path, payload + "\n");
        Assert.AreSame(record, pending.Single());
    }

    [TestMethod]
    public void ParameterReplay_ReopensThePathAndChecksTheEntireLine()
    {
        var backend = new JournalFileBackend(_path);
        Assert.AreEqual(!OperatingSystem.IsWindows(), backend.CanVerifyRecord);
        Assert.IsFalse(new JournalFileBackend(_path, new JournalFileOpenLock(_path)).CanVerifyRecord);
        var local = new OrderedDict<string, object?> { ["param_name"] = "a", ["param_value_internal"] = 1.5 };
        var pending = backend.AppendAndVerifyRecord(local, 0);

        // Replace the file after closing the writer but before taking the read
        // snapshot. The new record has the same length and a different value.
        File.Move(_path, _path + ".old");
        File.WriteAllText(_path, File.ReadAllText(_path + ".old").Replace("1.5", "2.5"));
        Assert.AreEqual(2.5, pending.Single()["param_value_internal"]);

        var next = backend.AppendAndVerifyRecord(local, 1);
        backend.AppendLogs(new[] { new OrderedDict<string, object?> { ["param_name"] = "b" } });
        var names = next.Select(entry => (string)entry["param_name"]!).ToArray();
        CollectionAssert.AreEqual(new[] { "a", "b" }, names);
    }

    [TestMethod]
    public void LocallyWrittenParameters_MatchFreshFileReplayBitForBit()
    {
        var storage = new JournalStorage(new JournalFileBackend(_path));
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "replay");
        int trial = storage.CreateNewTrial(study);
        var dist = new FloatDistribution(-double.MaxValue, double.MaxValue);
        double[] values =
        {
            0.0, -0.0, double.Epsilon, -double.Epsilon, Math.BitDecrement(1.0),
            Math.BitIncrement(1.0), double.MaxValue, double.MinValue,
            double.PositiveInfinity, double.NegativeInfinity, BitConverter.Int64BitsToDouble(0x7ff8000000000001)
        };
        for (int i = 0; i < values.Length; i++)
            storage.SetTrialParam(trial, $"x\né\\{i}", values[i], dist);
        storage.SetTrialParam(trial, "count", 17, new IntDistribution(0, 20));
        storage.SetTrialParam(trial, "label", 1, new CategoricalDistribution("a", "b"));

        var local = storage.GetTrial(trial);
        var replay = NewStorage().GetTrial(trial);
        local.Params.Keys.Should().Equal(replay.Params.Keys);
        foreach (var (key, value) in replay.Params)
        {
            if (value is double number)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(number),
                    BitConverter.DoubleToInt64Bits((double)local.Params[key]!), key);
            else
                Assert.AreEqual(value, local.Params[key], key);
        }
        local.Distributions.Should().BeEquivalentTo(replay.Distributions);
    }

    [TestMethod]
    public void ExplicitOpenLock_OnlyReusesTheHandleForTheSamePathAndExactType()
    {
        var backend = new JournalFileBackend(_path, new JournalFileOpenLock(_path));
        Assert.AreEqual(OperatingSystem.IsWindows(), backend.CanReuseHandle);
        Assert.IsFalse(new JournalFileBackend(_path, new DerivedOpenLock(_path)).CanReuseHandle);
        Assert.IsFalse(new JournalFileBackend(_path, new JournalFileOpenLock(_path + ".other")).CanReuseHandle);

        // A second writer can advance the journal between two local appends.
        // The first storage must replay both records in order even on the fast path.
        var first = new JournalStorage(backend);
        int study = first.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        var second = NewStorage();
        second.SetStudyUserAttr(study, "remote", 17);
        first.SetStudyUserAttr(study, "local", 23);
        var attrs = first.GetStudyUserAttrs(study);
        attrs.Keys.Should().Equal("remote", "local");
        Assert.AreEqual(17L, attrs["remote"]);
        Assert.AreEqual(23L, attrs["local"]);
        NewStorage().GetStudyUserAttrs(study).Should().BeEquivalentTo(attrs);
    }

    [TestMethod]
    public void AppendLogs_EscapesUnicodeAndTerminatesEachBatchWithOneLf()
    {
        var backend = new JournalFileBackend(_path);
        var record = new OrderedDict<string, object?> { ["é"] = "🚀\n" };
        const string line = "{\"\\u00e9\":\"\\ud83d\\ude80\\n\"}\n";
        backend.AppendLogs(new[] { record });
        backend.AppendLogs(new[] { record, record });
        Assert.AreEqual(3, backend.ReadLogs(0).Count());
        string expected = line + line + line;
        if (backend.CanReuseHandle)
        {
            Assert.AreEqual("🚀\n", backend.AppendAndRead(record, 3).Single()["é"]);
            expected += line;
        }
        backend.AppendLogs(Array.Empty<OrderedDict<string, object?>>());
        File.ReadAllBytes(_path).Should().Equal(System.Text.Encoding.UTF8.GetBytes(expected + "\n"));
    }

    [TestMethod]
    public void WaitingFilter_SeesEarlierRequeuedTrialsAndNewTrialsFromAnotherWorker()
    {
        var writer = NewStorage();
        int study = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "queue");
        int other = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "other");
        int first = writer.CreateNewTrial(study);
        int second = writer.CreateNewTrial(other);
        int third = writer.CreateNewTrial(study);
        var reader = NewStorage();
        var filter = new[] { TrialState.Waiting };
        reader.GetAllTrials(study, false, filter).Should().BeEmpty();
        reader.GetAllTrials(other, false, filter).Should().BeEmpty();

        writer.SetTrialStateValues(third, TrialState.Waiting);
        writer.SetTrialStateValues(second, TrialState.Waiting);
        reader.GetAllTrials(study, false, filter).Select(t => t.TrialId).Should().Equal(third);
        writer.SetTrialStateValues(first, TrialState.Waiting);
        int fourth = writer.CreateNewTrial(study, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        reader.GetAllTrials(study, true, filter).Select(t => t.TrialId).Should().Equal(first, third, fourth);
        reader.SetTrialStateValues(first, TrialState.Running).Should().BeTrue();
        reader.GetAllTrials(study, false, filter).Select(t => t.TrialId).Should().Equal(third, fourth);
        reader.GetAllTrials(other, false, filter).Select(t => t.TrialId).Should().Equal(second);
    }

    [TestMethod]
    public void ImmediateReplay_DecodesNumbersAndDetachesNestedValues()
    {
        var storage = new JournalStorage(new JournalFileBackend(_path));
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "local");
        var value = new OrderedDict<string, object?> { ["n"] = 3, ["text"] = "x\ny" };
        storage.SetStudyUserAttr(id, "attr", value);
        value["n"] = 4;
        var replayed = (OrderedDict<string, object?>)storage.GetStudyUserAttrs(id)["attr"]!;
        Assert.AreEqual(3L, replayed["n"]);
        Assert.AreEqual("x\ny", replayed["text"]);
        Assert.AreEqual(2, File.ReadAllLines(_path).Length);
    }

    [TestMethod]
    public void ImmediateReplay_PartialTailCannotBecomeAnAcknowledgedRecord()
    {
        var storage = new JournalStorage(new JournalFileBackend(_path));
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "partial");
        File.AppendAllText(_path, "{\"partial\":");
        var original = File.ReadAllBytes(_path);
        Assert.ThrowsExactly<IOException>(() => storage.SetStudyUserAttr(id, "ignored", 1));
        Assert.IsFalse(storage.GetStudyUserAttrs(id).ContainsKey("ignored"));
        Assert.ThrowsExactly<IOException>(() => storage.SetStudyUserAttr(id, "next", 2));
        CollectionAssert.AreEqual(original, File.ReadAllBytes(_path));
    }

    [TestMethod]
    public void DefaultFileBackend_AppendReplaysOtherWritersAndKeepsExactNumericalEncoding()
    {
        var first = new JournalStorage(new JournalFileBackend(_path));
        int id = first.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        var lagging = new JournalStorage(new JournalFileBackend(_path));
        int a = first.CreateNewTrial(id);
        int b = lagging.CreateNewTrial(id);
        Assert.AreNotEqual(a, b);
        var dist = new FloatDistribution(-1, 1);
        first.SetTrialParam(a, "x", -0.0, dist);
        first.SetTrialParam(a, "y", 0.125, dist);
        lagging.SetTrialParam(b, "x", 0.75, dist);
        lagging.SetTrialUserAttr(b, "long", new string('q', 4096));
        Assert.AreEqual(long.MinValue, BitConverter.DoubleToInt64Bits((double)lagging.GetTrial(a).Params["x"]!));
        Assert.AreEqual(0.125, first.GetTrial(a).Params["y"]);
        Assert.AreEqual(0.75, first.GetTrial(b).Params["x"]);
        Assert.AreEqual(new string('q', 4096), NewStorage().GetTrial(b).UserAttrs["long"]);
        Assert.AreEqual(7, File.ReadAllLines(_path).Length);
    }

    [TestMethod]
    public void File_Format_Is_Compact_JsonLines_With_OpCode_And_WorkerId()
    {
        var storage = NewStorage();
        storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "fmt");

        var lines = File.ReadAllLines(_path);
        lines.Should().HaveCount(1);
        lines[0].Should().StartWith("{\"op_code\":0,\"worker_id\":\"");
        lines[0].Should().EndWith("\"study_name\":\"fmt\",\"directions\":[1]}");
        lines[0].Should().NotContain(": ", "the journal uses compact separators like Python's (',', ':')");
    }

    [TestMethod]
    public void Fresh_Instance_Replays_To_Identical_State()
    {
        var writer = NewStorage();
        int studyId = writer.CreateNewStudy(new[] { StudyDirection.Maximize }, "replay");
        int trialId = writer.CreateNewTrial(studyId);
        writer.SetTrialParam(trialId, "x", 1.25, new FloatDistribution(0, 10));
        writer.SetTrialParam(trialId, "c", 2.0,
            new CategoricalDistribution(new CategoricalChoice[] { "a", "b", "c" }));
        writer.SetTrialIntermediateValue(trialId, 3, double.NaN);
        writer.SetTrialUserAttr(trialId, "note", "héllo");
        writer.SetTrialStateValues(trialId, TrialState.Complete, new[] { 0.5 });
        writer.SetStudyUserAttr(studyId, "tag", 7L);

        var reader = NewStorage();
        int readStudyId = reader.GetStudyIdFromName("replay");
        readStudyId.Should().Be(studyId);
        reader.GetStudyDirections(readStudyId).Should().Equal(StudyDirection.Maximize);
        reader.GetStudyUserAttrs(readStudyId)["tag"].Should().Be(7L);

        var trial = reader.GetAllTrials(readStudyId).Single();
        trial.Params["x"].Should().Be(1.25);
        trial.Params["c"].Should().Be("c");
        double.IsNaN(trial.IntermediateValues[3]).Should().BeTrue("NaN survives the journal via Python's NaN literal");
        trial.UserAttrs["note"].Should().Be("héllo");
        trial.State.Should().Be(TrialState.Complete);
        trial.Value.Should().Be(0.5);
        trial.DatetimeStart.Should().NotBeNull();
        trial.DatetimeComplete.Should().NotBeNull();
    }

    [TestMethod]
    public void Two_Instances_Sync_Through_The_Shared_File()
    {
        var a = NewStorage();
        var b = NewStorage();

        int studyId = a.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        // b sees the study a created.
        b.GetStudyIdFromName("shared").Should().Be(studyId);

        int trialFromB = b.CreateNewTrial(studyId);
        // a sees b's trial on its next read.
        a.GetAllTrials(studyId).Should().ContainSingle(t => t.TrialId == trialFromB);

        // Duplicate study name from the other instance raises for its own worker.
        var act = () => b.CreateNewStudy(new[] { StudyDirection.Minimize }, "shared");
        act.Should().Throw<DuplicatedStudyError>();
    }

    [TestMethod]
    public void Trailing_Partial_Line_Is_Tolerated_Until_Completed()
    {
        var storage = NewStorage();
        int studyId = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "partial");

        // Simulate a concurrent writer that has flushed only half a line (no trailing \n).
        File.AppendAllText(_path, "{\"op_code\":4,\"worker_id\":\"other\",\"study_id\":0,\"datetime_start\":\"2026-01-01T0");

        // Reads still work; the partial line is simply not visible yet.
        storage.GetAllTrials(studyId).Should().BeEmpty();

        // Complete the line: the trial appears.
        File.AppendAllText(_path, "0:00:00.000000+00:00\"}\n");
        storage.GetAllTrials(studyId).Should().HaveCount(1);
    }

    [TestMethod]
    public void Naive_Datetimes_From_Older_Writers_Are_Accepted()
    {
        // Optuna 4.x wrote naive local datetimes (no offset); the replay treats them as local.
        File.WriteAllText(
            _path,
            "{\"op_code\":0,\"worker_id\":\"w\",\"study_name\":\"legacy\",\"directions\":[1]}\n" +
            "{\"op_code\":4,\"worker_id\":\"w\",\"study_id\":0,\"datetime_start\":\"2026-08-30T08:29:50.875841\"}\n");

        var storage = NewStorage();
        var trial = storage.GetAllTrials(storage.GetStudyIdFromName("legacy")).Single();
        trial.DatetimeStart.Should().Be(new DateTime(2026, 8, 30, 8, 29, 50, 875, 841));
    }

    /// <summary>
    ///     Review item P2-2 (confirmed end to end in pass 2B): a journal record nested 5,000 levels deep (an 11 KB
    ///     line) used to overflow the stack of every C# process that loaded the study, which .NET cannot catch. Now
    ///     the load fails with a catchable error carrying CPython's <c>RecursionError</c> message, which is also what
    ///     Python's journal replay raises on this file (its <c>json.loads</c> stops at 2,998 levels).
    /// </summary>
    [TestMethod]
    public void HostilelyNestedRecord_FailsTheLoadCatchably()
    {
        File.WriteAllText(
            _path,
            "{\"op_code\":0,\"worker_id\":\"w\",\"study_name\":\"deep\",\"directions\":[1]}\n" +
            "{\"op_code\":2,\"worker_id\":\"w\",\"study_id\":0,\"user_attr\":{\"k\":" +
            new string('[', 5_000) + new string(']', 5_000) + "}}\n");

        var load = () => NewStorage().GetAllStudies();

        load.Should().Throw<RuntimeError>()
            .WithMessage("maximum recursion depth exceeded while decoding a JSON array from a unicode string");
    }

    [TestMethod]
    public void Rustuna_DiscardTrials_Op_Is_Skipped()
    {
        File.WriteAllText(
            _path,
            "{\"op_code\":0,\"worker_id\":\"w\",\"study_name\":\"r\",\"directions\":[1]}\n" +
            "{\"op_code\":10,\"worker_id\":\"w\",\"study_id\":0}\n");
        var storage = NewStorage();
        storage.GetStudyIdFromName("r").Should().Be(0);
    }

    [TestMethod]
    public void Optimize_Over_Journal_Works_EndToEnd()
    {
        var storage = NewStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(seed: 11), studyName: "e2e");
        study.Optimize(t => Math.Pow(t.SuggestFloat("x", -5, 5), 2), nTrials: 6);

        var reloaded = Optuna.LoadStudy("e2e", NewStorage(), sampler: new RandomSampler(seed: 12));
        reloaded.Trials.Should().HaveCount(6);
        reloaded.BestValue.Should().Be(study.BestValue);
    }

    [TestMethod]
    public void OpenLock_Is_Exclusive_And_Releases()
    {
        var lockA = new JournalFileOpenLock(_path);
        var lockB = new JournalFileOpenLock(_path, gracePeriod: null);

        lockA.Acquire().Should().BeTrue();
        File.Exists(_path + ".lock").Should().BeTrue();

        // A second acquire would block; release then acquire from B.
        lockA.Release();
        lockB.Acquire().Should().BeTrue();
        lockB.Release();
        File.Exists(_path + ".lock").Should().BeFalse();

        var doubleRelease = () => lockB.Release();
        doubleRelease.Should().Throw<RuntimeError>().WithMessage("Error: did not possess lock");
    }

    [TestMethod]
    public void OpenLock_GracePeriod_Validation()
    {
        var act = () => new JournalFileOpenLock(_path, gracePeriod: 0);
        act.Should().Throw<ValueError>()
            .WithMessage("The value of `grace_period` should be a positive integer.");
    }

    // ------------------------------------------------------------------ snapshots

    /// <summary>
    ///     A journal backend in memory that also keeps snapshots, as the Redis backends do, and records where each read
    ///     started. Records cross it as JSON text, so the storage never shares a dictionary with its own replay.
    /// </summary>
    private class MemorySnapshotJournal : BaseJournalBackend, IBaseJournalSnapshot
    {
        private readonly List<string> _records = new();
        private byte[]? _snapshot;

        /// <summary>How many snapshots the storages saved.</summary>
        internal int Saves { get; private set; }

        /// <summary>The first log number of every read, in order.</summary>
        internal List<int> ReadsFrom { get; } = new();

        /// <summary>Returns the records from <paramref name="logNumberFrom" /> on, and remembers where the read began.</summary>
        /// <param name="logNumberFrom">The first log number to return.</param>
        /// <returns>The decoded records after it.</returns>
        public override IEnumerable<OrderedDict<string, object?>> ReadLogs(int logNumberFrom)
        {
            lock (_records)
            {
                ReadsFrom.Add(logNumberFrom);
                return _records.Skip(logNumberFrom).Select(r => (OrderedDict<string, object?>)global::OptunaSharp.Internal.PyJson.Loads(r)!).ToList();
            }
        }

        /// <summary>Appends the records as JSON text.</summary>
        /// <param name="logs">The records to append.</param>
        public override void AppendLogs(IReadOnlyList<OrderedDict<string, object?>> logs)
        {
            lock (_records)
                _records.AddRange(logs.Select(l => global::OptunaSharp.Internal.PyJson.Dumps(l)));
        }

        /// <summary>Keeps the latest snapshot and counts it.</summary>
        /// <param name="snapshot">The serialized replay state.</param>
        public void SaveSnapshot(byte[] snapshot)
        {
            _snapshot = snapshot;
            Saves++;
        }

        /// <summary>Returns the latest snapshot, or <c>null</c> before the first.</summary>
        /// <returns>The snapshot bytes.</returns>
        public byte[]? LoadSnapshot() => _snapshot;
    }

    /// <summary>
    ///     A <see cref="MemorySnapshotJournal" /> that also states its own snapshot interval, as the Redis backends do, and
    ///     counts how often a storage asks for it.
    /// </summary>
    /// <param name="interval">The interval to answer, valid or not.</param>
    private sealed class IntervalMemorySnapshotJournal(int interval) : MemorySnapshotJournal, IJournalSnapshotInterval
    {
        /// <summary>How many times a storage read <see cref="DefaultSnapshotInterval" />.</summary>
        internal int Asked { get; private set; }

        /// <summary>The interval given at construction; every read is counted.</summary>
        public int DefaultSnapshotInterval
        {
            get
            {
                Asked++;
                return interval;
            }
        }
    }

    /// <summary>
    ///     The snapshot interval is a constructor argument (plan 10, item 2.2): with an interval of 3, creating trials
    ///     3 and 6 saves a snapshot each, where the default (Optuna's 100) saves none for the same 8 trials. A new storage
    ///     over the journal restores the latest snapshot and reads only the records written after it, and still sees
    ///     every trial.
    /// </summary>
    [TestMethod]
    public void SnapshotInterval_DecidesWhenSnapshotsAreSaved_AndAColdStartReadsOnlyWhatFollows()
    {
        var journal = new MemorySnapshotJournal();
        var study = Optuna.CreateStudy(storage: new JournalStorage(journal, snapshotInterval: 3), sampler: new RandomSampler(2));
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 8);
        journal.Saves.Should().Be(2, "trials 3 and 6 are the multiples of 3 above 0");

        journal.ReadsFrom.Clear();
        var reopened = Optuna.LoadStudy(study.StudyName, new JournalStorage(journal, snapshotInterval: 3));

        journal.ReadsFrom[0].Should().BeGreaterThan(0, "the restored snapshot already holds the records before it");
        reopened.Trials.Select(t => (t.Number, t.State, t.Value)).Should().Equal(study.Trials.Select(t => (t.Number, t.State, t.Value)));

        var defaultJournal = new MemorySnapshotJournal();
        Optuna.CreateStudy(storage: new JournalStorage(defaultJournal), sampler: new RandomSampler(2))
            .Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 8);
        defaultJournal.Saves.Should().Be(0);
    }

    /// <summary>
    ///     Without an argument, a storage takes its backend's interval (<see cref="IJournalSnapshotInterval" />), read
    ///     once, and a snapshot backend that states none gets Optuna's 100. An argument wins without asking the backend.
    ///     The interval a backend states decides the saves: 3 saves snapshots at trials 3 and 6 of 8.
    /// </summary>
    [TestMethod]
    public void SnapshotInterval_WithoutAnArgument_IsTheBackendsChoice_ElseOptunas100()
    {
        new JournalStorage(new MemorySnapshotJournal()).SnapshotInterval.Should().Be(100);

        var preferring = new IntervalMemorySnapshotJournal(3);
        var storage = new JournalStorage(preferring);
        storage.SnapshotInterval.Should().Be(3);
        preferring.Asked.Should().Be(1);

        Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(2)).Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 8);
        preferring.Saves.Should().Be(2, "the backend's interval of 3 saves at trials 3 and 6");
        preferring.Asked.Should().Be(1, "the constructor reads the backend's interval once, never at a save");

        var overridden = new IntervalMemorySnapshotJournal(3);
        new JournalStorage(overridden, snapshotInterval: 5).SnapshotInterval.Should().Be(5);
        overridden.Asked.Should().Be(0);
    }

    /// <summary>
    ///     A backend interval below 1 is refused as an argument error on the backend, before the journal is read; the
    ///     same value given as the argument is refused as out of range (<see cref="SnapshotInterval_BelowOne_IsRefused" />).
    /// </summary>
    /// <param name="interval">The backend's refused interval.</param>
    [TestMethod]
    [DataRow(0)]
    [DataRow(-2)]
    public void SnapshotInterval_FromTheBackend_BelowOne_IsRefused(int interval)
    {
        var journal = new IntervalMemorySnapshotJournal(interval);

        var act = () => new JournalStorage(journal);

        // The expectation is built invariantly, as the message is: under sv-SE a plain $"{interval}" says U+2212 for -2.
        act.Should().ThrowExactly<ArgumentException>().WithParameterName("logStorage")
            .WithMessage(string.Create(CultureInfo.InvariantCulture,
                $"The backend's DefaultSnapshotInterval must be at least 1, but it is {interval}.*"));
        journal.ReadsFrom.Should().BeEmpty();
    }

    /// <summary>An interval below 1 is refused before the backend is touched.</summary>
    /// <param name="interval">The refused interval.</param>
    [TestMethod]
    [DataRow(0)]
    [DataRow(-5)]
    public void SnapshotInterval_BelowOne_IsRefused(int interval)
    {
        var journal = new MemorySnapshotJournal();

        var act = () => new JournalStorage(journal, snapshotInterval: interval);

        act.Should().Throw<ArgumentOutOfRangeException>().WithParameterName("snapshotInterval");
        journal.ReadsFrom.Should().BeEmpty();
    }

    // ------------------------------------------------------------------ default lock

    /// <summary>
    ///     Stands in for <see cref="JournalFileSymlinkLock" /> in a process that cannot create symbolic links.
    ///     By default it throws exactly what <c>File.CreateSymbolicLink</c> throws on Windows without Developer
    ///     Mode (ERROR_PRIVILEGE_NOT_HELD, HRESULT 0x80070522), which the real lock rethrows.
    /// </summary>
    /// <param name="failure">
    ///     The exception to throw instead, e.g. the <see cref="UnauthorizedAccessException" /> .NET raises for
    ///     EPERM on a Unix filesystem without symbolic links; <c>null</c> keeps the Windows failure.
    /// </param>
    private sealed class NoSymlinkLock(Exception? failure = null) : BaseJournalFileLock
    {
        /// <summary>How many times the default lock tried this protocol.</summary>
        public int AcquireCalls;

        /// <summary>Fails like a symbolic-link creation the process or filesystem does not allow.</summary>
        /// <returns>Never returns.</returns>
        /// <exception cref="IOException">Always, unless another failure was configured.</exception>
        public override bool Acquire()
        {
            AcquireCalls++;
            throw failure ?? new IOException(
                "A required privilege is not held by the client.", unchecked((int)0x80070522));
        }

        /// <summary>Never reached: this protocol never acquires.</summary>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public override void Release() => throw new InvalidOperationException("The symlink protocol never acquired.");
    }

    // [Misaligned] Python's JournalFileBackend keeps the symlink lock and raises where symbolic links
    // cannot be created. OptunaSharp's default lock switches to the open-file protocol there instead. Both
    // protocols use the same lock path, so C# and Python workers still exclude each other. Where symlinks
    // work, the behavior is Optuna's.

    /// <summary>
    ///     Regression for the Windows default: without the symlink privilege, the first journal write threw
    ///     "A required privilege is not held by the client". The default lock must switch to the open-file
    ///     protocol, lock with a regular file at the same path, and never retry symbolic links.
    /// </summary>
    [TestMethod]
    [Misaligned]
    public void DefaultLock_SwitchesToOpenLock_WhenSymlinksCannotBeCreated()
    {
        var symlinkLock = new NoSymlinkLock();
        int openLocksBuilt = 0;
        var lockObj = new JournalFileDefaultLock(symlinkLock, () =>
        {
            openLocksBuilt++;
            return new JournalFileOpenLock(_path);
        });

        lockObj.Acquire().Should().BeTrue();
        lockObj.UsesOpenLock.Should().BeTrue();
        File.Exists(_path + ".lock").Should().BeTrue();
        new FileInfo(_path + ".lock").LinkTarget.Should().BeNull("the open-file protocol locks with a regular file");
        lockObj.Release();
        File.Exists(_path + ".lock").Should().BeFalse();

        lockObj.Acquire().Should().BeTrue();
        lockObj.Release();
        symlinkLock.AcquireCalls.Should().Be(1, "the switch is permanent for the instance");
        openLocksBuilt.Should().Be(1);
    }

    /// <summary>
    ///     The Unix shape of the same problem: symlink(2) returns EPERM on a filesystem without symbolic links
    ///     (FAT/exFAT), which .NET raises as <see cref="UnauthorizedAccessException" /> straight through the
    ///     symlink lock. The default lock switches for it too.
    /// </summary>
    [TestMethod]
    [Misaligned]
    public void DefaultLock_SwitchesToOpenLock_WhenTheFilesystemRejectsSymlinks()
    {
        var symlinkLock = new NoSymlinkLock(new UnauthorizedAccessException("Operation not permitted"));
        var lockObj = new JournalFileDefaultLock(symlinkLock, () => new JournalFileOpenLock(_path));

        lockObj.Acquire().Should().BeTrue();
        lockObj.UsesOpenLock.Should().BeTrue();
        lockObj.Release();
        File.Exists(_path + ".lock").Should().BeFalse();
    }

    /// <summary>
    ///     A journal that cannot be locked at all must still fail loudly: when the open-file protocol cannot
    ///     create its file either, its exception propagates instead of being swallowed by the switch.
    /// </summary>
    [TestMethod]
    public void DefaultLock_Propagates_WhenTheOpenLockCannotCreateItsFileEither()
    {
        string unreachable = Path.Combine(Path.GetTempPath(), $"optunasharp-missing-{Guid.NewGuid():N}", "journal.log");
        var lockObj = new JournalFileDefaultLock(new NoSymlinkLock(), () => new JournalFileOpenLock(unreachable));

        var act = () => lockObj.Acquire();
        act.Should().Throw<DirectoryNotFoundException>();
    }

    /// <summary>
    ///     Contention is not a reason to switch: while another process holds the lock (here as a regular
    ///     file, as an open-file or Python worker would), the default lock waits, and takes the lock once it
    ///     is released. Holds whichever protocol this machine supports.
    /// </summary>
    [TestMethod]
    public void DefaultLock_WaitsWhileAnotherProcessHoldsTheLock()
    {
        File.WriteAllText(_path + ".lock", "");
        var lockObj = new JournalFileDefaultLock(_path);

        var acquiring = System.Threading.Tasks.Task.Run(() => lockObj.Acquire());
        acquiring.Wait(TimeSpan.FromMilliseconds(300)).Should().BeFalse("a held lock must block the acquire");

        File.Delete(_path + ".lock");
        acquiring.Wait(TimeSpan.FromSeconds(10)).Should().BeTrue();
        acquiring.Result.Should().BeTrue();
        lockObj.Release();
        File.Exists(_path + ".lock").Should().BeFalse();
    }

    /// <summary>
    ///     A backend built without a lock uses the default lock, an explicit lock is used as given, and a
    ///     journal on the default lock works end to end on this machine, with no lock left behind.
    /// </summary>
    [TestMethod]
    public void Backend_WithoutLock_UsesTheDefaultLock_AndAnExplicitLockAsGiven()
    {
        new JournalFileBackend(_path).LockObj.Should().BeOfType<JournalFileDefaultLock>();
        var explicitLock = new JournalFileOpenLock(_path);
        new JournalFileBackend(_path, explicitLock).LockObj.Should().BeSameAs(explicitLock);

        var study = Optuna.CreateStudy(
            storage: new JournalStorage(new JournalFileBackend(_path)), sampler: new RandomSampler(seed: 3));
        study.Optimize(t => t.SuggestFloat("x", -1, 1), nTrials: 3);
        study.Trials.Should().HaveCount(3);
        File.Exists(_path + ".lock").Should().BeFalse();
    }
}
