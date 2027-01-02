using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storages;

[TestClass]
public sealed class JournalRecordReplayTests
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"journal-replay-{Guid.NewGuid():N}.log");
    private static readonly StudyDirection[] Minimize = { StudyDirection.Minimize };

    [TestCleanup]
    public void Cleanup() => File.Delete(_path);

    private JournalStorage Open() => new(new JournalFileBackend(_path));

    [TestMethod]
    public void FailedDiskFlush_ThrowsBeforeReplayAndReleasesTheLock()
    {
        if (!OperatingSystem.IsLinux())
            Assert.Inconclusive("This test uses Linux /dev/null to accept a write but reject fsync.");

        var storage = Open();
        int study = storage.CreateNewStudy(Minimize, "durability");
        byte[] original = File.ReadAllBytes(_path);

        // Keep the lock in the test directory. Only the journal descriptor targets /dev/null.
        File.Delete(_path);
        File.CreateSymbolicLink(_path, "/dev/null");
        // A fresh backend has no prior history to reject before reaching fsync.
        var failing = Open();
        const int invalidArgument = 22; // Linux EINVAL from fsync.
        var ordinary = Assert.ThrowsExactly<IOException>(() => failing.SetStudyUserAttr(study, "lost", 1));
        Assert.AreEqual(invalidArgument, ordinary.HResult);
        Assert.IsFalse(Path.Exists(_path + ".lock"));

        // Plain trial creation takes the private, byte-verified append path.
        var verified = Assert.ThrowsExactly<IOException>(() => failing.CreateNewTrial(study));
        Assert.AreEqual(invalidArgument, verified.HResult);
        Assert.IsFalse(Path.Exists(_path + ".lock"));

        File.Delete(_path);
        File.WriteAllBytes(_path, original);
        Assert.AreEqual(0, storage.CreateNewTrial(study));
        Assert.IsFalse(storage.GetStudyUserAttrs(study).ContainsKey("lost"));
        Assert.AreEqual(1, Open().GetAllTrials(study).Count);
    }

    private static long[] Bits(IEnumerable<double> values)
        => values.Select(BitConverter.DoubleToInt64Bits).ToArray();

    private FrozenTrial CheckReplay(JournalStorage storage, int id, TrialState state, double[]? expected)
    {
        var live = storage.GetTrial(id);
        var fresh = Open().GetTrial(id);
        Assert.AreEqual(id, live.TrialId);
        Assert.AreEqual(id, fresh.TrialId);
        Assert.AreEqual(fresh.Number, live.Number);
        Assert.AreEqual(state, live.State);
        Assert.AreEqual(state, fresh.State);
        Assert.AreEqual(fresh.DatetimeStart, live.DatetimeStart);
        Assert.AreEqual(fresh.DatetimeComplete, live.DatetimeComplete);
        if (expected is null)
        {
            Assert.IsNull(live.Values);
            Assert.IsNull(fresh.Values);
        }
        else
        {
            Assert.IsNotNull(live.Values);
            Assert.IsNotNull(fresh.Values);
            CollectionAssert.AreEqual(Bits(expected), Bits(fresh.Values));
            CollectionAssert.AreEqual(Bits(fresh.Values), Bits(live.Values));
        }
        return live;
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void FiniteRecords_PreserveAllBitsAndDetachTheSource(bool explicitLock)
    {
        var backend = explicitLock
            ? new JournalFileBackend(_path, new JournalFileOpenLock(_path))
            : new JournalFileBackend(_path);
        var writer = new JournalStorage(backend);
        int study = writer.CreateNewStudy(Minimize, "finite");
        double[] values =
        {
            -0.0, 0.0, double.Epsilon, -double.Epsilon, double.MinValue, double.MaxValue,
            Math.BitIncrement(1.0), Math.BitDecrement(-1.0), BitConverter.Int64BitsToDouble(0x000fffffffffffff)
        };
        for (int index = 0; index < values.Length; index++)
        {
            int id = writer.CreateNewTrial(study);
            Assert.AreEqual(index, id);
            var before = CheckReplay(writer, id, TrialState.Running, null);
            Assert.IsNotNull(before.DatetimeStart);
            Assert.IsNull(before.DatetimeComplete);
            var input = new[] { values[index] };
            Assert.IsTrue(writer.SetTrialStateValues(id, TrialState.Complete, input));
            input[0] = 21.0;
            var after = CheckReplay(writer, id, TrialState.Complete, new[] { values[index] });
            Assert.IsNotNull(after.DatetimeComplete);
            Assert.AreEqual(TrialState.Running, before.State);
            Assert.IsNull(before.Values);
        }
        var records = new JournalFileBackend(_path).ReadLogs(0).ToList();
        Assert.AreEqual(1 + values.Length * 2, records.Count);
        for (int i = 0; i < values.Length; i++)
        {
            var create = records[1 + i * 2];
            var complete = records[2 + i * 2];
            Assert.AreEqual((long)JournalOperation.CreateTrial, create["op_code"]);
            Assert.AreEqual((long)JournalOperation.SetTrialStateValues, complete["op_code"]);
            Assert.AreEqual(create["worker_id"], complete["worker_id"]);
            Assert.IsFalse(create.ContainsKey("values"));
            Assert.IsTrue(complete.ContainsKey("datetime_complete"));
        }
        Assert.AreEqual((byte)'\n', File.ReadAllBytes(_path)[^1]);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void MultiObjective_CopiesFiniteValuesAndCanonicalizesNonfinitePayloads(bool nonfinite)
    {
        var storage = Open();
        int study = storage.CreateNewStudy(Enumerable.Repeat(StudyDirection.Minimize, 5).ToArray());
        int id = storage.CreateNewTrial(study);
        double payload = BitConverter.Int64BitsToDouble(0x7ff8000000000123L);
        var input = nonfinite
            ? new List<double> { -0.0, double.PositiveInfinity, payload, double.NegativeInfinity, -double.Epsilon }
            : new List<double> { -0.0, double.MaxValue, double.Epsilon, double.MinValue, Math.BitIncrement(1.0) };
        var expected = input.ToArray();
        if (nonfinite)
            expected[2] = double.NaN;
        Assert.IsTrue(storage.SetTrialStateValues(id, TrialState.Complete, input));
        input.Clear();
        CheckReplay(storage, id, TrialState.Complete, expected);
    }

    [TestMethod]
    [DataRow(TrialState.Fail)]
    [DataRow(TrialState.Pruned)]
    public void NullValues_AreDistinctFromAnEmptyList(TrialState finish)
    {
        var storage = Open();
        int study = storage.CreateNewStudy(Minimize);
        int first = storage.CreateNewTrial(study);
        int second = storage.CreateNewTrial(study);
        Assert.IsTrue(storage.SetTrialStateValues(first, finish));
        Assert.IsTrue(storage.SetTrialStateValues(second, finish, Array.Empty<double>()));
        CheckReplay(storage, first, finish, null);
        CheckReplay(storage, second, finish, Array.Empty<double>());
    }

    [TestMethod]
    public void WaitingClaim_OnlyTheWinningWorkerAppendsAndSubsequentClaimsSeeTheRequeue()
    {
        var first = Open();
        int study = first.CreateNewStudy(Minimize);
        var second = Open();
        int id = first.CreateNewTrial(study, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        var waiting = CheckReplay(first, id, TrialState.Waiting, null);
        Assert.IsNull(waiting.DatetimeStart);
        Assert.IsTrue(second.SetTrialStateValues(id, TrialState.Running));
        long length = new FileInfo(_path).Length;
        Assert.IsFalse(first.SetTrialStateValues(id, TrialState.Running));
        Assert.AreEqual(length, new FileInfo(_path).Length);
        Assert.IsNotNull(CheckReplay(second, id, TrialState.Running, null).DatetimeStart);
        Assert.AreEqual(TrialState.Waiting, waiting.State);
        Assert.IsTrue(second.SetTrialStateValues(id, TrialState.Waiting));
        Assert.IsTrue(first.SetTrialStateValues(id, TrialState.Running));
        Assert.IsTrue(first.SetTrialStateValues(id, TrialState.Complete, new[] { -0.0 }));
        Assert.ThrowsExactly<UpdateFinishedTrialError>(() => second.SetTrialStateValues(id, TrialState.Running));
        CheckReplay(second, id, TrialState.Complete, new[] { -0.0 });
        Assert.AreEqual(6, File.ReadAllLines(_path).Length);
    }

    [TestMethod]
    public void Template_DecodesNestedAttributesAndPreservesIntermediateValues()
    {
        var storage = Open();
        int study = storage.CreateNewStudy(Minimize);
        var nested = new List<object?> { 7, "record" };
        var template = FrozenTrial.CreateTrial(value: -0.0,
            @params: new OrderedDict<string, object?> { ["x"] = 0.25 },
            distributions: new OrderedDict<string, BaseDistribution> { ["x"] = new FloatDistribution(0, 1) },
            userAttrs: new OrderedDict<string, object?> { ["list"] = nested },
            systemAttrs: new OrderedDict<string, object?> { ["group"] = 8 },
            intermediateValues: new OrderedDict<long, double> { [1L << 36] = -double.Epsilon });
        int id = storage.CreateNewTrial(study, template);
        nested.Clear();
        template.UserAttrsDict.Clear();
        template.SystemAttrsDict.Clear();
        template.ParamsDict["x"] = 0.75;
        template.IntermediateValues.Clear();
        var live = CheckReplay(storage, id, TrialState.Complete, new[] { -0.0 });
        foreach (var record in new[] { live, Open().GetTrial(id) })
        {
            CollectionAssert.AreEqual(new object?[] { 7L, "record" }, (List<object?>)record.UserAttrs["list"]!);
            Assert.AreEqual(8L, record.SystemAttrs["group"]);
            Assert.AreEqual(0.25, record.Params["x"]);
            Assert.AreEqual(-double.Epsilon, record.IntermediateValues[1L << 36]);
        }
    }

    private sealed class Once(Action onRead) : IReadOnlyList<double>
    {
        public int Reads { get; private set; }
        public int Count => throw new InvalidOperationException("The source only supports enumeration.");
        public double this[int index] => throw new InvalidOperationException("Unexpected indexed read.");
        public IEnumerator<double> GetEnumerator()
        {
            if (++Reads != 1)
                throw new InvalidOperationException("Objective values were enumerated twice.");
            onRead();
            yield return -0.0;
        }
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }

    [TestMethod]
    public void SourceEnumeration_WritesAnotherWorkersRecordBeforeTheLocalCompletion()
    {
        var writer = Open();
        int study = writer.CreateNewStudy(Minimize);
        var other = Open();
        int first = other.CreateNewTrial(study);
        int second = writer.CreateNewTrial(study);
        Assert.AreEqual(first + 1, second);
        var input = new Once(() => other.SetTrialUserAttr(second, "seen", 41));
        Assert.IsTrue(writer.SetTrialStateValues(second, TrialState.Complete, input));
        Assert.AreEqual(1, input.Reads);
        var final = CheckReplay(writer, second, TrialState.Complete, new[] { -0.0 });
        Assert.AreEqual(41L, final.UserAttrs["seen"]);
        Assert.AreEqual(1, final.Number);
        CheckReplay(writer, first, TrialState.Running, null);
        Assert.AreEqual(5, File.ReadAllLines(_path).Length);
    }

    // Cast<object?> uses this alternate sequence. The wrapped number serializes
    // as a scalar, but Convert.ToDouble on the wrapper itself would throw.
    private sealed class DualValues : IReadOnlyList<double>, IEnumerable<object?>
    {
        public int Reads { get; private set; }
        public int Count => 1;
        public double this[int index] => 42.0;
        IEnumerator<double> IEnumerable<double>.GetEnumerator() => throw new InvalidOperationException("Wrong sequence.");
        IEnumerator IEnumerable.GetEnumerator() => throw new InvalidOperationException("Wrong sequence.");
        IEnumerator<object?> IEnumerable<object?>.GetEnumerator()
        {
            Reads++;
            yield return CategoricalChoice.From(-0.0);
        }
    }

    [TestMethod]
    public void AlternativeObjectEnumerable_UsesTheDecodedNumber()
    {
        var storage = Open();
        int trial = storage.CreateNewTrial(storage.CreateNewStudy(Minimize));
        var values = new DualValues();
        Assert.IsTrue(storage.SetTrialStateValues(trial, TrialState.Complete, values));
        Assert.AreEqual(1, values.Reads);
        CheckReplay(storage, trial, TrialState.Complete, new[] { -0.0 });
    }

    [TestMethod]
    public void LaggingWriter_ConsumesRejectedRecordsOnceAndKeepsItsOwnTrialId()
    {
        var first = Open();
        int study = first.CreateNewStudy(Minimize);
        int id = first.CreateNewTrial(study);
        var other = Open();
        Assert.IsTrue(other.SetTrialStateValues(id, TrialState.Complete, new[] { 1.0 }));
        Assert.ThrowsExactly<UpdateFinishedTrialError>(
            () => first.SetTrialStateValues(id, TrialState.Complete, new[] { 0.5 }));
        Assert.ThrowsExactly<KeyError>(() => first.CreateNewTrial(999));
        Assert.ThrowsExactly<KeyError>(() => first.SetTrialStateValues(999, TrialState.Fail));
        int remote = other.CreateNewTrial(study);
        int local = first.CreateNewTrial(study);
        Assert.AreEqual(id + 1, remote);
        Assert.AreEqual(remote + 1, local);
        CheckReplay(first, id, TrialState.Complete, new[] { 1.0 });
        CheckReplay(first, remote, TrialState.Running, null);
        CheckReplay(other, local, TrialState.Running, null);
    }
}
