using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using NumSharp;
using OptunaSharp.Storages.Journal;
using Row = OptunaSharp.Collections.OrderedDict<string, object?>;

namespace OptunaSharp.Tests.Storages;

[TestClass]
public sealed class JournalDurabilityTests
{
    private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory();
    private string Pathname => Path.Combine(_dir.FullName, "test.log");

    [TestCleanup]
    public void Cleanup() => _dir.Delete(true);

    private JournalStorage Open() => new(new JournalFileBackend(Pathname));

    [TestMethod]
    [DataRow("ask")]
    [DataRow("tell")]
    [DataRow("batch")]
    [DataRow("reopen")]
    [DataRow("optimize")]
    public void IncompleteTail_RejectsAppendWithoutChangingBytes(string operation)
    {
        var storage = Open();
        var study = Optuna.CreateStudy(storage: storage, studyName: "partial");
        var first = study.Ask();
        byte[] expected = Array.Empty<byte>();
        void Interrupt()
        {
            File.AppendAllText(Pathname, "{\"op_code\":2,\"");
            expected = File.ReadAllBytes(Pathname);
        }

        if (operation != "optimize")
            Interrupt();
        void Append()
        {
            switch (operation)
            {
                case "ask": study.Ask(); break;
                case "tell": study.Tell(first, 1.5); break;
                case "batch": study.SetUserAttrs(new Dictionary<string, object?> { ["a"] = 1, ["b"] = 2 }); break;
                case "reopen": Open().CreateNewTrial(0); break;
                case "optimize": study.Optimize(_ => { Interrupt(); return 1.5; }, nTrials: 1); break;
            }
        }

        Assert.ThrowsExactly<IOException>(Append);
        CollectionAssert.AreEqual(expected, File.ReadAllBytes(Pathname));
        Assert.IsFalse(Path.Exists(Pathname + ".lock"));
        Assert.AreEqual(TrialState.Running, Open().GetTrial(0).State);
    }

    [TestMethod]
    [DataRow("missing")]
    [DataRow("truncated")]
    [DataRow("replaced")]
    [DataRow("same-header")]
    public void ActiveJournal_DoesNotAppendIntoAChangedHistory(string damage)
    {
        var storage = Open();
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "start");
        storage.CreateNewTrial(study);
        storage.SetStudyUserAttr(study, "previous", "alpha");
        if (damage == "truncated")
            File.WriteAllText(Pathname, "");
        else
        {
            File.Move(Pathname, Pathname + ".old");
            if (damage == "replaced")
                File.WriteAllText(Pathname, File.ReadAllText(Pathname + ".old").Replace("start", "other"));
            if (damage == "same-header")
                File.WriteAllText(Pathname, File.ReadAllText(Pathname + ".old").Replace("alpha", "bravo"));
        }

        string? expected = File.Exists(Pathname) ? File.ReadAllText(Pathname) : null;
        Assert.Throws<IOException>(() => storage.SetStudyUserAttr(study, "a", 1));
        Assert.AreEqual(expected, File.Exists(Pathname) ? File.ReadAllText(Pathname) : null);
    }

    [TestMethod]
    public void ExistingCompanionData_IsNotDeletedByALockAttempt()
    {
        string owner = Pathname + ".lock.owner";
        File.WriteAllText(owner, "unrelated content");
        var gate = new JournalFileOpenLock(Pathname);
        Assert.ThrowsExactly<IOException>(() => gate.Acquire());
        Assert.AreEqual("unrelated content", File.ReadAllText(owner));
        Assert.IsFalse(Path.Exists(Pathname + ".lock"));
    }

    [TestMethod]
    public void DeniedLock_DoesNotWriteOrRelease()
    {
        var gate = new DeniedLock();
        var backend = new JournalFileBackend(Pathname, gate);
        Assert.ThrowsExactly<IOException>(() => backend.AppendLogs(new[] { new Row { ["value"] = 1 } }));
        Assert.AreEqual(0L, new FileInfo(Pathname).Length);
        Assert.AreEqual(0, gate.Releases);
    }

    private sealed class DeniedLock : BaseJournalFileLock
    {
        public int Releases;
        public override bool Acquire() => false;
        public override void Release() => Releases++;
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task SlowHolder_KeepsExclusivityBeyondGrace(bool symlink)
    {
        File.WriteAllText(Pathname, "");
        BaseJournalFileLock first = symlink ? new JournalFileSymlinkLock(Pathname) : new JournalFileOpenLock(Pathname);
        try { first.Acquire(); }
        catch (Exception e) when (symlink && e is IOException or UnauthorizedAccessException)
        {
            Assert.Inconclusive("Creating a symbolic link requires filesystem support and permission.");
        }
        var second = new JournalFileOpenLock(Pathname, gracePeriod: 1);
        var pending = Task.Run(() => second.Acquire());
        try
        {
            await Task.Delay(1700);
            Assert.IsFalse(pending.IsCompleted);
        }
        finally
        {
            first.Release();
        }
        Assert.IsTrue(await pending.WaitAsync(TimeSpan.FromSeconds(8)));
        Assert.ThrowsExactly<RuntimeError>(first.Release);
        Assert.IsTrue(Path.Exists(Pathname + ".lock"));
        second.Release();
    }

    [TestMethod]
    public void CorruptSnapshot_FallsBackToExactTrialValues()
    {
        var backend = new SnapshotBackend();
        var storage = new JournalStorage(backend, snapshotInterval: 1);
        int study = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "first");
        int trial = storage.CreateNewTrial(study);
        storage.SetTrialStateValues(trial, TrialState.Complete, new[] { 123.25 });
        storage.CreateNewTrial(study);
        int offset = backend.Snapshot!.AsSpan().IndexOf(BitConverter.GetBytes(123.25));
        Assert.IsTrue(offset >= 0);
        backend.Snapshot![offset + 5] ^= 0x40;
        Assert.AreEqual(123.25, new JournalStorage(backend).GetTrial(0).Value);
    }

    [TestMethod]
    public void ReplacedLog_DiscardsASnapshotFromThePreviousStudy()
    {
        var a = new SnapshotBackend();
        var writer = new JournalStorage(a, snapshotInterval: 1);
        int study = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "first");
        writer.CreateNewTrial(study);
        writer.CreateNewTrial(study);
        var b = new SnapshotBackend();
        var other = new JournalStorage(b);
        other.CreateNewStudy(new[] { StudyDirection.Minimize }, "other");
        b.Snapshot = a.Snapshot;
        Assert.AreEqual("other", new JournalStorage(b).GetStudyNameFromId(0));
        other.CreateNewTrial(study);
        other.CreateNewTrial(study);
        Assert.AreEqual("other", new JournalStorage(b).GetStudyNameFromId(0));
    }

    private sealed class SnapshotBackend : BaseJournalBackend, IBaseJournalSnapshot
    {
        private readonly List<Row> _logs = new();
        public byte[]? Snapshot;
        public override IEnumerable<Row> ReadLogs(int start) => _logs.Skip(start);
        public override void AppendLogs(IReadOnlyList<Row> logs) => _logs.AddRange(logs);
        public void SaveSnapshot(byte[] value) => Snapshot = value;
        public byte[]? LoadSnapshot() => Snapshot;
    }
}
