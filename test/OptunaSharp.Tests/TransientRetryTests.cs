using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using OptunaSharp.Artifacts;
using OptunaSharp.Internal;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests;

[TestClass]
public class TransientRetryTests
{
    [TestMethod, DoNotParallelize]
    public void StartupTolerance_ZeroAllowsOneAttemptAndRestoresTheParent()
    {
        TimeSpan saved = StorageOutage.StartupTolerance;
        try
        {
            StorageOutage.StartupTolerance = TimeSpan.Zero;
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => StorageOutage.StartupTolerance = TimeSpan.FromTicks(-1));
            int calls = 0;
            var watch = new OutageWatch("startup", TimeSpan.FromSeconds(10)) { Opening = true };
            using var outer = new RetryWindow(TimeSpan.FromSeconds(10));
            using (new RetryWindow(watch.Tolerance, opening: true))
            {
                Assert.ThrowsExactly<TimeoutException>(() => watch.Run<int>(_ =>
                {
                    calls++;
                    throw new TimeoutException("no connection");
                }, _ => StorageFailure.Outage));
                Assert.AreEqual(1, calls);
            }
            Assert.IsFalse(RetryWindow.Opening);
            Assert.IsTrue(RetryWindow.Remaining > TimeSpan.Zero);
        }
        finally { StorageOutage.StartupTolerance = saved; }
    }

    [TestMethod]
    [DataRow("mutex")]
    [DataRow("file")]
    [DataRow("link")]
    public void TransientLock_CancelledWaiterLeavesQueue(string kind)
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(dir.FullName, "journal");
            File.WriteAllText(path, "");
            string key = StudyOperationScope.FileKey(path);
            BaseJournalFileLock Lock() => kind == "link"
                ? new JournalFileSymlinkLock(path) : new JournalFileOpenLock(path);
            var held = Lock();
            using var ready = new ManualResetEventSlim();
            using var stop = new CancellationTokenSource();
            bool Wait()
            {
                using var scope = OutageWatch.UseStopToken(stop.Token);
                ready.Set();
                try
                {
                    if (kind == "mutex")
                    {
                        using var turn = new StudyOperationScope(key, "tell", 42);
                    }
                    else
                    {
                        var attempt = Lock();
                        attempt.Acquire();
                        attempt.Release();
                    }
                    return false;
                }
                catch (OperationCanceledException) { return true; }
            }
            System.Threading.Tasks.Task<bool> pending;
            bool retired;
            using (var owner = new StudyOperationScope(key, "tell", 42))
            {
                if (kind != "mutex")
                    held.Acquire();
                try
                {
                    pending = System.Threading.Tasks.Task.Run(Wait);
                    Assert.IsTrue(ready.Wait(TimeSpan.FromSeconds(3)));
                    Assert.IsFalse(pending.Wait(100));
                    stop.Cancel();
                    retired = pending.Wait(1000);
                }
                finally { if (kind != "mutex") held.Release(); }
            }
            Assert.IsTrue(pending.Wait(3000));
            Assert.IsTrue(retired && pending.Result, "The cancelled waiter needed the current owner to release.");
            using var next = new StudyOperationScope(key, "tell", 42);
            if (kind != "mutex")
            {
                Assert.IsTrue(held.Acquire());
                held.Release();
            }
        }
        finally { dir.Delete(true); }
    }

    private sealed class RejectedHeartbeat : InMemoryStorage, IBaseHeartbeat
    {
        internal int Calls;
        public void RecordHeartbeat(int id)
        {
            Interlocked.Increment(ref Calls);
            throw new InvalidOperationException("writer retired");
        }
        public int? GetHeartbeatInterval() => 1;
        public List<int> GetStaleTrialIds(int id) => [0];
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => null;
    }

    [TestMethod]
    public void TransientStale_StopsBeforeChangingState()
    {
        var storage = new RejectedHeartbeat();
        var study = Optuna.CreateStudy(storage: storage);
        int trialId = storage.CreateNewTrial(study.StudyId);
        using var source = new CancellationTokenSource(100);
        using var stop = OutageWatch.UseStopToken(source.Token);
        Assert.ThrowsExactly<OperationCanceledException>(() => HeartbeatHelpers.FailStaleTrials(study));
        Assert.AreEqual(TrialState.Running, storage.GetTrial(trialId).State);
    }

    [TestMethod]
    public void PermanentHeartbeatFailureStopsTheWorker()
    {
        var storage = new RejectedHeartbeat();
        using var worker = HeartbeatHelpers.GetHeartbeatThread(7, storage);
        worker.Start();
        Assert.IsTrue(SpinWait.SpinUntil(() => Volatile.Read(ref storage.Calls) != 0, 5000));
        Assert.IsFalse(SpinWait.SpinUntil(() => Volatile.Read(ref storage.Calls) > 1, 1500));
    }

    [TestMethod]
    public void NestedOperationCannotRestartTheOuterBudget()
    {
        var outer = new OutageWatch("first", TimeSpan.FromMilliseconds(180));
        var inner = new OutageWatch("second", TimeSpan.FromSeconds(1.5));
        var elapsed = Stopwatch.StartNew();
        int attempts = 0;
        Assert.ThrowsExactly<IOException>(() => outer.Run(_ => inner.Run<int>(_ =>
        {
            attempts++;
            throw new IOException("lost reply");
        }, _ => StorageFailure.Outage), _ => StorageFailure.Outage));
        Assert.IsTrue(attempts >= 2);
        Assert.IsTrue(elapsed.Elapsed < TimeSpan.FromMilliseconds(900), $"Nested waits lasted {elapsed.Elapsed}.");
    }

    [TestMethod]
    public void AnAttemptThatUsedItsWholeBudgetCannotReplayAMutation()
    {
        var watch = new OutageWatch("first", TimeSpan.FromMilliseconds(100));
        int attempts = 0;
        Assert.ThrowsExactly<TimeoutException>(() => watch.Run<int>(_ =>
        {
            attempts++;
            Thread.Sleep(180);
            throw new TimeoutException("write outcome unknown");
        }, _ => StorageFailure.Outage));
        Assert.AreEqual(1, attempts);
    }

    private sealed class MetadataDrop(bool applied) : InMemoryStorage
    {
        internal int Attempts;
        internal string? Key;

        public override void SetStudySystemAttr(int studyId, string key, object? value)
        {
            Key ??= key;
            Assert.AreEqual(Key, key);
            if (Attempts++ == 0)
            {
                if (applied)
                    base.SetStudySystemAttr(studyId, key, value);
                throw new TimeoutException("Metadata acknowledgement lost");
            }
            base.SetStudySystemAttr(studyId, key, value);
        }
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void TransientMetadata_UsesTheOriginalObjectAndKey(bool applied)
    {
        DirectoryInfo directory = Directory.CreateTempSubdirectory();
        try
        {
            var storage = new MetadataDrop(applied);
            var study = Optuna.CreateStudy(storage: storage);
            var store = new FileSystemArtifactStore(directory.FullName);
            string file = Path.Combine(directory.FullName, "input");
            File.WriteAllText(file, "model");
            string id = ArtifactFunctions.UploadArtifact(store, file, study);
            Assert.AreEqual(applied ? 1 : 2, storage.Attempts);
            Assert.AreEqual(2, directory.GetFiles().Length);
            Assert.AreEqual(id, ArtifactFunctions.GetAllArtifactMeta(study)[0].ArtifactId);
        }
        finally { directory.Delete(true); }
    }

    [TestMethod]
    public void TransientLocalRead_OpensAfterExclusiveAccessEnds()
    {
        var dir = Directory.CreateTempSubdirectory();
        string path = Path.Combine(dir.FullName, "artifact");
        File.WriteAllBytes(path, [5]);
        try
        {
            using var held = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            using var timer = new Timer(_ => held.Dispose(), null, 170, Timeout.Infinite);
            using var read = new FileSystemArtifactStore(dir.FullName).OpenReader("artifact");
            Assert.AreEqual(5, read.ReadByte());
        }
        finally { dir.Delete(true); }
    }

    [TestMethod]
    public void TransientLocalWrite_CommitDoesNotRerunProducer()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            int calls = 0;
            Assert.ThrowsExactly<IOException>(() => DurableFile.Publish(Path.Combine(dir.FullName, "result"),
                s => { calls++; s.WriteByte(5); throw new IOException("partial output", 11); }, false));
            Assert.AreEqual(1, calls);
            Assert.AreEqual(0, dir.GetFiles().Length);
        }
        finally { dir.Delete(true); }
    }

    private sealed class PermanentFailure : IArtifactStore
    {
        internal int Calls;
        private Exception Failure() { Calls++; return new UnauthorizedAccessException("denied"); }
        public Stream OpenReader(string id) => throw Failure();
        public void Write(string id, Stream body) => throw Failure();
        public void Remove(string id) => throw Failure();
    }

    [TestMethod]
    [DataRow("read")]
    [DataRow("write")]
    [DataRow("remove")]
    public void PermanentArtifactFailureIsNeverRetried(string operation)
    {
        var target = new PermanentFailure();
        var store = new Backoff(target, maxRetries: 3, minDelay: 0.001);
        using var body = new MemoryStream();
        Assert.ThrowsExactly<UnauthorizedAccessException>(() =>
        {
            if (operation == "read") store.OpenReader("id").Dispose();
            else if (operation == "write") store.Write("id", body);
            else store.Remove("id");
        });
        Assert.AreEqual(1, target.Calls);
    }
}
