using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Threading;
using OptunaSharp.Storages.Journal;

namespace OptunaSharp.Tests.Storages;

[TestClass]
public sealed class JournalAdmissionTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(15);
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory();
    private string Journal => Path.Combine(_root.FullName, "data.log");

    [TestCleanup]
    public void Cleanup() => _root.Delete(true);

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void OlderWaiters_KeepTheirTurnWhenHolderImmediatelyReacquires(bool mixed)
    {
        File.WriteAllText(Journal, "");
        if (mixed)
        {
            try { File.CreateSymbolicLink(Journal + ".probe", Journal); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                Assert.Inconclusive("Creating symbolic links requires filesystem support and permission.");
            }
        }

        var holder = new JournalFileOpenLock(Journal);
        var order = new ConcurrentQueue<int>();
        var errors = new ConcurrentQueue<Exception>();
        var waiters = new Thread[4];
        holder.Acquire();
        try
        {
            for (int i = 0; i < waiters.Length; i++)
            {
                int index = i;
                string path = Path.Combine(_root.FullName, ".", "data.log");
                BaseJournalFileLock gate = mixed && (index & 1) == 0
                    ? new JournalFileSymlinkLock(path) : new JournalFileOpenLock(path);
                waiters[i] = StartWaiting(gate, () => order.Enqueue(index), errors);
            }
        }
        finally
        {
            holder.Release();
        }
        // A hot writer gets another attempt before waiters' exponential sleeps expire.
        holder.Acquire();
        try { order.Enqueue(waiters.Length); }
        finally { holder.Release(); }
        foreach (var waiter in waiters)
            Assert.IsTrue(waiter.Join(Limit), "A queued writer was stranded.");
        Assert.AreEqual(0, errors.Count, string.Join(Environment.NewLine, errors));
        CollectionAssert.AreEqual(Enumerable.Range(0, waiters.Length + 1).ToArray(), order.ToArray());
    }

    [TestMethod]
    public void AbandonedLock_AfterHandleFinalization_AWaiterCanRecover()
    {
        var owner = LeaveUnreleased(Journal);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        Assert.IsFalse(owner.IsAlive);
        var next = new JournalFileOpenLock(Journal, gracePeriod: 1);
        var errors = new ConcurrentQueue<Exception>();
        int entered = 0;
        var waiting = StartWaiting(next, () => Interlocked.Increment(ref entered), errors);
        if (!waiting.Join(TimeSpan.FromSeconds(6)))
        {
            waiting.Interrupt();
            waiting.Join(Limit);
            Assert.Fail("The local queue kept the abandoned writer alive after its OS handle closed.");
        }
        Assert.AreEqual(0, errors.Count, string.Join(Environment.NewLine, errors));
        Assert.AreEqual(1, entered);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference LeaveUnreleased(string path)
    {
        var holder = new JournalFileOpenLock(path);
        holder.Acquire();
        return new WeakReference(holder);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void InterruptedWaiter_DoesNotStrandTheNextWriterOrBlockOtherJournals(bool behindHead)
    {
        var errors = new ConcurrentQueue<Exception>();
        var gate = new JournalFileOpenLock(Journal);
        gate.Acquire();
        int entered = 0;
        Thread? next = null, head = null;
        try
        {
            if (behindHead)
                head = StartWaiting(gate, () => Interlocked.Increment(ref entered), errors);
            var interrupted = StartWaiting(gate, () => Interlocked.Increment(ref entered), errors);
            next = StartWaiting(gate, () => Interlocked.Increment(ref entered), errors);
            interrupted.Interrupt();
            Assert.IsTrue(interrupted.Join(Limit));
            var other = new JournalFileOpenLock(Journal + ".other");
            Assert.IsTrue(other.Acquire());
            other.Release();
        }
        finally
        {
            gate.Release();
        }
        if (head is not null)
            Assert.IsTrue(head.Join(Limit));
        Assert.IsTrue(next!.Join(Limit));
        Assert.AreEqual(behindHead ? 2 : 1, entered);
        Assert.IsInstanceOfType<ThreadInterruptedException>(errors.Single());
    }

    private static Thread StartWaiting(BaseJournalFileLock gate, Action onEntry, ConcurrentQueue<Exception> errors)
    {
        using var started = new ManualResetEventSlim();
        var thread = new Thread(() =>
        {
            try
            {
                started.Set();
                gate.Acquire();
                try { onEntry(); }
                finally { gate.Release(); }
            }
            catch (Exception error) { errors.Enqueue(error); }
        }) { IsBackground = true };
        thread.Start();
        Assert.IsTrue(started.Wait(Limit));
        Assert.IsTrue(SpinWait.SpinUntil(() => (thread.ThreadState & ThreadState.WaitSleepJoin) != 0, Limit),
            "The waiter should block before the next writer starts.");
        return thread;
    }
}
