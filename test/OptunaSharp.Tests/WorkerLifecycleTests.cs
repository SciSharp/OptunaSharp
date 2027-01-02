using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests;

[TestClass]
public sealed class WorkerLifecycleTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(15);

    [TestMethod]
    [DataRow(1, TrialExecutorKind.DedicatedThreads)]
    [DataRow(2, TrialExecutorKind.DedicatedThreads)]
    [DataRow(2, TrialExecutorKind.ThreadPool)]
    public void LaterRun_DoesNotUndoStopForInflightWorkers(int jobs, TrialExecutorKind kind)
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
        using var arrived = new CountdownEvent(jobs);
        using var stopped = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        int older = 0, newer = 0;
        var first = Task.Factory.StartNew(() => study.Optimize(_ =>
        {
            int index = Interlocked.Increment(ref older);
            if (index <= jobs)
            {
                arrived.Signal();
                if (!arrived.Wait(Limit))
                    throw new TimeoutException();
                if (index == 1)
                {
                    study.Stop();
                    stopped.Set();
                }
                if (!resume.Wait(Limit))
                    throw new TimeoutException();
            }
            return 1.0;
        }, nTrials: 12, nJobs: jobs, executorOptions: new TrialExecutorOptions { Executor = kind }),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        try
        {
            Assert.IsTrue(stopped.Wait(Limit), "The older run must reach Stop first.");
            study.Optimize(_ => Interlocked.Increment(ref newer), nTrials: 3);
        }
        finally
        {
            resume.Set();
            Assert.IsTrue(first.Wait(Limit));
        }
        Assert.AreEqual(3, newer);
        Assert.AreEqual(jobs, older, "A later call cleared Stop before the older workers returned.");
        Assert.IsTrue(study.Trials.All(t => t.State == TrialState.Complete));
    }

    [TestMethod]
    public void ReusedDedicatedWorker_DoesNotLeakTheFirstCallersExecutionContext()
    {
        var scheduler = new TrialWorkerScheduler(TimeSpan.FromSeconds(3));
        var context = new AsyncLocal<string?>();
        context.Value = "first request";
        var initial = Task.Factory.StartNew(() => (Thread.CurrentThread, context.Value),
            CancellationToken.None, TaskCreationOptions.None, scheduler).GetAwaiter().GetResult();
        Assert.AreEqual("first request", initial.Value);
        Assert.IsTrue(SpinWait.SpinUntil(
            () => (initial.CurrentThread.ThreadState & ThreadState.WaitSleepJoin) != 0, Limit));
        context.Value = null;
        Task<(int, string?)> later;
        using (ExecutionContext.SuppressFlow())
            later = Task.Factory.StartNew(() => (Environment.CurrentManagedThreadId, context.Value),
                CancellationToken.None, TaskCreationOptions.None, scheduler);
        var actual = later.GetAwaiter().GetResult();
        Assert.AreEqual(initial.CurrentThread.ManagedThreadId, actual.Item1);
        Assert.IsNull(actual.Item2, "The worker inherited data from the first submitter.");
    }

    [TestMethod]
    public void Heartbeat_JoinAndDisposeWithoutStart_AreSafe()
    {
        var source = new RecordingHeartbeat();
        var worker = new HeartbeatThread(1, source);
        worker.Join();
        worker.Dispose();
        Assert.AreEqual(0, source.Writes);
    }

    [TestMethod]
    public void Heartbeat_DuplicateStartCannotOrphanTheRunningWorker()
    {
        var source = new RecordingHeartbeat();
        using var worker = new HeartbeatThread(1, source);
        worker.Start();
        Assert.IsTrue(source.Started.Wait(Limit));
        try
        {
            Assert.ThrowsExactly<InvalidOperationException>(worker.Start);
        }
        finally
        {
            worker.Join();
        }
        Assert.AreEqual(1, source.Writes);
        Assert.IsFalse(source.First!.IsAlive);
    }

    [TestMethod]
    public void Heartbeat_ConcurrentJoinersWaitForTheLastWrite()
    {
        var source = new RecordingHeartbeat();
        using var release = new ManualResetEventSlim();
        source.OnWrite = () => release.Wait(Limit);
        using var worker = new HeartbeatThread(1, source);
        worker.Start();
        Assert.IsTrue(source.Started.Wait(Limit));
        using var arrived = new CountdownEvent(4);
        var joins = Enumerable.Range(0, 4).Select(_ => Task.Factory.StartNew(() =>
        {
            arrived.Signal();
            worker.Join();
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
        try
        {
            Assert.IsTrue(arrived.Wait(Limit));
            Assert.IsFalse(joins.Any(t => t.IsCompleted));
        }
        finally
        {
            release.Set();
            Assert.IsTrue(Task.WaitAll(joins, Limit));
        }
        Assert.AreEqual(1, source.Writes);
        Assert.IsFalse(source.First!.IsAlive);
    }

    [TestMethod]
    [DataRow("interrupt")]
    [DataRow("partial")]
    [DataRow("outside")]
    [DataRow("1")]
    [DataRow("2")]
    public void IsolatedWorker_StillMakesProgress(string scenario)
    {
        var info = new System.Diagnostics.ProcessStartInfo
        {
            FileName = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet",
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
        };
        info.ArgumentList.Add(System.IO.Path.Combine(AppContext.BaseDirectory, "OptunaSharp.WorkerProbe.dll"));
        info.ArgumentList.Add(scenario);
        using var child = System.Diagnostics.Process.Start(info)!;
        var errors = child.StandardError.ReadToEndAsync();
        if (!child.WaitForExit(45_000))
        {
            child.Kill();
            child.WaitForExit();
            Assert.Fail($"The isolated worker hung in {scenario}.");
        }
        if (child.ExitCode == 77)
            Assert.Inconclusive("This runtime does not support a custom thread-pool maximum.");
        Assert.AreEqual(0, child.ExitCode, errors.GetAwaiter().GetResult());
    }

    [TestMethod]
    public void Heartbeat_JoiningFromItsWriteDoesNotWaitForItself()
    {
        var source = new RecordingHeartbeat();
        var worker = new HeartbeatThread(1, source);
        using var exited = new ManualResetEventSlim();
        source.OnWrite = () =>
        {
            worker.Join();
            exited.Set();
        };
        worker.Start();
        Assert.IsTrue(source.Started.Wait(Limit));
        try
        {
            Assert.IsTrue(exited.Wait(TimeSpan.FromSeconds(3)), "The heartbeat is joining its own thread.");
        }
        finally
        {
            if (!exited.IsSet && source.First!.IsAlive)
                source.First.Interrupt();
            worker.Join();
        }
    }

    [TestMethod]
    [DoNotParallelize]
    [DataRow(false)]
    [DataRow(true)]
    public void InterruptedHeartbeatJoin_StillStoresTheOutcome(bool fails)
    {
        using var release = new ManualResetEventSlim();
        var storage = new RecordingHeartbeat { OnWrite = () => release.Wait(Limit) };
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(17));
        var prior = MonitorGate.WaitHook;
        Thread caller = Thread.CurrentThread;
        bool interrupted = false;
        try
        {
            MonitorGate.WaitHook = wait =>
            {
                if (Thread.CurrentThread != caller || interrupted || !storage.Started.IsSet)
                {
                    wait();
                    return;
                }
                interrupted = true;
                caller.Interrupt();
                try { wait(); }
                finally { release.Set(); }
            };
            void Run() => study.Optimize(_ =>
            {
                if (!storage.Started.Wait(Limit))
                    throw new TimeoutException();
                if (fails)
                    throw new InvalidOperationException("objective error");
                return 7.25;
            }, nTrials: 1);

            if (fails)
                Assert.AreEqual("objective error", Assert.ThrowsExactly<InvalidOperationException>(Run).Message);
            else
                Assert.ThrowsExactly<ThreadInterruptedException>(Run);
            Assert.IsTrue(interrupted);
            var trial = study.Trials.Single();
            Assert.AreEqual(fails ? TrialState.Fail : TrialState.Complete, trial.State);
            if (!fails)
                Assert.AreEqual(7.25, trial.Value);
            Assert.IsFalse(storage.First!.IsAlive);
        }
        finally
        {
            release.Set();
            MonitorGate.WaitHook = prior;
            storage.First?.Join(Limit);
        }
    }

    [TestMethod]
    [DoNotParallelize]
    [DataRow(TrialExecutorKind.DedicatedThreads)]
    [DataRow(TrialExecutorKind.ThreadPool)]
    public void InterruptedFinalWait_DrainsTheWorkerBeforeReturning(TrialExecutorKind kind)
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var waiting = new ManualResetEventSlim();
        using var retriedOrReturned = new ManualResetEventSlim();
        var prior = MonitorGate.WaitHook;
        Exception? error = null;
        int countAtReturn = -1;
        var caller = new Thread(() =>
        {
            try
            {
                study.Optimize(_ =>
                {
                    started.Set();
                    if (!release.Wait(Limit))
                        throw new TimeoutException();
                    return 1.0;
                }, nTrials: 1, nJobs: 2, executorOptions: new TrialExecutorOptions { Executor = kind });
            }
            catch (Exception e)
            {
                error = e;
            }
            finally
            {
                countAtReturn = study.Trials.Count(t => t.State == TrialState.Complete);
                retriedOrReturned.Set();
            }
        }) { IsBackground = true };

        try
        {
            MonitorGate.WaitHook = wait =>
            {
                if (Thread.CurrentThread == caller)
                {
                    if (waiting.IsSet)
                        retriedOrReturned.Set();
                    waiting.Set();
                }
                wait();
            };
            caller.Start();
            Assert.IsTrue(started.Wait(Limit) && waiting.Wait(Limit));
            caller.Interrupt();
            Assert.IsTrue(retriedOrReturned.Wait(Limit));
        }
        finally
        {
            release.Set();
            MonitorGate.WaitHook = prior;
            Assert.IsTrue(caller.Join(Limit));
        }
        Assert.IsInstanceOfType<ThreadInterruptedException>(error);
        Assert.AreEqual(1, countAtReturn, "Optimize returned while the submitted trial was still running.");
    }

    [TestMethod]
    [DoNotParallelize]
    [DataRow(TrialExecutorKind.DedicatedThreads)]
    [DataRow(TrialExecutorKind.ThreadPool)]
    public void LastScheduledWorker_CancellationFromObjectiveStillReachesCaller(TrialExecutorKind kind)
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
        using var cancellation = new CancellationTokenSource();
        using var submitted = new ManualResetEventSlim();
        int caller = Environment.CurrentManagedThreadId;
        var prior = MonitorGate.WaitHook;
        try
        {
            MonitorGate.WaitHook = wait =>
            {
                if (Environment.CurrentManagedThreadId == caller)
                    submitted.Set();
                wait();
            };
            var ex = Assert.Throws<OperationCanceledException>(() => study.Optimize(t =>
            {
                // All work has been submitted when the coordinator reaches its final join.
                if (!submitted.Wait(Limit))
                    throw new TimeoutException();
                cancellation.Cancel();
                t.CancellationToken.ThrowIfCancellationRequested();
                return 1.0;
            }, nTrials: 1, nJobs: 2, executorOptions: new TrialExecutorOptions { Executor = kind },
                ct: cancellation.Token));
            Assert.AreEqual(cancellation.Token, ex.CancellationToken);
            Assert.AreEqual(TrialState.Fail, study.Trials.Single().State);
        }
        finally
        {
            MonitorGate.WaitHook = prior;
        }
    }

    [TestMethod]
    [DoNotParallelize]
    [DataRow(true)]
    [DataRow(false)]
    public void StopDuringCapacityWait_NoUnusedWorkerReseedsTheSampler(bool cancel)
    {
        var sampler = new CountingSampler();
        var study = Optuna.CreateStudy(sampler: sampler);
        using var cancellation = new CancellationTokenSource();
        using var bothRunning = new CountdownEvent(2);
        using var waiting = new ManualResetEventSlim();
        int caller = Environment.CurrentManagedThreadId;
        var prior = MonitorGate.WaitHook;
        try
        {
            MonitorGate.WaitHook = wait =>
            {
                if (Environment.CurrentManagedThreadId == caller)
                    waiting.Set();
                wait();
            };
            void Run() => study.Optimize(t =>
            {
                bothRunning.Signal();
                if (!bothRunning.Wait(Limit) || !waiting.Wait(Limit))
                    throw new TimeoutException();
                if (cancel)
                    cancellation.Cancel();
                else
                    study.Stop();
                return 1.0;
            }, nTrials: 10, nJobs: 2, ct: cancellation.Token);
            if (cancel)
                Assert.Throws<OperationCanceledException>(Run);
            else
                Run();
            Assert.AreEqual(2, study.Trials.Count);
            Assert.AreEqual(2, sampler.Reseeds, "The stop arrived while the coordinator was waiting for a free slot.");
        }
        finally
        {
            MonitorGate.WaitHook = prior;
        }
    }

    private sealed class CountingSampler : RandomSampler
    {
        internal int Reseeds;
        public override void ReseedRng() => Interlocked.Increment(ref Reseeds);
    }

    private sealed class RecordingHeartbeat : InMemoryStorage, IBaseHeartbeat
    {
        public readonly ManualResetEventSlim Started = new();
        public Thread? First;
        public Action? OnWrite;
        public int Writes;

        public void RecordHeartbeat(int trialId)
        {
            Interlocked.CompareExchange(ref First, Thread.CurrentThread, null);
            Interlocked.Increment(ref Writes);
            Started.Set();
            OnWrite?.Invoke();
        }

        public int? GetHeartbeatInterval() => 60;
        public List<int> GetStaleTrialIds(int studyId) => new();
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => null;
    }
}
