using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Collections;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Tests.Storages;

namespace OptunaSharp.Tests.Concurrency;

[TestClass]
[DoNotParallelize]
public sealed class StudyCoordinationTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(12);

    [TestMethod]
    public void TellsThroughTwoCaches_CallAfterTrialOnce()
    {
        var backend = new CachedStorageOrderedReadsTests.FakeDatabase();
        var primary = Optuna.CreateStudy(studyName: "shared", storage: backend);
        var second = Optuna.LoadStudy("shared", backend);
        Assert.AreNotSame(primary.Storage, second.Storage);
        int number = primary.Ask().Number;
        double value = Math.BitIncrement(0.5);
        int callbacks = 0;
        FrozenTrial? result = null;
        Race(pause =>
        {
            primary.Sampler = new AfterSampler(() =>
            {
                Interlocked.Increment(ref callbacks);
                pause();
            });
            primary.Tell(number, value);
        }, () =>
        {
            second.Sampler = new AfterSampler(() => Interlocked.Increment(ref callbacks));
            result = second.Tell(number, 2.0, skipIfFinished: true);
        });
        Assert.AreEqual(1, callbacks);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(result!.Value!.Value));
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void SkipIfExists_ConcurrentEnqueuesUseTheOriginalComparison(bool cached)
    {
        var database = new CachedStorageOrderedReadsTests.FakeDatabase();
        var memory = new DelayedStorage();
        BaseStorage backend = cached ? database : memory;
        var primary = Optuna.CreateStudy(studyName: "queue", storage: backend);
        var second = Optuna.LoadStudy("queue", backend);
        double value = Math.BitIncrement(1.0);
        var firstPoint = new OrderedDict<string, object?> { ["x"] = value };
        var closePoint = new OrderedDict<string, object?> { ["x"] = 1.000005 };
        Race(pause =>
        {
            database.BeforeInsert = memory.BeforeInsert = pause;
            primary.EnqueueTrial(firstPoint, skipIfExists: true);
        }, () => second.EnqueueTrial(closePoint, skipIfExists: true));
        Assert.AreEqual(1, primary.Trials.Count);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value),
            BitConverter.DoubleToInt64Bits(second.Ask().SuggestFloat("x", 0, 2)));
        second.EnqueueTrial(closePoint);
        Assert.AreEqual(2, primary.Trials.Count, "Explicit duplicates remain allowed.");
    }

    private sealed class AfterSampler(Action after) : RandomSampler(3)
    {
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values) => after();
    }

    private sealed class DelayedStorage : InMemoryStorage
    {
        internal Action? BeforeInsert;
        public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null)
        {
            BeforeInsert?.Invoke();
            return base.CreateNewTrial(studyId, templateTrial);
        }
    }

    // Hold the first call at its last step until the contender either reaches a
    // contended lock or completes the whole operation. Neither order needs sleeps.
    private static void Race(Action<Action> first, Action second)
    {
        using var entered = new ManualResetEventSlim();
        using var competing = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        int contender = -1;
        var original = MonitorGate.Hook;
        var owner = Task.Factory.StartNew(() => first(() =>
        {
            if (entered.IsSet)
                return;
            entered.Set();
            Assert.IsTrue(release.Wait(Limit));
        }), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        Task? other = null;
        try
        {
            Assert.IsTrue(entered.Wait(Limit));
            MonitorGate.Hook = (object gate, ref bool taken) =>
            {
                Monitor.TryEnter(gate, ref taken);
                if (taken)
                    return;
                if (Environment.CurrentManagedThreadId == contender)
                    competing.Set();
                Monitor.Enter(gate, ref taken);
            };
            other = Task.Factory.StartNew(() =>
            {
                contender = Environment.CurrentManagedThreadId;
                try { second(); }
                finally { competing.Set(); }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(competing.Wait(Limit));
        }
        finally
        {
            MonitorGate.Hook = original;
            release.Set();
            Assert.IsTrue(Task.WaitAll(other is null ? new[] { owner } : new[] { owner, other }, Limit));
        }
    }
}
