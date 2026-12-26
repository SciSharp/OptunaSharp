using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AwesomeAssertions;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     Heartbeats through an outage of the database: a live trial keeps showing itself, nobody declares it dead by mistake, and
///     a worker whose trial was given up all the same goes on. Each of these differs from Python Optuna on purpose; the tests
///     that pin Python's behavior, for when waiting is switched off, are in <see cref="HeartbeatTests" />.
/// </summary>
[TestClass]
public class HeartbeatOutageTests
{
    /// <summary>
    ///     An in-memory storage with one-second heartbeats whose writes can be made to fail, and which names the stale trials
    ///     the test wants, in turn.
    /// </summary>
    private sealed class UnreliableStorage : InMemoryStorage, IBaseHeartbeat
    {
        private readonly ConcurrentQueue<int[]> _stale = new();
        private int _failures, _written;

        /// <summary>How many of the next heartbeat writes fail.</summary>
        public int Failures
        {
            get => Volatile.Read(ref _failures);
            set => Volatile.Write(ref _failures, value);
        }

        /// <summary>Heartbeats that were written.</summary>
        public int Written => Volatile.Read(ref _written);

        /// <summary>Names the trials that the next question for stale ones is answered with.</summary>
        /// <param name="trialIds">The trials; none for "nobody is stale any more".</param>
        public void NextStale(params int[] trialIds) => _stale.Enqueue(trialIds);

        /// <summary>Fails while failures are ordered, then counts.</summary>
        /// <param name="trialId">Unused.</param>
        /// <exception cref="TimeoutException">A failure was ordered.</exception>
        public void RecordHeartbeat(int trialId)
        {
            if (Interlocked.Decrement(ref _failures) >= 0)
                throw new TimeoutException("the database is away");
            Interlocked.Increment(ref _written);
        }

        /// <summary>The next answer, or nobody.</summary>
        /// <param name="studyId">Unused.</param>
        /// <returns>The trials the test named.</returns>
        public List<int> GetStaleTrialIds(int studyId) => _stale.TryDequeue(out int[]? ids) ? ids.ToList() : new List<int>();

        /// <summary>One second, which also makes the pauses of these tests short.</summary>
        /// <returns>1.</returns>
        public int? GetHeartbeatInterval() => 1;

        /// <summary>What happens to a trial whose worker is gone; <c>null</c> for nothing.</summary>
        public Action<Study, FrozenTrial>? Callback { get; init; }

        /// <summary>The callback that the test has set.</summary>
        /// <returns><see cref="Callback" />.</returns>
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => Callback;
    }

    /// <summary>
    ///     Heartbeats go on after failed writes, and the log mentions the row of failures once. In Python the thread ended at the
    ///     first one, so after a restart of the database every running trial counted as dead.
    /// </summary>
    [TestMethod]
    public void HeartbeatsGoOn_AfterFailedWrites()
    {
        using var log = new LogCapture();
        var storage = new UnreliableStorage { Failures = 2 };
        using (var thread = HeartbeatHelpers.GetHeartbeatThread(7, storage))
        {
            thread.Start();
            SpinWait.SpinUntil(() => storage.Written >= 2, TimeSpan.FromSeconds(20)).Should().BeTrue("the heartbeats go on");
        }
        log.Lines.Should().ContainSingle().Which.Should().Be(
            "A heartbeat of the running trial with trial_id=7 could not be recorded (the database is away). The trial goes on, and " +
            "the heartbeat is tried again.");
    }

    /// <summary>
    ///     A trial whose heartbeat is old, but which beats again a moment later, is alive: after an outage that is the state of
    ///     every trial. Only one that is still missing at the second look is failed.
    /// </summary>
    [TestMethod]
    public void ATrialThatBeatsAgain_IsNotDeclaredDead()
    {
        var storage = new UnreliableStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));
        int alive = storage.CreateNewTrial(study.StudyId), dead = storage.CreateNewTrial(study.StudyId);
        storage.NextStale(alive, dead);
        storage.NextStale(dead);

        HeartbeatHelpers.FailStaleTrials(study);

        storage.GetTrial(alive).State.Should().Be(TrialState.Running);
        storage.GetTrial(dead).State.Should().Be(TrialState.Fail);
    }

    /// <summary>With waiting switched off, the first look decides, as in Python.</summary>
    [TestMethod]
    public void WithWaitingOff_TheFirstLookDecides()
    {
        using var off = new OutageToleranceScope(TimeSpan.Zero);
        var storage = new UnreliableStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));
        int late = storage.CreateNewTrial(study.StudyId);
        storage.NextStale(late);

        HeartbeatHelpers.FailStaleTrials(study);

        storage.GetTrial(late).State.Should().Be(TrialState.Fail);
    }

    /// <summary>
    ///     A trial that another worker gave up while its objective was still running cannot be stored any more. The worker says so
    ///     and goes on with its next trial, instead of ending with <c>ValueError: Cannot tell a FAIL trial.</c>
    /// </summary>
    [TestMethod]
    public void AWorker_GoesOn_WhenItsTrialWasGivenUp()
    {
        using var log = new LogCapture();
        var storage = new UnreliableStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));

        study.Optimize(t =>
        {
            if (t.Number == 1)
                storage.SetTrialStateValues(t.TrialId, TrialState.Fail); // what another worker's FailStaleTrials writes
            return t.SuggestFloat("x", 0, 1);
        }, nTrials: 4);

        study.Trials.Select(t => t.State).Should().Equal(TrialState.Complete, TrialState.Fail, TrialState.Complete, TrialState.Complete);
        log.Lines.Should().ContainSingle(l => l.StartsWith("Trial 1 was given up by another worker while it was running"));
    }

    /// <summary>The same when the trial is given up while its objective still asks for parameters.</summary>
    [TestMethod]
    public void AWorker_GoesOn_WhenItsTrialWasGivenUp_AfterItsLastSuggestion()
    {
        var storage = new UnreliableStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", 0, 1);
            if (t.Number == 1)
                storage.SetTrialStateValues(t.TrialId, TrialState.Fail);
            return x;
        }, nTrials: 3);
        study.Trials.Select(t => t.State).Should().Equal(TrialState.Complete, TrialState.Fail, TrialState.Complete);
    }

    /// <summary>
    ///     A worker that is told to stop hands back the trials it breaks off: each is stored as failed and queued once more, with its
    ///     parameters, so that the next worker runs them. In Python only the trial of a worker that was killed is run again.
    /// </summary>
    /// <param name="nJobs">One worker loop, or three that all have a trial in hand.</param>
    [TestMethod]
    [DataRow(1)]
    [DataRow(3)]
    public void AWorkerThatIsToldToStop_HandsItsTrialsBack(int nJobs)
    {
        var storage = new UnreliableStorage { Callback = new RetryHeartbeatStaleTrialCallback(maxRetry: 3) };
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));
        using var stop = new CancellationTokenSource();
        using var allAtWork = new CountdownEvent(nJobs);

        Action run = () => study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", 0, 1);
            if (allAtWork.Signal())
                stop.Cancel();
            t.CancellationToken.WaitHandle.WaitOne(TimeSpan.FromSeconds(30));
            t.CancellationToken.ThrowIfCancellationRequested();
            return x;
        }, nTrials: 100, nJobs: nJobs, ct: stop.Token);
        run.Should().Throw<OperationCanceledException>().Which.CancellationToken.Should().Be(stop.Token);

        List<FrozenTrial> failed = study.GetTrials(states: new[] { TrialState.Fail });
        List<FrozenTrial> queued = study.GetTrials(states: new[] { TrialState.Waiting });
        study.Trials.Should().HaveCount(2 * nJobs);
        failed.Should().HaveCount(nJobs);
        queued.Select(t => RetryHeartbeatStaleTrialCallback.RetriedTrialNumber(t)).Should().BeEquivalentTo(failed.Select(t => t.Number));

        // The next worker finishes them first, with the same parameters.
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: nJobs);
        study.GetTrials(states: new[] { TrialState.Complete }).Select(t => t.Params["x"]).Should().BeEquivalentTo(failed.Select(t => t.Params["x"]));
    }

    /// <summary>Without a callback, or with waiting for outages switched off, a broken-off trial is only stored as failed, as in Python.</summary>
    /// <param name="waiting">Whether waiting for outages stays on, in which case the storage has no callback.</param>
    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void ABrokenOffTrial_StaysFailed_WithoutACallbackOrWithWaitingOff(bool waiting)
    {
        using OutageToleranceScope? off = waiting ? null : new OutageToleranceScope(TimeSpan.Zero);
        var storage = new UnreliableStorage { Callback = waiting ? null : new RetryHeartbeatStaleTrialCallback() };
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));

        BreakOff(study);

        study.Trials.Should().ContainSingle().Which.State.Should().Be(TrialState.Fail);
    }

    /// <summary>A callback that fails does not replace the cancellation that the caller of the run waits for; the log names the reason.</summary>
    [TestMethod]
    public void ACallbackThatFails_DoesNotHideTheCancellation()
    {
        using var log = new LogCapture();
        var storage = new UnreliableStorage { Callback = (_, _) => throw new InvalidOperationException("the queue is full") };
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));

        BreakOff(study);

        log.Lines.Should().ContainSingle(l => l.EndsWith("the storage's callback for stale trials failed, so nobody may run it again: the queue is full"));
    }

    /// <summary>
    ///     A trial that another worker has given up already, and that its own worker breaks off afterwards, is not handed back a
    ///     second time, and the run still ends with its cancellation.
    /// </summary>
    [TestMethod]
    public void ATrialThatWasGivenUp_IsNotHandedBackAgain()
    {
        using var log = new LogCapture();
        int calls = 0;
        var storage = new UnreliableStorage { Callback = (_, _) => calls++ };
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));

        BreakOff(study, t => storage.SetTrialStateValues(t.TrialId, TrialState.Fail)); // what another worker's FailStaleTrials writes

        calls.Should().Be(0);
        log.Lines.Should().ContainSingle(l => l.EndsWith("This worker was told to stop and has broken it off."));
    }

    /// <summary>Runs one trial whose objective breaks off because the run is told to stop, and checks that the run ends with its cancellation.</summary>
    /// <param name="study">The study.</param>
    /// <param name="before">What the objective does first.</param>
    private static void BreakOff(Study study, Action<Trial>? before = null)
    {
        using var stop = new CancellationTokenSource();
        Action run = () => study.Optimize(t =>
        {
            before?.Invoke(t);
            stop.Cancel();
            t.CancellationToken.ThrowIfCancellationRequested();
            return 0.0;
        }, nTrials: 5, ct: stop.Token);
        run.Should().Throw<OperationCanceledException>().Which.CancellationToken.Should().Be(stop.Token);
    }

    /// <summary>An objective's own failure still ends the run, also when the trial had been given up meanwhile.</summary>
    [TestMethod]
    public void AnObjectivesOwnFailure_StillEndsTheRun()
    {
        var storage = new UnreliableStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(1));
        Action act = () => study.Optimize(t =>
        {
            storage.SetTrialStateValues(t.TrialId, TrialState.Fail);
            throw new InvalidOperationException("a mistake in the objective");
#pragma warning disable CS0162 // the lambda needs a result type
            return 0.0;
#pragma warning restore CS0162
        }, nTrials: 4);
        act.Should().Throw<Exception>();
        study.Trials.Should().ContainSingle();
    }
}
