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

        /// <summary>No callback.</summary>
        /// <returns><c>null</c>.</returns>
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => null;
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
