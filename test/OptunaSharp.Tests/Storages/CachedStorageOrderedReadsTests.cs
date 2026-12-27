using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Distributions;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storages;

/// <summary>
///     Plan 13 (docs/plans/13-rustuna-derived-performance.md), item S10: <see cref="CachedStorage" /> keeps its cached
///     trials in number order as well, so <see cref="CachedStorage.GetAllTrials" /> no longer sorts the cache on every read
///     and <see cref="CachedStorage.GetTrialsPrefixView" /> wraps it instead of copying. The backend here is a fake
///     database: an in-memory store that returns fresh records on every read, as a database does, and can hide trials
///     from a synchronization, as another worker's trial is hidden until a sync sees it.
/// </summary>
[TestClass]
public class CachedStorageOrderedReadsTests
{
    private static readonly StudyDirection[] Minimize = { StudyDirection.Minimize };

    /// <summary>
    ///     Over a history finished out of order and in every state, every read returns the trials the backend holds, in
    ///     number order, with and without each state filter, and with deep copies.
    /// </summary>
    [TestMethod]
    public void GetAllTrials_ReturnsTheBackendsTrialsInNumberOrder_ForEveryFilter()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int studyId = cached.CreateNewStudy(Minimize, "ordered");
        var ids = new List<int>();
        for (int n = 0; n < 30; n++)
        {
            int id = cached.CreateNewTrial(studyId);
            ids.Add(id);
            cached.SetTrialParam(id, "x", n / 30.0, new FloatDistribution(0, 1));
            if (n % 3 == 0)
                _ = cached.GetAllTrials(studyId, deepcopy: false);  // syncs land between the creates
        }
        TrialState[] finals = { TrialState.Complete, TrialState.Pruned, TrialState.Fail, TrialState.Running };
        for (int n = 29; n >= 0; n--)
        {
            TrialState state = finals[n % finals.Length];
            if (state != TrialState.Running)
                cached.SetTrialStateValues(ids[n], state, state == TrialState.Complete ? new[] { (double)n } : null);
        }

        foreach (TrialState[]? states in new[]
                 {
                     null, new[] { TrialState.Complete }, new[] { TrialState.Complete, TrialState.Pruned },
                     new[] { TrialState.Running }, new[] { TrialState.Waiting },
                 })
        {
            foreach (bool deepcopy in new[] { false, true })
            {
                List<FrozenTrial> actual = cached.GetAllTrials(studyId, deepcopy, states);
                List<FrozenTrial> expected = backend.GetAllTrials(studyId, deepcopy: true, states);
                actual.Select(Describe).Should().Equal(expected.Select(Describe),
                    $"states [{(states is null ? "all" : string.Join(",", states))}], deepcopy {deepcopy}");
            }
        }
    }

    /// <summary>
    ///     With the cache contiguous, the view is a zero-copy window holding the very records the uncopied read returns;
    ///     a later synchronization that refreshes an unfinished trial is seen through it, as the view's contract says.
    /// </summary>
    [TestMethod]
    public void TheView_IsZeroCopy_AndSeesARefreshedUnfinishedTrial()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int studyId = cached.CreateNewStudy(Minimize, "view");
        int done = cached.CreateNewTrial(studyId);
        cached.SetTrialStateValues(done, TrialState.Complete, new[] { 1.0 });
        int running = cached.CreateNewTrial(studyId);

        IReadOnlyList<FrozenTrial> view = cached.GetTrialsPrefixView(studyId);
        view.Should().BeOfType<TrialsPrefixView>();
        List<FrozenTrial> list = cached.GetAllTrials(studyId, deepcopy: false);
        view.Should().HaveCount(2);
        view[0].Should().BeSameAs(list[0]);
        view[1].Should().BeSameAs(list[1]);

        // Another worker writes the running trial; the next synchronization brings the fresher record in.
        backend.SetTrialParam(running, "y", 0.5, new FloatDistribution(0, 1));
        _ = cached.GetAllTrials(studyId, deepcopy: false);
        view[1].Params.Should().ContainKey("y");
        view[0].Should().BeSameAs(list[0], "a finished record is never replaced");
    }

    /// <summary>
    ///     A trial number not cached yet (another worker's trial a sync has not seen, while this process cached a later
    ///     one) leaves a gap: reads fall back to sorting the cache and the view to a copied list, both still in number
    ///     order; once a sync brings the missing trial in, the view is zero-copy again and holds every trial.
    /// </summary>
    [TestMethod]
    public void AGap_FallsBackToTheSortedCopy_UntilASyncFillsIt()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int studyId = cached.CreateNewStudy(Minimize, "gap");
        cached.CreateNewTrial(studyId);  // number 0
        cached.CreateNewTrial(studyId);  // number 1
        int other = backend.CreateNewTrial(studyId);  // number 2, another worker's, not seen yet
        backend.Hidden.Add(other);
        cached.CreateNewTrial(studyId);  // number 3, cached locally beside a gap at 2

        cached.GetAllTrials(studyId, deepcopy: false).Select(t => t.Number).Should().Equal(0, 1, 3);
        IReadOnlyList<FrozenTrial> fallback = cached.GetTrialsPrefixView(studyId);
        fallback.Should().NotBeOfType<TrialsPrefixView>();
        fallback.Select(t => t.Number).Should().Equal(0, 1, 3);

        backend.Hidden.Remove(other);
        IReadOnlyList<FrozenTrial> view = cached.GetTrialsPrefixView(studyId);
        view.Should().BeOfType<TrialsPrefixView>();
        view.Select(t => t.Number).Should().Equal(0, 1, 2, 3);
        cached.GetAllTrials(studyId, deepcopy: false).Select(t => t.Number).Should().Equal(0, 1, 2, 3);
    }

    /// <summary>
    ///     Seeded studies must give identical parameter and objective bits through the ordered cache
    ///     and the in-memory storage, across both prefix views and per-trial cached lists.
    /// </summary>
    /// <param name="samplerName">Sampler and mode under test.</param>
    [TestMethod]
    [DataRow("nsga2")]
    [DataRow("cmaes")]
    [DataRow("tpe")]
    [DataRow("tpe-multivariate")]
    public void SeededStudies_OnTheCachedStorage_MatchTheInMemoryRun(string samplerName)
    {
        string Run(BaseStorage storage)
        {
            BaseSampler sampler = samplerName switch
            {
                "nsga2" => new NSGAIISampler(populationSize: 10, seed: 7),
                "cmaes" => new CmaEsSampler(seed: 7),
                "tpe" => new TPESampler(seed: 7),
                "tpe-multivariate" => new TPESampler(seed: 7, multivariate: true),
                _ => throw new ArgumentOutOfRangeException(nameof(samplerName)),
            };
            Study study = samplerName == "nsga2"
                ? Optuna.CreateStudy(storage: storage, sampler: sampler,
                    directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize })
                : Optuna.CreateStudy(storage: storage, sampler: sampler);
            if (samplerName == "nsga2")
                study.Optimize(t => new[] { t.SuggestFloat("x", -2, 2), 1 - t.SuggestFloat("y", -2, 2) }, nTrials: 120);
            else
                study.Optimize(t => Math.Pow(t.SuggestFloat("x", -2, 2), 2) + Math.Pow(t.SuggestFloat("y", -2, 2), 2), nTrials: 120);
            return string.Join("\n", study.Trials.Select(Describe));
        }

        Run(new CachedStorage(new FakeDatabase())).Should().Be(Run(new InMemoryStorage()));
    }

    /// <summary>A record's number, state, parameters (with value bits) and objective values, as one line.</summary>
    /// <param name="trial">The record.</param>
    /// <returns>The description.</returns>
    private static string Describe(FrozenTrial trial)
        => $"{trial.Number}|{trial.State}|" +
           string.Join(",", trial.Params.Select(kv => $"{kv.Key}={(kv.Value is double d ? BitConverter.DoubleToInt64Bits(d) : kv.Value)}")) +
           "|" + string.Join(",", (trial.Values ?? (IReadOnlyList<double>)Array.Empty<double>()).Select(BitConverter.DoubleToInt64Bits));

    [TestMethod]
    public void LateCreateReply_CannotReplaceAFinishedTrial()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = cached.CreateNewStudy(Minimize);
        double value = Math.BitIncrement(1.0);
        int id = DelayReply(pause =>
        {
            backend.AfterTrialCreated = pause;
            return cached.CreateNewTrial(study);
        }, () =>
        {
            int created = backend.GetTrialIdFromStudyIdTrialNumber(study, 0);
            backend.SetTrialStateValues(created, TrialState.Complete, new[] { value });
            Assert.AreEqual(TrialState.Complete, cached.GetAllTrials(study).Single().State);
        });
        var trial = cached.GetTrialsPrefixView(study).Single();
        Assert.AreEqual(TrialState.Complete, trial.State);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(trial.Value!.Value));
        Assert.AreEqual(id, trial.TrialId);
    }

    [TestMethod]
    public void LateStudyReply_KeepsTheTrialsAlreadyReadByAnotherWorker()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int trial = -1;
        int study = DelayReply(pause =>
        {
            backend.AfterStudyCreated = pause;
            return cached.CreateNewStudy(Minimize, "shared");
        }, () =>
        {
            int existing = backend.GetStudyIdFromName("shared");
            trial = cached.CreateNewTrial(existing);
            backend.SetTrialStateValues(trial, TrialState.Complete, new[] { 0.5 });
            Assert.AreEqual(trial, cached.GetAllTrials(existing).Single().TrialId);
        });
        Assert.AreEqual(trial, cached.GetTrialIdFromStudyIdTrialNumber(study, 0));
        Assert.AreEqual(0.5, cached.GetTrial(trial).Value);
    }

    [TestMethod]
    [DataRow("name")]
    [DataRow("directions")]
    [DataRow("trial")]
    public void ReplyFromBeforeDelete_CannotRestoreCachedData(string operation)
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = backend.CreateNewStudy(Minimize, "deleted");
        int id = DelayReply(pause =>
        {
            if (operation == "trial")
            {
                backend.AfterTrialCreated = pause;
                return cached.CreateNewTrial(study, FrozenTrial.CreateTrial(value: 1.25));
            }
            if (operation == "name")
            {
                backend.AfterName = pause;
                _ = cached.GetStudyNameFromId(study);
            }
            else
            {
                backend.AfterDirections = pause;
                _ = cached.GetStudyDirections(study);
            }
            return -1;
        }, () => cached.DeleteStudy(study));

        Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetStudyNameFromId(study));
        Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetStudyDirections(study));
        if (id >= 0)
        {
            Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetTrial(id));
            Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetTrialIdFromStudyIdTrialNumber(study, 0));
        }
    }

    [TestMethod]
    public void ReadDuringDelete_CannotKeepTheDeletedStudyAlive()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = cached.CreateNewStudy(Minimize, "during-delete");
        DelayReply(pause =>
        {
            backend.BeforeDelete = pause;
            cached.DeleteStudy(study);
            return 0;
        }, () => Assert.AreEqual("during-delete", cached.GetStudyNameFromId(study)));

        Assert.ThrowsExactly<NumSharp.KeyError>(() => cached.GetStudyNameFromId(study));
    }

    [TestMethod]
    public void AHiddenEarlierTrial_IsFetchedAfterALaterTrialFinishes()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = cached.CreateNewStudy(Minimize);
        int earlier = backend.CreateNewTrial(study);
        backend.Hidden.Add(earlier);
        int later = backend.CreateNewTrial(study);
        backend.SetTrialStateValues(later, TrialState.Complete, new[] { 9.0 });
        Assert.AreEqual(later, cached.GetAllTrials(study).Single().TrialId);

        backend.Hidden.Remove(earlier);
        double value = Math.BitDecrement(0.5);
        backend.SetTrialStateValues(earlier, TrialState.Complete, new[] { value });
        var all = cached.GetTrialsPrefixView(study);
        CollectionAssert.AreEqual(new[] { earlier, later }, all.Select(t => t.TrialId).ToArray());
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(all[0].Value!.Value));
    }

    [TestMethod]
    public void LocallyCreatedTrial_NotYetVisibleToTheReader_StillRefreshes()
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = cached.CreateNewStudy(Minimize);
        int first = cached.CreateNewTrial(study);
        backend.Hidden.Add(first);
        int second = backend.CreateNewTrial(study, FrozenTrial.CreateTrial(value: 9.0));
        Assert.AreEqual(second, cached.GetAllTrials(study).Last().TrialId);
        backend.Hidden.Remove(first);
        backend.SetTrialStateValues(first, TrialState.Complete, new[] { 1.0 });
        Assert.AreEqual(TrialState.Complete, cached.GetAllTrials(study).First().State);
    }

    private sealed class PausingFilter(Action pause) : IReadOnlyCollection<TrialState>
    {
        public int Count => 1;
        public IEnumerator<TrialState> GetEnumerator()
        {
            pause();
            yield return TrialState.Running;
        }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    [TestMethod]
    [DataRow("filter")]
    [DataRow("read")]
    [DataRow("known-param")]
    [DataRow("unknown-param")]
    public void BlockedBackendCall_DoesNotStarveAnotherStudy(string operation)
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int slow = cached.CreateNewStudy(Minimize);
        int other = cached.CreateNewStudy(Minimize);
        int trial = operation == "unknown-param" ? backend.CreateNewTrial(slow) : cached.CreateNewTrial(slow);
        int second = cached.CreateNewTrial(other);
        DelayReply(pause =>
        {
            if (operation == "filter")
            {
                _ = cached.GetAllTrials(slow, states: new PausingFilter(pause));
            }
            else if (operation == "read")
            {
                backend.BeforeRead = study => { if (study == slow) pause(); };
                _ = cached.GetAllTrials(slow);
            }
            else
            {
                backend.BeforeParam = pause;
                cached.SetTrialParam(trial, "x", 0.25, new FloatDistribution(0, 1));
            }
            return 0;
        }, () =>
        {
            var read = Task.Factory.StartNew(() => cached.GetAllTrials(other).Single().TrialId,
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(read.Wait(TimeSpan.FromSeconds(3)), "A backend call for another study blocked this read.");
            Assert.AreEqual(second, read.Result);
        });
    }

    [TestMethod]
    [DataRow("read", "create")]
    [DataRow("read", "param")]
    [DataRow("param", "create")]
    [DataRow("param", "param")]
    public void StalledResponse_DoesNotHoldUnrelatedWritesInTheSameStudy(string waiting, string operation)
    {
        var backend = new FakeDatabase();
        var cached = new CachedStorage(backend);
        int study = cached.CreateNewStudy(Minimize);
        int first = cached.CreateNewTrial(study);
        int second = cached.CreateNewTrial(study);
        var distribution = new FloatDistribution(0, 1);
        int created = -1;

        DelayReply(pause =>
        {
            if (waiting == "read")
            {
                backend.BeforeRead = _ => { backend.BeforeRead = null; pause(); };
                cached.GetAllTrials(study);
            }
            else
            {
                backend.BeforeParam = () => { backend.BeforeParam = null; pause(); };
                cached.SetTrialParam(first, "a", 0.125, distribution);
            }
            return 0;
        }, () =>
        {
            var write = Task.Factory.StartNew(() =>
            {
                if (operation == "create")
                    created = cached.CreateNewTrial(study, FrozenTrial.CreateTrial(value: 2.5));
                else
                    cached.SetTrialParam(second, "b", Math.BitIncrement(0.5), distribution);
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(write.Wait(TimeSpan.FromSeconds(2)), "The writer waited for another trial's response.");
        });

        var all = cached.GetAllTrials(study);
        Assert.AreEqual(operation == "create" ? 3 : 2, all.Count);
        if (operation == "create")
        {
            Assert.AreEqual(created, cached.GetTrialIdFromStudyIdTrialNumber(study, 2));
            Assert.AreEqual(2.5, all[2].Value);
        }
        else
            Assert.AreEqual(Math.BitIncrement(0.5), all[1].Params["b"]);
    }

    private static T DelayReply<T>(Func<Action, T> operation, Action meanwhile)
    {
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var limit = TimeSpan.FromSeconds(12);
        var slow = Task.Factory.StartNew(() => operation(() =>
        {
            entered.Set();
            if (!release.Wait(limit))
                throw new TimeoutException("The second worker did not complete.");
        }), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.IsTrue(entered.Wait(limit));
            meanwhile();
        }
        finally
        {
            release.Set();
            Assert.IsTrue(slow.Wait(limit));
        }
        return slow.Result;
    }

    /// <summary>
    ///     A database stand-in for <see cref="CachedStorage" />: an in-memory store whose reads for the cache return
    ///     deep copies, as rows read from a database are new objects, and which can hide trials from a sync.
    /// </summary>
    internal sealed class FakeDatabase : InMemoryStorage, ICachedStorageBackend
    {
        /// <summary>Trial ids a synchronization does not return yet, as another worker's uncommitted trials.</summary>
        internal HashSet<int> Hidden { get; } = new();

        internal Action? BeforeInsert, AfterStudyCreated, AfterTrialCreated, AfterName, AfterDirections, BeforeDelete, BeforeParam;
        internal Action<int>? BeforeRead;

        public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
        {
            int id = base.CreateNewStudy(directions, studyName);
            AfterStudyCreated?.Invoke();
            return id;
        }

        public override string GetStudyNameFromId(int studyId)
        {
            var name = base.GetStudyNameFromId(studyId);
            AfterName?.Invoke();
            return name;
        }

        public override List<StudyDirection> GetStudyDirections(int studyId)
        {
            var directions = base.GetStudyDirections(studyId);
            AfterDirections?.Invoke();
            return directions;
        }

        public override void DeleteStudy(int studyId)
        {
            BeforeDelete?.Invoke();
            base.DeleteStudy(studyId);
        }


        /// <inheritdoc />
        public FrozenTrial CreateNewTrialFull(int studyId, FrozenTrial? templateTrial = null)
        {
            BeforeInsert?.Invoke();
            var trial = GetTrial(CreateNewTrial(studyId, templateTrial)).DeepCopy();
            AfterTrialCreated?.Invoke();
            return trial;
        }

        /// <inheritdoc />
        public void SetTrialParamWithCachedDistribution(
            int trialId, string paramName, double paramValueInternal, BaseDistribution distribution,
            BaseDistribution? cachedDistribution)
        {
            BeforeParam?.Invoke();
            SetTrialParam(trialId, paramName, paramValueInternal, distribution);
        }

        /// <inheritdoc />
        public int GetBestTrialId(int studyId, StudyDirection direction) => GetBestTrial(studyId).TrialId;

        /// <inheritdoc />
        public List<FrozenTrial> GetTrialsPartial(
            int studyId, IReadOnlyCollection<TrialState>? states, IReadOnlyCollection<int> includedTrialIds,
            int trialIdGreaterThan)
        {
            BeforeRead?.Invoke(studyId);
            return GetAllTrials(studyId, deepcopy: true, states)
                .Where(t => !Hidden.Contains(t.TrialId)
                            && (includedTrialIds.Contains(t.TrialId) || t.TrialId > trialIdGreaterThan))
                .ToList();
        }

        /// <inheritdoc />
        public void RecordHeartbeat(int trialId)
        {
        }

        /// <inheritdoc />
        public List<int> GetStaleTrialIds(int studyId) => new();

        /// <inheritdoc />
        public int? GetHeartbeatInterval() => null;

        /// <inheritdoc />
        public Action<Study, FrozenTrial>? GetHeartbeatStaleTrialCallback() => null;
    }
}
