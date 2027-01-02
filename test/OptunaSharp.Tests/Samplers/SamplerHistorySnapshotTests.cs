using System;
using System.Collections.Generic;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Samplers;

[TestClass]
public class SamplerHistorySnapshotTests
{
    // An exact-type check in Study keeps derived storage implementations on
    // their existing GetAllTrials path. Use that path as the copying reference.
    private sealed class CopyingStorage : InMemoryStorage { }

    [TestMethod]
    public void FinishedPrefix_StaysFixedWhileTheTailMirrorsTrialWrites()
    {
        var storage = new InMemoryStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(seed: 17));
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 12);
        var trial = study.Ask();
        var all = study.GetSamplerHistory();
        var finished = study.GetTrialsCachedReadOnly(new[] { TrialState.Complete });
        Assert.AreEqual(12, finished.Count);
        Assert.AreEqual(13, all.Count);
        for (int i = 0; i < finished.Count; i++) Assert.AreSame(finished[i], all[i]);

        var running = all[^1];
        double x = trial.SuggestFloat("x", 0, 1);
        Assert.IsFalse(running.Params.ContainsKey("x"));
        Assert.AreEqual(x, (double)all[^1].Params["x"]!);
        var list = study.GetTrialsInternal(deepcopy: false, useCache: true);
        trial.SetUserAttr("after", 1L);
        Assert.AreSame(finished, study.GetTrialsCachedReadOnly(new[] { TrialState.Complete }));
        Assert.AreEqual(1L, list[^1].UserAttrs["after"]);
        study.Tell(trial, x);
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 40);
        Assert.AreEqual(12, finished.Count);
        Assert.AreEqual(13, all.Count);
        Assert.AreEqual(TrialState.Running, all[^1].State);
        Assert.AreEqual(53, study.GetSamplerHistory().Count);
    }

    [TestMethod]
    public void PendingTrialAndLaterCompletions_KeepTheOriginalPerAskSnapshot()
    {
        var storage = new InMemoryStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(seed: 11));
        int pending = storage.CreateNewTrial(study.StudyId);
        int later = storage.CreateNewTrial(study.StudyId);
        storage.SetTrialStateValues(later, TrialState.Complete, new[] { 2.0 });
        var current = study.Ask();
        var all = study.GetSamplerHistory();
        storage.SetTrialStateValues(pending, TrialState.Complete, new[] { 1.0 });
        storage.CreateNewTrial(study.StudyId);
        Assert.AreEqual(3, all.Count);
        Assert.AreEqual(TrialState.Running, all[0].State);
        var completed = study.GetTrialsCachedReadOnly(new[] { TrialState.Complete });
        Assert.AreEqual(1, completed.Count);
        Assert.AreEqual(later, completed[0].TrialId);
        study.Tell(current, 3.0);
        Assert.AreEqual(3, study.GetTrialsCachedReadOnly(new[] { TrialState.Complete }).Count);
    }

    [TestMethod]
    public void Moead_PreservesEverySuggestionWhenACompletionArrivesLate()
    {
        static long[] Run(InMemoryStorage storage)
        {
            var study = Optuna.CreateStudy(storage: storage, sampler: new MoeaDSampler(populationSize: 10, nNeighbors: 5, seed: 13),
                directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize });
            var bits = new List<long>();
            Trial? pending = null;
            for (int i = 0; i < 65; i++)
            {
                var trial = study.Ask();
                double x = trial.SuggestFloat("x", 0, 1);
                double y = trial.SuggestFloat("y", 0, 1);
                bits.Add(BitConverter.DoubleToInt64Bits(x));
                bits.Add(BitConverter.DoubleToInt64Bits(y));
                if (i == 22) pending = trial;
                else study.Tell(trial, new[] { x + y, 2 - x - y });
                if (i == 26) study.Tell(pending!, new[] { 0.5, 1.5 });
            }
            return bits.ToArray();
        }
        CollectionAssert.AreEqual(Run(new CopyingStorage()), Run(new InMemoryStorage()));
    }
}
