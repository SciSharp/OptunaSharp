using System;
using System.Linq;
using System.Threading.Tasks;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Storages;

[TestClass]
public sealed class DeferredTrialMapTests
{
    // Finish without Study.Tell's deep copy. The next Ask can reuse a full
    // layout that no reader has expanded, even when logging is enabled.
    private static (Study Study, InMemoryStorage Storage, string[] Keys) Warm(int width)
    {
        var storage = new InMemoryStorage();
        var study = Optuna.CreateStudy(storage: storage, sampler: new RandomSampler(71));
        var keys = Enumerable.Range(0, width).Select(i => $"field{i}").ToArray();
        for (int n = 0; n < 2; n++)
        {
            var trial = study.Ask();
            Draw(trial, keys);
            Assert.IsTrue(storage.SetTrialStateValues(trial.TrialId, TrialState.Complete, new[] { (double)n }));
        }
        return (study, storage, keys);
    }

    private static long[] Draw(Trial trial, string[] keys) =>
        keys.Select(k => BitConverter.DoubleToInt64Bits(trial.SuggestFloat(k, -2, 2))).ToArray();

    private static (FrozenTrial Active, FrozenTrial Running, FrozenTrial Finished) Versions(int width)
    {
        var (study, storage, keys) = Warm(width);
        var trial = study.Ask();
        Draw(trial, keys);
        var running = storage.GetTrial(trial.TrialId);
        Assert.IsTrue(storage.SetTrialStateValues(trial.TrialId, TrialState.Complete, new[] { 0.0 }));
        return (trial.CachedFrozenTrial, running, storage.GetTrial(trial.TrialId));
    }

    [TestMethod]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(12)]
    public void ReplacingFinishedTrialMaps_PreservesOriginalMapsOnRunningTrial(int width)
    {
        var (active, running, finished) = Versions(width);
        var parameters = finished.ParamsDict;
        var distributions = finished.DistributionsDict;
        var users = finished.UserAttrsDict;
        var system = finished.SystemAttrsDict;
        var steps = finished.IntermediateValues;
        users["note"] = "original";
        system["tag"] = 3L;
        steps[1] = 0.5;
        finished.ParamsDict = new();
        finished.DistributionsDict = new();
        finished.UserAttrsDict = new();
        finished.SystemAttrsDict = new();
        finished.IntermediateValues = new();

        Assert.AreSame(parameters, running.ParamsDict);
        Assert.AreSame(distributions, running.DistributionsDict);
        Assert.AreSame(users, running.UserAttrsDict);
        Assert.AreSame(system, running.SystemAttrsDict);
        Assert.AreSame(steps, running.IntermediateValues);
        Assert.AreEqual(width, running.Params.Count);
        Assert.AreEqual("original", running.UserAttrs["note"]);
        Assert.AreEqual(3L, running.SystemAttrs["tag"]);
        Assert.AreEqual(0.5, running.IntermediateValues[1]);
        Assert.AreEqual(0, finished.Params.Count);
        Assert.AreEqual(0, active.UserAttrs.Count);
        Assert.AreEqual(0, active.SystemAttrs.Count);
        Assert.AreEqual(0, active.IntermediateValues.Count);
    }

    [TestMethod]
    [DataRow(3)]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(6)]
    [DataRow(12)]
    public void ConcurrentFirstReads_PublishOneMapPerGroupAcrossStoredVersions(int width)
    {
        var (active, running, finished) = Versions(width);
        var seen = new object[96][];
        Parallel.For(0, seen.Length, i =>
        {
            var record = i % 2 == 0 ? running : finished;
            object first = (i % 5) switch
            {
                0 => record.Params,
                1 => record.Distributions,
                2 => record.UserAttrs,
                3 => record.SystemAttrs,
                _ => record.IntermediateValues
            };
            seen[i] = new object[] { record.ParamsDict, record.DistributionsDict, record.UserAttrsDict,
                record.SystemAttrsDict, record.IntermediateValues, first };
        });
        object[] maps = { finished.Params, finished.Distributions, finished.UserAttrs, finished.SystemAttrs,
            finished.IntermediateValues };
        for (int i = 0; i < seen.Length; i++)
        {
            Assert.AreSame(maps[i % 5], seen[i][5]);
            for (int j = 0; j < maps.Length; j++)
                Assert.AreSame(maps[j], seen[i][j]);
        }
        Assert.AreEqual(width, finished.Params.Count);
        foreach (var key in finished.Params.Keys)
            Assert.AreSame(active.Params[key], finished.Params[key]);
        Assert.AreNotSame(active.Params, finished.Params);
    }
}
