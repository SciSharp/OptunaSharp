using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML;
using OptunaSharp.Integration.LightGbm;

namespace OptunaSharp.Tests.Integration.LightGbm;

[TestClass]
public sealed class BoosterDurabilityTests
{
    [TestMethod]
    [DataRow("*.meta.json")]
    [DataRow("*.model.zip")]
    public void TransientModelRead_ResumesWithoutRetraining(string pattern)
    {
        _store.SaveBooster(Single(17, Model()), FilePath);
        using var busy = _dir.GetFiles(pattern).Single().Open(FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        using var release = new System.Threading.Timer(_ => busy.Dispose(), null, 90, -1);
        var loaded = _store.LoadBooster(FilePath);
        Assert.AreEqual(17, loaded.CurrentIteration);
        Assert.IsNotNull(loaded.Model);
    }

    private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory();
    private readonly MlNetLightGbmTrainer _store = new();
    private string FilePath => Path.Combine(_dir.FullName, "trial");

    [TestCleanup]
    public void Cleanup() => _dir.Delete(true);

    private sealed class Item { public float Score { get; set; } }

    private static ITransformer Model()
    {
        var ml = new MLContext(seed: 7);
        return ml.Transforms.CopyColumns("Label", "Score").Fit(ml.Data.LoadFromEnumerable(new[] { new Item() }));
    }

    private static Booster Single(int rounds, ITransformer? model)
        => new(new Dictionary<string, IReadOnlyDictionary<string, double>>(), rounds, model);

    [TestMethod]
    public void ScoreOnlySave_DoesNotReuseAnOlderModel()
    {
        _store.SaveBooster(Single(17, Model()), FilePath);
        _store.SaveBooster(Single(3, null), FilePath);
        var loaded = _store.LoadBooster(FilePath);
        Assert.AreEqual(3, loaded.CurrentIteration);
        Assert.IsNull(loaded.Model);
    }

    [TestMethod]
    public void InterruptedSave_PreservesPreviousManifestAndModels()
    {
        _store.SaveCvBooster(new CvBooster(new object?[] { Model(), null }, 7), FilePath);
        var manifest = File.ReadAllBytes(FilePath + ".cv.json");
        Assert.ThrowsExactly<ArgumentException>(() =>
            _store.SaveCvBooster(new CvBooster(new object?[] { Model(), new object() }, 8), FilePath));
        CollectionAssert.AreEqual(manifest, File.ReadAllBytes(FilePath + ".cv.json"));
        var cv = _store.LoadCvBooster(FilePath);
        Assert.AreEqual(7, cv.BestIteration);
        Assert.IsNotNull(cv.Boosters[0]);
        Assert.IsNull(cv.Boosters[1]);
        Assert.AreEqual(1, _dir.GetFiles("*.model.zip").Length);
    }

    [TestMethod]
    public void LegacyBooster_WithAndWithoutModel_StillLoads()
    {
        File.WriteAllText(FilePath + ".meta.json", "{\"CurrentIteration\":4,\"BestScore\":{}}");
        Assert.IsNull(_store.LoadBooster(FilePath).Model);
        new MLContext().Model.Save(Model(), null, FilePath + ".model.zip");
        var loaded = _store.LoadBooster(FilePath);
        Assert.AreEqual(4, loaded.CurrentIteration);
        Assert.IsNotNull(loaded.Model);
    }

    [TestMethod]
    public void NullFold_DoesNotReuseAnOlderModel()
    {
        var model = Model();
        _store.SaveCvBooster(new CvBooster(new object?[] { model, model }, 6), FilePath);
        _store.SaveCvBooster(new CvBooster(new object?[] { null, model }, 7), FilePath);
        var cv = _store.LoadCvBooster(FilePath);
        Assert.IsNull(cv.Boosters[0]);
        Assert.IsNotNull(cv.Boosters[1]);
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void MissingRequiredModel_IsNotTreatedAsAnIntentionalStump(bool cv)
    {
        if (cv)
            _store.SaveCvBooster(new CvBooster(new object?[] { null, Model() }, 2), FilePath);
        else
            _store.SaveBooster(Single(9, Model()), FilePath);
        _dir.GetFiles("*.model.zip").Single().Delete();
        Assert.IsFalse(_store.BoosterExists(FilePath));
        if (cv)
            Assert.Throws<IOException>(() => _store.LoadCvBooster(FilePath));
        else
            Assert.Throws<IOException>(() => _store.LoadBooster(FilePath));
    }
}
