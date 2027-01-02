using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AwesomeAssertions;
using OptunaSharp.Integration.LightGbm;
using OptunaSharp.Logging;

namespace OptunaSharp.Tests.Integration.LightGbm;

/// <summary>
///     The default trainer against Python's LightGBM of the same version: which parameters really reach the native library, and
///     what the user hears about the others (production review 2026-12-25: ML-3, ML-4, ML-5). ML.NET brings LightGBM 4.6.0
///     along, so with the same data, parameters and seed both sides grow the same trees, and the scores differ only by the
///     float32 of ML.NET's predictions.
/// </summary>
/// <remarks>
///     The oracle is <c>oracle/lightgbm_adapter.json</c>, written by <c>oracle/gen_lightgbm_adapter_oracle.py</c>. When an update
///     of <c>Microsoft.ML.LightGbm</c> brings another LightGBM, generate it again with that version.
/// </remarks>
[TestClass]
public class LightGbmAdapterParityTests
{
    private static readonly JsonElement Oracle = JsonDocument.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "oracle", "lightgbm_adapter.json"))).RootElement;

    private static readonly int Rows = Oracle.GetProperty("rows").GetInt32();
    private static readonly int Valid = Oracle.GetProperty("valid").GetInt32();
    private static readonly int Columns = Oracle.GetProperty("columns").GetInt32();

    /// <summary>Collects the library's warnings for the length of a test.</summary>
    private sealed class Warnings : ILogHandler, IDisposable
    {
        private readonly ConcurrentQueue<string> _lines = new();

        /// <summary>Starts to listen.</summary>
        public Warnings() => OptunaLogging.AddHandler(this);

        /// <summary>The warnings so far, in order.</summary>
        public string[] Lines => _lines.ToArray();

        /// <summary>Keeps a record that is a warning or worse.</summary>
        /// <param name="record">The record.</param>
        public void Emit(in LogRecord record)
        {
            if (record.Level >= LogLevel.Warning)
                _lines.Enqueue(record.Message);
        }

        /// <summary>Stops listening.</summary>
        public void Dispose() => OptunaLogging.RemoveHandler(this);
    }

    /// <summary>The names of the oracle's cases, one test each.</summary>
    /// <returns>The names.</returns>
    public static IEnumerable<object[]> Cases()
        => Oracle.GetProperty("cases").EnumerateArray().Select(c => new object[] { c.GetProperty("name").GetString()! });

    // The generator of the oracle's script, number for number.
    private static double[] Numbers(int count, long state)
    {
        var numbers = new double[count];
        for (int i = 0; i < count; i++)
        {
            state = (state * 1103515245 + 12345) % 2147483648;
            numbers[i] = state / 2147483648.0;
        }
        return numbers;
    }

    private static (Dataset Train, Dataset Valid) Data(string kind)
    {
        int n = Rows + Valid;
        double[] u = Numbers(n * (Columns + 1), 7);
        var x = new float[n][];
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = Enumerable.Range(0, Columns).Select(j => (float)u[i * (Columns + 1) + j]).ToArray();
            double signal = 3.0 * x[i][0] - 2.0 * x[i][1] * x[i][2] + 0.5 * u[i * (Columns + 1) + Columns];
            y[i] = kind switch
            {
                "regression" => signal,
                "binary" => signal > 1.9 ? 1 : 0,
                "signs" => signal > 1.9 ? 1 : -1,
                _ => signal < 0.7 ? 0 : signal < 1.5 ? 1 : signal < 2.2 ? 2 : 3,
            };
        }
        int[]? Groups(int rows) => kind == "ranking" ? Enumerable.Repeat(20, rows / 20).ToArray() : null;
        return (new Dataset(x[..Rows], y[..Rows], group: Groups(Rows)), new Dataset(x[Rows..], y[Rows..], group: Groups(Valid)));
    }

    private static object? Value(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.String => e.GetString(),
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.Array => e.EnumerateArray().Select(Value).ToList(),
        _ => e.TryGetInt64(out long i) ? i : e.GetDouble(),
    };

    /// <summary>
    ///     Each parameter that the trainer accepts has the effect that it has in Python's LightGBM, under any of its names, and
    ///     what is not given has LightGBM's default. The score and the number of rounds are Python's, and nothing is warned
    ///     about.
    /// </summary>
    /// <param name="name">The case in the oracle.</param>
    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Parameters_HaveTheEffectTheyHaveInPython(string name)
    {
        JsonElement one = Oracle.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);
        string metric = one.GetProperty("metric").GetString()!;
        var @params = one.GetProperty("params").EnumerateObject().ToDictionary(p => p.Name, p => Value(p.Value));
        @params["metric"] = metric;
        var (train, valid) = Data(one.GetProperty("kind").GetString()!);

        using var warnings = new Warnings();
        Booster booster = new MlNetLightGbmTrainer().Train(
            new TrainRequest(@params, train, new[] { valid }, new[] { "valid_0" }, one.GetProperty("rounds").GetInt32()));

        string key = metric == "ndcg" ? "ndcg@5" : metric;
        booster.BestScore["valid_0"][key].Should().BeApproximately(one.GetProperty("score").GetDouble(), 2e-6);
        booster.CurrentIteration.Should().Be(one.GetProperty("kept").GetInt32());
        warnings.Lines.Where(line => !line.StartsWith("Found `num_iterations`", StringComparison.Ordinal)).Should().BeEmpty();
    }

    // One fit with a trainer of its own or a given one, and what was warned about.
    private static (Booster Booster, string[] Warnings) Fit(
        Dictionary<string, object?> @params, string kind = "regression", MlNetLightGbmTrainer? trainer = null, Dataset? train = null)
    {
        var (own, valid) = Data(kind);
        using var warnings = new Warnings();
        Booster booster = (trainer ?? new MlNetLightGbmTrainer()).Train(
            new TrainRequest(@params, train ?? own, new[] { valid }, new[] { "valid_0" }, 5));
        return (booster, warnings.Lines);
    }

    /// <summary>
    ///     A parameter that ML.NET has no option for, or that nobody knows, is named in a warning (ML-4). It had no effect and
    ///     came back among the best parameters as if it had. One trainer says it once, however many models a tuner fits with it.
    /// </summary>
    [TestMethod]
    public void AParameterWithoutEffect_IsNamedOnce()
    {
        var @params = new Dictionary<string, object?>
        {
            ["objective"] = "regression", ["metric"] = "l2", ["verbosity"] = -1L, ["feature_pre_filter"] = false,
            ["monotone_constraints"] = new List<object?> { 1L, 0L, 0L, 0L, 0L }, ["no_such_parameter"] = 1L, ["extra_trees"] = null,
        };
        var trainer = new MlNetLightGbmTrainer();

        string[] first = Fit(@params, trainer: trainer).Warnings;
        first.Should().HaveCount(2).And.OnlyContain(line => line.Contains("has no effect"));
        first.Should().Contain(line => line.Contains("`monotone_constraints`")).And.Contain(line => line.Contains("`no_such_parameter`"));

        Fit(@params, trainer: trainer).Warnings.Should().BeEmpty("this trainer has said it");
        Fit(@params).Warnings.Should().HaveCount(2, "another one has not");
    }

    /// <summary>What is trained in another way than asked for is said, too, and the fit goes on.</summary>
    /// <param name="kind">The data.</param>
    /// <param name="name">The parameter that cannot be had as given.</param>
    /// <param name="value">Its value.</param>
    /// <param name="objective">The objective.</param>
    /// <param name="says">What the warning contains.</param>
    [TestMethod]
    [DataRow("regression", "metric", "l2", "quantile", "`quantile` is trained as L2 regression")]
    [DataRow("ranking", "metric", "ndcg", "rank_xendcg", "`rank_xendcg` is trained as `lambdarank`")]
    [DataRow("regression", "boosting", "rf", "regression", "`boosting` = `rf` is not available")]
    [DataRow("classes", "scale_pos_weight", 3.0, "multiclassova", "`scale_pos_weight` has no effect with a multiclass objective")]
    [DataRow("regression", "num_boost_round", 3L, "regression", "Found `num_iterations` or one of its aliases in params")]
    public void ASubstitute_IsAnnounced(string kind, string name, object value, string objective, string says)
    {
        var (booster, warnings) = Fit(new() { ["objective"] = objective, [name] = value }, kind);
        warnings.Should().ContainSingle().Which.Should().Contain(says);
        booster.Model.Should().NotBeNull();
        booster.CurrentIteration.Should().Be(name == "num_boost_round" ? 3 : 5);
    }

    /// <summary>Early stopping where ML.NET cannot do it: every round is trained, and one line says why.</summary>
    [TestMethod]
    public void EarlyStoppingThatCannotWork_IsAnnounced()
    {
        Fit(new() { ["objective"] = "regression", ["metric"] = "mape", ["early_stopping_round"] = 1L }).Warnings
            .Should().ContainSingle().Which.Should().Contain("cannot watch the metric `mape`");
        Fit(new() { ["objective"] = "regression", ["boosting"] = "dart", ["early_stopping_round"] = 1L }).Warnings
            .Should().ContainSingle().Which.Should().Contain("not available in dart mode");
        Fit(new() { ["objective"] = "regression", ["early_stopping_round"] = 0L }).Warnings.Should().BeEmpty("0 means off");

        using var warnings = new Warnings();
        new MlNetLightGbmTrainer().Cv(new CvRequest(new Dictionary<string, object?>
        {
            ["objective"] = "regression", ["early_stopping_round"] = 1L,
        }, Data("regression").Train, 5, nFold: 2, stratified: false, shuffle: true, seed: 0, returnCvBooster: false));
        warnings.Lines.Should().ContainSingle().Which.Should().Contain("trains each fold on its own");
    }

    /// <summary>
    ///     Labels that LightGBM counts as a single class give a perfect error of 0 and a model that has learned nothing (ML-5).
    ///     It says "Contains only one class" then, and so does the trainer. Weights, which it does not use, are mentioned as well.
    /// </summary>
    [TestMethod]
    public void OneClassAndWeights_AreAnnounced()
    {
        Dataset binary = Data("binary").Train;
        double[] oneAndTwo = Array.ConvertAll(binary.Label!, label => label + 1);
        var @params = new Dictionary<string, object?> { ["objective"] = "binary" };

        Fit(@params, "binary", train: new Dataset(binary.Data, oneAndTwo)).Warnings
            .Should().ContainSingle().Which.Should().Contain("only one class").And.Contain("all of them are positive");
        Fit(@params, "binary", train: new Dataset(binary.Data)).Warnings
            .Should().ContainSingle().Which.Should().Contain("all of them are negative");
        Fit(@params, "binary", train: new Dataset(binary.Data, binary.Label, weight: binary.Label)).Warnings
            .Should().ContainSingle().Which.Should().Contain("weights have no effect");
    }

    /// <summary>
    ///     The same data and parameters give the same model above 65,536 rows as well (ML-3). From there on ML.NET makes the bins
    ///     from a random sample of the rows, drawn with a generator that no parameter had seeded, so a nightly job chose other
    ///     hyperparameters every time.
    /// </summary>
    /// <param name="seed">The seed, or null: native LightGBM repeats itself without one, too.</param>
    [TestMethod]
    [DataRow(7L)]
    [DataRow(null)]
    public void ManyRows_GiveTheSameModelTwice(long? seed)
    {
        const int rows = 70_000;
        double[] u = Numbers(rows * 3, 5);
        var x = Enumerable.Range(0, rows).Select(i => new[] { (float)u[3 * i], (float)u[3 * i + 1] }).ToArray();
        var data = new Dataset(x, Enumerable.Range(0, rows).Select(i => 3 * u[3 * i] - 2 * u[3 * i + 1] + 0.3 * u[3 * i + 2]).ToArray());
        var @params = new Dictionary<string, object?> { ["objective"] = "regression", ["seed"] = seed };

        double Score() => new MlNetLightGbmTrainer().Train(
            new TrainRequest(@params, data, new[] { data }, new[] { "all" }, 8)).BestScore["all"]["l2"];
        double first = Score();
        Score().Should().Be(first);
    }

    /// <summary>LightGBM's order when one option is given under several names: the main name, the shortest, the alphabet.</summary>
    [TestMethod]
    public void SeveralNamesForOneOption_FollowLightGbmsOrder()
    {
        Dictionary<string, object?> Resolve(params (string Name, object? Value)[] given)
        {
            var resolved = LightGbmParameterNames.Resolve(given.ToDictionary(g => g.Name, g => g.Value), out var unread);
            unread.Should().BeEmpty();
            return resolved;
        }

        Resolve(("random_state", 1L), ("seed", 2L), ("random_seed", 3L)).Should().Equal(new Dictionary<string, object?> { ["seed"] = 2L });
        Resolve(("random_state", 1L), ("random_seed", 3L)).Should().Equal(new Dictionary<string, object?> { ["seed"] = 3L });
        Resolve(("sub_row", 0.1), ("bagging", 0.2)).Should().Equal(new Dictionary<string, object?> { ["bagging_fraction"] = 0.2 });
        Resolve(("seed", null), ("random_state", 1L)).Should().Equal(new Dictionary<string, object?> { ["seed"] = 1L });
        Resolve(("ndcg_at", 3L), ("eval_at", 5L)).Should().HaveCount(2, "the tuner looks each of them up under its own name");
    }
}
