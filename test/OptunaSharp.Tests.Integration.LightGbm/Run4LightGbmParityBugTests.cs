using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using AwesomeAssertions;
using NumSharp;
using OptunaSharp.Integration.LightGbm;

namespace OptunaSharp.Tests.Integration.LightGbm;

/// <summary>
///     Parity bugs in the LightGBM tuner's metric handling found by QA run 4 (2026-12-11,
///     <c>docs/qa/QA_RUN4_2026-12-11.md</c>). The expected values are optuna-integration 5.0.0's (the vendored
///     <c>refs/optuna-integration</c>, identical to the installed 5.1.0.dev for this module), observed with
///     <c>lightgbm.train</c> / <c>lightgbm.cv</c> monkeypatched to a recording fake. QA-99 and QA-100 were fixed on
///     2026-12-12; the tests stay as regression guards.
/// </summary>
/// <remarks>
///     The tuner never needs a real LightGBM here: <see cref="RecordingTrainer" /> answers every validation name and
///     metric key with one score and remembers which key the tuner asked for, which is exactly the observable that
///     differs (a real LightGBM booster only has the key LightGBM itself wrote, so the port's different key is a
///     <c>KeyNotFoundException</c> against it).
/// </remarks>
[TestClass]
public class Run4LightGbmParityBugTests
{
    /// <summary>
    ///     QA-99 (fixed 2026-12-12): when a study is passed whose direction disagrees with the metric, optuna-integration
    ///     raises <c>ValueError(f"Study direction is inconsistent with the metric {metric_name}. ...")</c>, where
    ///     <c>metric_name</c> is the raw <c>params["metric"]</c>, so a list prints as its Python <c>str</c>
    ///     (<c>['auc', 'binary_logloss']</c>, after alias canonicalization <c>['l2', 'l2']</c>). The port's
    ///     <c>LightGbmBaseTuner.MetricName()</c> used <c>ToString()</c>, so the message named the .NET type:
    ///     <c>... the metric System.Collections.Generic.List`1[System.Object]. Please set 'minimize' as the direction.</c>
    ///     It now prints <c>PythonRepr.Str</c> of the value.
    /// </summary>
    /// <remarks>
    ///     A list metric never counts as "higher is better" in either implementation (the membership test is against
    ///     strings), so a maximize study is the inconsistent one and Optuna asks for <c>'minimize'</c>. The same class as
    ///     QA-76 (fixed 2026-11-12 at the pruning-callback and alias-warning messages); this site was not covered.
    /// </remarks>
    /// <param name="cv"><see langword="true" /> for <see cref="LightGBMTunerCV" />, else <see cref="LightGBMTuner" />.</param>
    /// <param name="first">The first metric of the list.</param>
    /// <param name="second">The second metric of the list.</param>
    /// <param name="pythonMetric">How optuna-integration prints the metric after its alias handling.</param>
    [TestMethod]
    [DataRow(false, "auc", "binary_logloss", "['auc', 'binary_logloss']", DisplayName = "LightGBMTuner, list metric")]
    [DataRow(false, "l2", "mse", "['l2', 'l2']", DisplayName = "LightGBMTuner, aliased list metric")]
    [DataRow(true, "auc", "binary_logloss", "['auc', 'binary_logloss']", DisplayName = "LightGBMTunerCV, list metric")]
    public void ListMetric_DirectionMismatch_NamesTheMetricInPythonRepr(bool cv, string first, string second, string pythonMetric)
    {
        var p = new Dictionary<string, object?>
        {
            ["objective"] = "binary",
            ["metric"] = new List<object?> { first, second },
        };
        var study = Optuna.CreateStudy(direction: StudyDirection.Maximize);

        Action create = cv
            ? () => _ = new LightGBMTunerCV(p, Data(), study: study, trainer: new RecordingTrainer())
            : () => _ = new LightGBMTuner(p, Data(), new[] { Data() }, study: study, trainer: new RecordingTrainer());

        // Exact and case-sensitive: WithMessage is a case-insensitive wildcard match, looser than a verbatim message needs.
        create.Should().Throw<ValueError>().Which.Message.Should().Be(
            $"Study direction is inconsistent with the metric {pythonMetric}. Please set 'minimize' as the direction.");
    }

    /// <summary>
    ///     QA-99 (fixed 2026-12-12), the <c>eval_at</c> half: <c>_metric_with_eval_at</c> rejects an <c>eval_at</c> that is
    ///     neither an int nor a list/tuple with <c>ValueError(f"... '{eval_at}' is specified.")</c>, Python's <c>str</c> of
    ///     the value, which never depends on a locale. The port interpolated the boxed value, so under a culture with a
    ///     decimal comma a float read <c>'2,5'</c> instead of <c>'2.5'</c>. A dict never reached the message at all: the
    ///     port treated any enumerable as the list case and handed its first <c>KeyValuePair</c> to
    ///     <c>Convert.ToInt64</c>, which threw <c>InvalidCastException</c> ("Unable to cast object of type
    ///     'System.Collections.Generic.KeyValuePair`2[...]' to type 'System.IConvertible'."), where Optuna raises the
    ///     <c>ValueError</c> naming <c>'{'a': 1}'</c>. A dictionary is now excluded from the sequence case and the message
    ///     prints <c>PythonRepr.Str</c> of the value.
    /// </summary>
    /// <remarks>
    ///     All three observed against optuna-integration over a recording <c>lgb.train</c> (the float and the dict on
    ///     2026-12-11, NaN on 2026-12-12, whose Python <c>str</c> is <c>nan</c>). Each stops the run at its first trial.
    /// </remarks>
    /// <param name="kind"><c>"float"</c> for <c>eval_at: 2.5</c>, <c>"nan"</c> for NaN, <c>"dict"</c> for <c>eval_at: {"a": 1}</c>.</param>
    /// <param name="pythonText">How Optuna prints the value inside the message.</param>
    [TestMethod]
    [DataRow("float", "2.5", DisplayName = "eval_at: 2.5 under de-DE")]
    [DataRow("nan", "nan", DisplayName = "eval_at: NaN under de-DE")]
    [DataRow("dict", "{'a': 1}", DisplayName = "eval_at: {'a': 1}")]
    public void EvalAtOfTheWrongType_RaisesValueErrorWithPythonsStr(string kind, string pythonText)
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            // de-DE writes 2.5 as "2,5" and NaN as "NaN"; the message must stay Python's '2.5' / 'nan' whatever the culture.
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            object evalAt = kind switch
            {
                "float" => 2.5,
                "nan" => double.NaN,
                _ => new OptunaSharp.Collections.OrderedDict<string, object?> { ["a"] = 1L },
            };
            var p = new Dictionary<string, object?> { ["objective"] = "lambdarank", ["metric"] = "map", ["eval_at"] = evalAt };
            var tuner = new LightGBMTuner(p, Data(), new[] { Data() }, trainer: new RecordingTrainer());

            Action run = () => tuner.TuneFeatureFraction(nTrials: 1);

            // Exact and case-sensitive: WithMessage's case-insensitive match would accept .NET's 'NaN' for Python's 'nan'.
            run.Should().Throw<ValueError>().Which.Message.Should().Be(
                $"The value of eval_at is expected to be int or a list/tuple of int. '{pythonText}' is specified.");
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    /// <summary>
    ///     QA-99 (fixed 2026-12-12), the key half: the tuner reads <c>best_score[valid][f"{metric}@{eval_at}"]</c> with
    ///     Python's <c>str</c> of the position, so a negative position reads <c>ndcg@-1</c> under every culture, and
    ///     <c>eval_at: True</c> reads <c>ndcg@True</c> because <c>isinstance(True, int)</c> holds in Python. The port
    ///     interpolated the position through the current culture, which under sv-SE writes the minus sign as U+2212, and
    ///     rejected a bool with the <c>ValueError</c>. Neither key exists in a real LightGBM booster, so both runs end in a
    ///     missing-key error there; the recording trainer shows which key each implementation asks for.
    /// </summary>
    /// <remarks>
    ///     Observed 2026-12-12 with Optuna's tuner over a recording <c>lgb.train</c>: <c>-1</c> and <c>[-1, 3]</c> read
    ///     <c>ndcg@-1</c>, <c>True</c> reads <c>ndcg@True</c>, and each completes the 65-trial <c>run()</c>.
    /// </remarks>
    /// <param name="kind"><c>"int"</c> for <c>eval_at: -1</c>, <c>"list"</c> for <c>[-1, 3]</c>, <c>"bool"</c> for <c>True</c>.</param>
    /// <param name="pythonKey">The <c>best_score</c> key optuna-integration reads.</param>
    [TestMethod]
    [DataRow("int", "ndcg@-1", DisplayName = "eval_at: -1 under sv-SE")]
    [DataRow("list", "ndcg@-1", DisplayName = "eval_at: [-1, 3] under sv-SE")]
    [DataRow("bool", "ndcg@True", DisplayName = "eval_at: True")]
    public void EvalAt_KeyIsPythonsSpellingOfThePosition(string kind, string pythonKey)
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            // sv-SE's NumberFormatInfo.NegativeSign is U+2212 (CLDR), so a culture-formatted -1 is not Python's "-1".
            CultureInfo.CurrentCulture = new CultureInfo("sv-SE");
            object evalAt = kind switch
            {
                "int" => -1L,
                "list" => new List<object?> { -1L, 3L },
                _ => true,
            };
            var p = new Dictionary<string, object?> { ["objective"] = "lambdarank", ["metric"] = "ndcg", ["eval_at"] = evalAt };
            var trainer = new RecordingTrainer();
            var tuner = new LightGBMTuner(p, Data(), new[] { Data() }, trainer: trainer);

            Action run = () => tuner.TuneFeatureFraction(nTrials: 1);

            run.Should().NotThrow();
            trainer.MetricKeys.Should().Equal(new[] { pythonKey }, "optuna-integration reads Python's str of the position");
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    /// <summary>
    ///     QA-100 (fixed 2026-12-12): optuna-integration resolves the position for <c>ndcg</c> / <c>map</c> with Python's
    ///     <c>or</c> chain, <c>params.get("eval_at") or params.get(f"{metric}_at") or params.get(f"{metric}_eval_at") or
    ///     [1, 2, 3, 4, 5]</c>. A falsy <c>eval_at</c> (an empty list, <c>0</c>, <c>0.0</c>, <c>""</c>, <c>False</c>, an
    ///     empty dict) therefore falls through to the next key and finally to LightGBM's default, and the tuner reads
    ///     <c>ndcg@1</c>. The port's <c>BaseTuner.MetricWithEvalAt</c> chained with <c>??</c>, which skips only
    ///     <see langword="null" />. An empty list aborted the first trial with <c>ValueError: The value of eval_at is
    ///     expected to be int or a list/tuple of int. 'System.Collections.Generic.List`1[System.Object]' is
    ///     specified.</c>, and <c>0</c> made the tuner read <c>ndcg@0</c>, a key LightGBM never writes. It now takes
    ///     the first value that is truthy in Python's sense.
    /// </summary>
    /// <remarks>
    ///     Every row observed with Optuna's tuner over a recording <c>lgb.train</c>: the first two on 2026-12-11 through
    ///     the full <c>run()</c> (65 trials, maximize), all of them on 2026-12-12 through
    ///     <c>tune_feature_fraction(n_trials=1)</c>, as here. <see cref="LightGBMTunerCV" /> goes through the same function;
    ///     Optuna's reads <c>ndcg@1-mean</c> for an empty list. No alias touches the three keys.
    /// </remarks>
    /// <param name="kind">Which parameters to set; the display names spell them out.</param>
    /// <param name="pythonKey">The <c>best_score</c> key optuna-integration reads.</param>
    /// <exception cref="ArgumentOutOfRangeException">A data row names a <paramref name="kind" /> the switch does not know.</exception>
    [TestMethod]
    [DataRow("empty list", "ndcg@1", DisplayName = "eval_at: []")]
    [DataRow("zero", "ndcg@1", DisplayName = "eval_at: 0")]
    [DataRow("zero float", "ndcg@1", DisplayName = "eval_at: 0.0")]
    [DataRow("empty string", "ndcg@1", DisplayName = "eval_at: empty string")]
    [DataRow("false", "ndcg@1", DisplayName = "eval_at: False")]
    [DataRow("empty dict", "ndcg@1", DisplayName = "eval_at: {}")]
    [DataRow("empty list, ndcg_at", "ndcg@3", DisplayName = "eval_at: [], then ndcg_at: 3")]
    [DataRow("zero, ndcg_eval_at", "ndcg@2", DisplayName = "eval_at: 0, then ndcg_eval_at: [2, 4]")]
    [DataRow("map: none, zero, map_eval_at", "map@7", DisplayName = "map: eval_at None, map_at 0, then map_eval_at: [7]")]
    public void FalsyEvalAt_FallsBackToLightGbmsDefaultPositions(string kind, string pythonKey)
    {
        string metric = kind.StartsWith("map", StringComparison.Ordinal) ? "map" : "ndcg";
        var p = new Dictionary<string, object?> { ["objective"] = "lambdarank", ["metric"] = metric };
        switch (kind)
        {
            case "empty list":
                p["eval_at"] = new List<object?>();
                break;
            case "zero":
                p["eval_at"] = 0L;
                break;
            case "zero float":
                p["eval_at"] = 0.0;
                break;
            case "empty string":
                p["eval_at"] = "";
                break;
            case "false":
                p["eval_at"] = false;
                break;
            case "empty dict":
                p["eval_at"] = new OptunaSharp.Collections.OrderedDict<string, object?>();
                break;
            case "empty list, ndcg_at":
                p["eval_at"] = new List<object?>();
                p["ndcg_at"] = 3L;
                break;
            case "zero, ndcg_eval_at":
                p["eval_at"] = 0L;
                p["ndcg_eval_at"] = new List<object?> { 2L, 4L };
                break;
            case "map: none, zero, map_eval_at":
                // A present None is as falsy as a missing key; map_at's 0 is skipped too.
                p["eval_at"] = null;
                p["map_at"] = 0L;
                p["map_eval_at"] = new List<object?> { 7L };
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown row.");
        }
        var trainer = new RecordingTrainer();
        var tuner = new LightGBMTuner(p, Data(), new[] { Data() }, trainer: trainer);

        Action run = () => tuner.TuneFeatureFraction(nTrials: 1);

        run.Should().NotThrow();
        trainer.MetricKeys.Should().Equal(new[] { pythonKey }, "optuna-integration takes the first truthy value of its `or` chain");
    }

    /// <summary>A small all-zero dataset; the recording trainer never reads it.</summary>
    /// <returns>Eight rows of three features with zero labels.</returns>
    private static Dataset Data() => new(new double[8, 3], new double[8]);

    /// <summary>
    ///     A trainer whose boosters answer any validation name and any metric key with a fixed score, recording each
    ///     metric key the tuner reads (in order, distinct).
    /// </summary>
    private sealed class RecordingTrainer : ILightGbmTrainer
    {
        /// <summary>The distinct metric keys read from the boosters' <c>best_score</c>, in first-read order.</summary>
        public List<string> MetricKeys { get; } = new();

        /// <inheritdoc />
        public Booster Train(TrainRequest request)
        {
            var byName = new Dictionary<string, IReadOnlyDictionary<string, double>>();
            // The tuner reads the last validation name (or valid_{n-1}); answer every name the request carries.
            foreach (string name in request.ValidNames.DefaultIfEmpty("valid_0").Append("valid_0").Distinct())
                byName[name] = new AnyKeyScores(this);
            return new Booster(byName, currentIteration: 1);
        }

        /// <inheritdoc />
        public CvResult Cv(CvRequest request)
            => throw new NotSupportedException("Only LightGBMTuner runs trials in these tests.");

        /// <summary>Records a metric key once.</summary>
        /// <param name="key">The key the tuner read.</param>
        internal void Record(string key)
        {
            if (!MetricKeys.Contains(key))
                MetricKeys.Add(key);
        }
    }

    /// <summary>A <c>best_score[valid_name]</c> map that has every key: each read is recorded and returns 0.5.</summary>
    /// <param name="owner">The trainer that collects the keys read.</param>
    private sealed class AnyKeyScores(RecordingTrainer owner) : IReadOnlyDictionary<string, double>
    {
        /// <inheritdoc />
        public double this[string key]
        {
            get
            {
                owner.Record(key);
                return 0.5;
            }
        }

        /// <inheritdoc />
        public IEnumerable<string> Keys => Array.Empty<string>();

        /// <inheritdoc />
        public IEnumerable<double> Values => Array.Empty<double>();

        /// <inheritdoc />
        public int Count => 0;

        /// <inheritdoc />
        public bool ContainsKey(string key) => true;

        /// <inheritdoc />
        public bool TryGetValue(string key, out double value)
        {
            value = this[key];
            return true;
        }

        /// <inheritdoc />
        public IEnumerator<KeyValuePair<string, double>> GetEnumerator()
        {
            yield break;
        }

        /// <inheritdoc />
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
