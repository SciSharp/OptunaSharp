using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Internal;

namespace OptunaSharp.Integration.LightGbm;

/// <summary>
///     Port of <c>_BaseTuner</c> (<c>optuna_integration.lightgbm._lightgbm_tuner.optimize</c>) — the
///     metric / direction logic shared by the tuner and its per-trial objective. It reads the LightGBM
///     <c>metric</c> parameter to decide the study direction (<see cref="HigherIsBetter" />), pick the
///     single metric Optuna optimizes (<see cref="GetMetricForObjective" />), and extract a booster's
///     validation score (<see cref="GetBoosterBestScore" />).
///
///     <para>Public only because it is the base of the public <see cref="LightGbmBaseTuner" /> (C#
///     forbids a public class deriving from an internal one); it is an implementation detail — the
///     supported surface is <see cref="LightGBMTuner" /> / <see cref="LightGBMTunerCV" />.</para>
/// </summary>
public abstract class BaseTuner
{
    // Metrics for which a larger value is better (Python `higher_is_better`).
    private static readonly HashSet<string> HigherIsBetterMetrics =
        new() { "auc", "auc_mu", "ndcg", "map", "average_precision" };

    /// <summary>The accumulated LightGBM parameters (native names), mutated as tuning progresses.</summary>
    protected internal OrderedDict<string, object?> LgbmParams;

    /// <summary>The validation set(s) — set on the train path; <c>null</c> for CV.</summary>
    protected IReadOnlyList<Dataset>? ValidSets;

    /// <summary>The validation name(s), when explicitly supplied by the caller; else <c>null</c>.</summary>
    protected IReadOnlyList<string>? ValidNames;

    /// <summary>Retains the shared LightGBM parameters used to resolve metrics and validation names.</summary>
    /// <param name="lgbmParams">The mutable ordered LightGBM parameter dictionary, shared with the current tuning step.</param>
    protected BaseTuner(OrderedDict<string, object?> lgbmParams)
        => LgbmParams = lgbmParams;

    /// <summary>Port of <c>_get_metric_for_objective</c> — the one metric Optuna optimizes.</summary>
    /// <returns>The final configured optimization metric, including a ranking cutoff where applicable.</returns>
    /// <exception cref="System.NotImplementedException">The metric configuration is empty or has an unsupported type.</exception>
    protected string GetMetricForObjective()
    {
        object? metric = LgbmParams.GetValueOrDefault("metric", "binary_logloss");

        string metricName;
        if (metric is string s)
            metricName = s;
        else if (metric is IEnumerable en and not string)
        {
            // Sequence / iterable -> the last element (Python `metric[-1]` / `list(metric)[-1]`).
            object? last = null;
            foreach (var item in en)
                last = item;
            metricName = last as string ?? last?.ToString()
                ?? throw new NotImplementedException("Empty `metric` iterable.");
        }
        else
            throw new NotImplementedException();

        return MetricWithEvalAt(metricName);
    }

    /// <summary>Port of <c>_metric_with_eval_at</c> — append <c>@k</c> for the ranking metrics.</summary>
    /// <param name="metric">The LightGBM metric name used for optimization or reporting.</param>
    /// <returns>
    ///     The metric unchanged unless it is <c>ndcg</c> or <c>map</c>; for those, the metric with the first evaluation
    ///     position appended (<c>ndcg@1</c>), the key LightGBM writes into <c>best_score</c>.
    /// </returns>
    /// <exception cref="NumSharp.ValueError">
    ///     The ranking cutoff is neither an integer nor a sequence: a float, a string or a dictionary, for example.
    /// </exception>
    /// <remarks>
    ///     <para>
    ///         The position comes from Python's <c>or</c> chain, <c>eval_at or {metric}_at or {metric}_eval_at or
    ///         [1, 2, 3, 4, 5]</c>, which takes the first <i>truthy</i> value (QA-100). A falsy <c>eval_at</c> (<c>[]</c>,
    ///         <c>0</c>, <c>0.0</c>, <c>""</c>, <c>False</c>, <c>{}</c>) therefore falls through to the next key and finally to
    ///         LightGBM's default positions, so the tuner reads <c>ndcg@1</c>. Before the fix a C# <c>??</c> chain skipped
    ///         only a missing or <see langword="null" /> value: <c>0</c> read <c>ndcg@0</c>, a key LightGBM never writes,
    ///         and <c>[]</c> stopped the first trial with the <see cref="NumSharp.ValueError" />.
    ///     </para>
    ///     <para>
    ///         Every value that reaches a message or a key is printed the way Python prints it, never through the current
    ///         culture (QA-99). The error names <c>'2.5'</c>, not de-DE's <c>'2,5'</c>, and <c>'{'a': 1}'</c> for a
    ///         dictionary. A negative position reads <c>ndcg@-1</c>, not sv-SE's U+2212 minus sign. Those keys and values
    ///         match optuna-integration's, observed with its tuner over a recording <c>lgb.train</c>.
    ///     </para>
    /// </remarks>
    private string MetricWithEvalAt(string metric)
    {
        if (metric != "ndcg" && metric != "map")
            return metric;

        // Python's `or` chain: the first truthy operand, and the default list (truthy) when the three keys are all falsy.
        object? evalAt =
            FirstTruthy(
                LgbmParams.GetValueOrDefault("eval_at"),
                LgbmParams.GetValueOrDefault($"{metric}_at"),
                LgbmParams.GetValueOrDefault($"{metric}_eval_at"))
            ?? new List<object?> { 1L, 2L, 3L, 4L, 5L };

        // Python's isinstance(eval_at, (list, tuple)). A dictionary is neither and takes the ValueError below, as in Optuna.
        // It has to be excluded by name: every dictionary enumerates its entries, and OrderedDict<,> is even an IList, so
        // the sequence case would hand a KeyValuePair to Convert.ToInt64 and throw InvalidCastException (QA-99).
        if (evalAt is IEnumerable seq and not string and not IDictionary)
        {
            foreach (var item in seq)
                // Convert.ToInt64 reads [3.0] as ndcg@3 where Optuna's str() reads ndcg@3.0, a key LightGBM never writes;
                // QA run 4 left that unfiled because the port's key is the one that exists. The digits are invariant.
                return $"{metric}@{Convert.ToInt64(item, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture)}";
            // An empty sequence falls through to the error below. FirstTruthy already skips empty lists, arrays and
            // dictionaries, so only an enumerable without a count can still be empty here.
        }
        // Python's isinstance(eval_at, int), which a bool passes: True reads ndcg@True, as in Optuna. PythonRepr prints
        // Python's spelling of both, so the key never depends on the culture.
        else if (evalAt is bool or int or long)
            return $"{metric}@{PythonRepr.Str(evalAt)}";

        throw new ValueError(
            "The value of eval_at is expected to be int or a list/tuple of int. " +
            $"'{PythonRepr.Str(evalAt)}' is specified.");
    }

    /// <summary>
    ///     Python's <c>a or b or c</c> without its last operand: the first value that is truthy in Python's sense, or
    ///     <see langword="null" /> when every value is falsy. Unlike a <c>??</c> chain, it also skips <c>0</c>,
    ///     <c>[]</c> and the other falsy values.
    /// </summary>
    /// <param name="values">The chain's operands, in order.</param>
    /// <returns>
    ///     The first value for which <see cref="IsTruthy" /> holds, or <see langword="null" />; the caller supplies the
    ///     chain's last operand with <c>??</c>.
    /// </returns>
    private static object? FirstTruthy(params object?[] values)
    {
        foreach (object? value in values)
            if (IsTruthy(value))
                return value;
        return null;
    }

    /// <summary>
    ///     Python's <c>bool(value)</c> over the values a LightGBM parameter dictionary carries: scalars, strings, lists,
    ///     arrays and dictionaries. <c>None</c>, <c>False</c>, a numeric zero, an empty string and an empty container are
    ///     falsy. Everything else is truthy, NaN included, since Python's <c>bool(float('nan'))</c> is <c>True</c>.
    /// </summary>
    /// <param name="value">A parameter value.</param>
    /// <returns><see langword="false" /> exactly where Python's <c>bool(value)</c> is <c>False</c>.</returns>
    /// <remarks>
    ///     A container counts through the non-generic <see cref="ICollection" />, which lists, arrays and dictionaries
    ///     implement. A value that only enumerates is treated as truthy, as Python treats a generator. Sets and generators
    ///     never reach this check in a working Python run: the tuner JSON-encodes the parameters into each trial, and
    ///     <c>json.dumps</c> raises <c>TypeError</c> for them (observed with <c>eval_at=set()</c>).
    /// </remarks>
    private static bool IsTruthy(object? value) => value switch
    {
        null => false,
        bool b => b,
        string s => s.Length > 0,
        // NaN != 0 holds, so a NaN stays truthy, as in Python.
        double d => d != 0.0,
        float f => f != 0f,
        decimal m => m != 0m,
        BigInteger i => !i.IsZero,
        // Every CLR integer, signed or unsigned, converts to decimal exactly.
        sbyte or byte or short or ushort or int or uint or long or ulong
            => Convert.ToDecimal(value, CultureInfo.InvariantCulture) != 0m,
        ICollection c => c.Count > 0,
        _ => true,
    };

    /// <summary>Port of <c>higher_is_better</c> — is a larger metric value better?</summary>
    /// <returns>Whether the selected metric should be maximized.</returns>
    public bool HigherIsBetter()
    {
        object? metric = LgbmParams.GetValueOrDefault("metric", "binary_logloss");
        return metric is string s && HigherIsBetterMetrics.Contains(s);
    }

    /// <summary>Port of <c>compare_validation_metrics</c>.</summary>
    /// <param name="valScore">The newly observed validation score.</param>
    /// <param name="bestScore">The current best score, or the validation-set metric mapping when constructing a Booster.</param>
    /// <returns>Whether the new validation score improves on the incumbent in the metric's preferred direction.</returns>
    public bool CompareValidationMetrics(double valScore, double bestScore)
        => HigherIsBetter() ? valScore > bestScore : valScore < bestScore;

    /// <summary>Port of <c>_get_booster_best_score</c> — <c>booster.best_score[valid_name][metric]</c>.</summary>
    /// <param name="booster">The trained booster or collection of fold models to inspect or persist.</param>
    /// <returns>The selected validation-set metric from the booster.</returns>
    /// <exception cref="System.NotImplementedException">No validation set or metric can be selected from the tuner configuration.</exception>
    protected double GetBoosterBestScore(Booster booster)
    {
        string metric = GetMetricForObjective();

        string validName;
        if (ValidNames is not null)
            validName = ValidNames[^1];
        else if (ValidSets is { Count: 1 })
            validName = "valid_0";
        else if (ValidSets is { Count: > 0 })
            validName = string.Create(CultureInfo.InvariantCulture, $"valid_{ValidSets.Count - 1}");
        else
            throw new NotImplementedException();

        return booster.BestScore[validName][metric];
    }

    /// <summary>The name of every validation set, aligned with <see cref="ValidSets" />.</summary>
    /// <returns>Validation-set names in the same order as their datasets.</returns>
    protected IReadOnlyList<string> ResolveAllValidNames()
    {
        int n = ValidSets?.Count ?? 0;
        if (ValidNames is not null)
            return ValidNames;
        return Enumerable.Range(0, n).Select(i => string.Create(CultureInfo.InvariantCulture, $"valid_{i}")).ToList();
    }
}
