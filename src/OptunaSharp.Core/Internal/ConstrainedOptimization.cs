using System.Collections.Generic;
using System.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;

namespace OptunaSharp.Internal;

/// <summary>Port of <c>optuna/study/_constrained_optimization.py</c>.</summary>
internal static class ConstrainedOptimization
{
    /// <summary>The legacy system-attribute key and prefix used for persisted constraint values.</summary>
    internal const string ConstraintsKey = "constraints";

    /// <summary>Return whether the given trials are created in constrained optimization.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <returns>True when at least one trial contains constraint values.</returns>
    /// <remarks>
    ///     Python's <c>any(len(trial.constraints) &gt; 0 for trial in trials)</c>, in the same order and stopping at the same
    ///     trial. A trial whose system attributes carry no constraint key (<see cref="MayHaveConstraints" />) is passed over
    ///     without building its empty constraints dictionary: NSGA-II asks this of its whole parent population on every trial,
    ///     which was a sixth of an unconstrained NSGA-II study's allocation (2026-12-07 perf pass).
    /// </remarks>
    internal static bool IsConstrainedOptimization(IEnumerable<FrozenTrial> trials)
    {
        // Tournament selection checks the same parent population for each
        // child. Walk the concrete list without boxing its enumerator.
        if (trials is List<FrozenTrial> population)
        {
            foreach (var parent in population)
                if (MayHaveConstraints(parent) && parent.Constraints.Count > 0)
                    return true;
            return false;
        }
        foreach (FrozenTrial trial in trials)
        {
            if (MayHaveConstraints(trial) && trial.Constraints.Count > 0)
                return true;
        }
        return false;
    }

    /// <summary>
    ///     Whether <paramref name="trial" />'s <see cref="FrozenTrial.Constraints" /> can hold any entry: <c>false</c> only for
    ///     a plain <see cref="FrozenTrial" /> whose system attributes carry no constraint key, whose constraints dictionary
    ///     would be empty (<see cref="HasConstraints" />).
    /// </summary>
    /// <param name="trial">The trial to test.</param>
    /// <returns><c>false</c> when the constraints are known to be empty without building them.</returns>
    /// <remarks>
    ///     Only the exact <see cref="FrozenTrial" /> type is short-cut: its <c>Constraints</c> reads exactly its system
    ///     attributes, which a subclass's override need not. Building the empty dictionary has no other effect (its only
    ///     warning needs two constraint keys), so skipping it changes nothing a caller observes.
    /// </remarks>
    internal static bool MayHaveConstraints(FrozenTrial trial)
        => trial.GetType() != typeof(FrozenTrial) || HasConstraints(trial.SystemAttrs);

    /// <summary>Return feasible trials from given trials.</summary>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <returns>The input trials for which every recorded constraint is nonpositive.</returns>
    internal static List<FrozenTrial> GetFeasibleTrials(IEnumerable<FrozenTrial> trials)
    {
        var feasibleTrials = new List<FrozenTrial>();
        foreach (var trial in trials)
        {
            // A trial without constraints is feasible (all() of nothing), known without building its empty dictionary.
            if (!MayHaveConstraints(trial) || trial.Constraints.Values.All(x => x <= 0.0))
                feasibleTrials.Add(trial);
        }
        return feasibleTrials;
    }

    /// <summary>
    ///     Whether <see cref="GetConstraintsFromSystemAttrs" /> would return any constraint: the old-format list key holds
    ///     a value, or some key carries the per-constraint prefix. Allocates nothing.
    /// </summary>
    /// <param name="systemAttrs">A trial's system attributes.</param>
    /// <returns>False exactly when the constraints dictionary would be empty.</returns>
    /// <remarks>
    ///     <para>
    ///         The same two tests the dictionary's construction makes before adding an entry, so a false answer means that
    ///         dictionary would be empty (an old-format list that is present but empty also reads as constraints here, and
    ///         the caller then builds the empty dictionary as before).
    ///     </para>
    ///     <para>
    ///         An ordinal <see cref="OptunaSharp.Collections.OrderedDict{TKey, TValue}" /> (every trial's own attributes)
    ///         is answered in one pass over its entries (2026-12-07 perf pass): TPE's split asks this for every trial of the
    ///         history on every ask, and the lookup hashed <c>"constraints"</c> each time before walking the keys anyway.
    ///         Under ordinal equality the key <c>"constraints"</c> is exactly the entry of that length that starts with it,
    ///         so the pass makes the same two tests; any other dictionary takes the lookup and the walk.
    ///     </para>
    /// </remarks>
    internal static bool HasConstraints(IReadOnlyDictionary<string, object?> systemAttrs)
    {
        if (systemAttrs is OptunaSharp.Collections.OrderedDict<string, object?> ordered
            && (ReferenceEquals(ordered.Comparer, EqualityComparer<string>.Default)
                || ReferenceEquals(ordered.Comparer, System.StringComparer.Ordinal)))
            return HasConstraintsOrdinal(ordered);
        if (systemAttrs.TryGetValue(ConstraintsKey, out var con) && con is not null)
            return true;
        string prefix = ConstraintsKey + ":";
        foreach (string key in systemAttrs.Keys)
        {
            if (key.StartsWith(prefix, System.StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    /// <summary>
    ///     <see cref="HasConstraints" /> for a dictionary whose keys compare ordinally: one pass over the entries, by index.
    /// </summary>
    /// <param name="systemAttrs">A trial's system attributes, compared with ordinal string equality.</param>
    /// <returns>
    ///     True when the key <c>"constraints"</c> holds a non-null value or some key starts with <c>"constraints:"</c>;
    ///     the same answer as the lookup and the key walk.
    /// </returns>
    /// <remarks>
    ///     A key that starts with <c>"constraints"</c> is either the old-format key itself (exactly that length, a match
    ///     only when its value is not null) or longer, a match only when the next character is the prefix's <c>':'</c>.
    ///     Every other key fails at its length or its first characters, so a trial without constraints costs a few
    ///     character comparisons per attribute and no hashing.
    /// </remarks>
    private static bool HasConstraintsOrdinal(OptunaSharp.Collections.OrderedDict<string, object?> systemAttrs)
    {
        for (int i = 0; i < systemAttrs.Count; i++)
        {
            var (key, value) = systemAttrs.GetAt(i);
            if (key.Length < ConstraintsKey.Length || !key.StartsWith(ConstraintsKey, System.StringComparison.Ordinal))
                continue;
            if (key.Length == ConstraintsKey.Length)
            {
                if (value is not null)
                    return true;
            }
            else if (key[ConstraintsKey.Length] == ':')
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Python <c>_get_constraints_from_system_attrs</c>.</summary>
    /// <param name="systemAttrs">The stored attributes carrying legacy and named constraint values.</param>
    /// <returns>The constraint values keyed by constraint name; named entries override legacy indexed entries.</returns>
    internal static OrderedDict<string, double> GetConstraintsFromSystemAttrs(
        IReadOnlyDictionary<string, object?> systemAttrs)
    {
        var constraintsDict = new OrderedDict<string, double>();

        // Load constraints from old format (list).
        if (systemAttrs.TryGetValue(ConstraintsKey, out var con) && con is not null)
        {
            int i = 0;
            foreach (var c in (IEnumerable<object?>)con)
            {
                constraintsDict[i.ToString(System.Globalization.CultureInfo.InvariantCulture)] = ToDouble(c);
                i++;
            }
        }

        // Load constraints from new format (individual keys).
        // Keys first, the value only for a match: the same entries in the same order as walking the pairs, but a
        // compact finished trial (plan 13, item S12) then rebuilds no stored string it does not need. TPE reads every
        // trial's constraints on every ask, and its trials carry their relative parameters as long JSON strings.
        string prefix = ConstraintsKey + ":";
        foreach (string key in systemAttrs.Keys)
        {
            if (key.StartsWith(prefix, System.StringComparison.Ordinal))
            {
                string constraintKey = key.Substring(prefix.Length);
                if (constraintsDict.ContainsKey(constraintKey))
                    OptunaWarnings.Warn("Overwrite an old format constraint.");
                constraintsDict[constraintKey] = ToDouble(systemAttrs[key]);
            }
        }
        return constraintsDict;
    }

    /// <summary>Returns the converted numeric value, or NaN when conversion is unsupported.</summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>The converted numeric value, or NaN when conversion is unsupported.</returns>
    private static double ToDouble(object? value)
        => PyFloat.TryConvert(value, out double d) ? d : double.NaN;
}
