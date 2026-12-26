using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;

namespace OptunaSharp.SearchSpace;

/// <summary>
///     Port of <c>optuna/search_space/intersection.py</c>.
/// </summary>
public static class SearchSpaceFunctions
{
    /// <summary>Python <c>optuna.search_space.intersection._calculate</c>.</summary>
    /// <param name="trials">Trial snapshots sorted by ascending study-local number; the incremental fold scans them in reverse.</param>
    /// <param name="includePruned">Whether pruned trials contribute their recorded parameter distributions.</param>
    /// <param name="searchSpace">The previously intersected distributions, or null when no finished trial has initialized the cache.</param>
    /// <param name="cachedTrialNumber">The earliest trial number to revisit; minus one performs a complete scan.</param>
    /// <returns>The intersected distributions and the earliest trial number that must be revisited next time.</returns>
    internal static (OrderedDict<string, BaseDistribution>? SearchSpace, int NextCachedTrialNumber) Calculate(
        IReadOnlyList<FrozenTrial> trials,
        bool includePruned = false,
        OrderedDict<string, BaseDistribution>? searchSpace = null,
        int cachedTrialNumber = -1)
    {
        // Python's states_of_interest list as a test (2026-12-07 perf pass): the same membership, no list per call. Waiting
        // and running trials are of interest because they hold the cache boundary back until they finish.
        static bool IsOfInterest(TrialState state, bool includePruned)
            => state is TrialState.Complete or TrialState.Waiting or TrialState.Running
               || (includePruned && state == TrialState.Pruned);

        int nextCachedTrialNumber = -1;

        for (int i = trials.Count - 1; i >= 0; i--)
        {
            var trial = trials[i];
            if (!IsOfInterest(trial.State, includePruned))
                continue;

            if (nextCachedTrialNumber == -1)
                nextCachedTrialNumber = trial.Number + 1;

            if (cachedTrialNumber > trial.Number)
                break;

            if (!trial.State.IsFinished())
            {
                // An unfinished trial may later contribute distributions. Keep the cache boundary
                // before it even while folding newer finished trials, so completion is not skipped.
                nextCachedTrialNumber = trial.Number;
                continue;
            }

            if (searchSpace is null)
            {
                searchSpace = new OrderedDict<string, BaseDistribution>(trial.Distributions);
                continue;
            }

            // The intersection only shrinks. A trial that keeps every entry (the usual case: every trial suggests the same
            // parameters) leaves the space as it is, and the dictionary is kept instead of rebuilt as an equal copy; a first
            // pass that allocates nothing decides (2026-12-07 perf pass). Nothing else holds this dictionary: the callers'
            // caches replace it with what this returns, and the public result is a sorted copy.
            if (KeepsEveryEntry(searchSpace, trial.Distributions))
                continue;

            // Sized for the most it can keep.
            var next = new OrderedDict<string, BaseDistribution>(searchSpace.Count);
            foreach (var (name, distribution) in searchSpace)
            {
                if (trial.Distributions.TryGetValue(name, out var trialDist) && trialDist.Equals(distribution))
                    next[name] = distribution;
            }
            searchSpace = next;
        }

        return (searchSpace, nextCachedTrialNumber);
    }

    /// <summary>Whether intersecting <paramref name="searchSpace" /> with a trial's distributions keeps every entry.</summary>
    /// <param name="searchSpace">The intersection so far.</param>
    /// <param name="trialDistributions">The next finished trial's distributions.</param>
    /// <returns><c>true</c> when every entry's name is in the trial with an equal distribution: the intersection is unchanged.</returns>
    /// <remarks>The intersection loop's own test, entry by entry, stopping at the first entry that would leave.</remarks>
    private static bool KeepsEveryEntry(
        OrderedDict<string, BaseDistribution> searchSpace, IReadOnlyDictionary<string, BaseDistribution> trialDistributions)
    {
        foreach (var (name, distribution) in searchSpace)
        {
            if (!(trialDistributions.TryGetValue(name, out var trialDist) && trialDist.Equals(distribution)))
                return false;
        }
        return true;
    }

    /// <summary>
    ///     Return the intersection search space of the given trials.
    ///
    ///     Intersection search space contains the intersection of parameter distributions that
    ///     have been suggested in the completed trials of the study so far. If there are multiple
    ///     parameters that have the same name but different distributions, neither is included in
    ///     the resulting search space (i.e., the parameters with dynamic value ranges are
    ///     excluded).
    /// </summary>
    /// <returns>
    ///     A dictionary containing the parameter names and parameter's distributions sorted by
    ///     parameter names.
    /// </returns>
    /// <param name="trials">Trial snapshots to inspect; their order is preserved unless the operation explicitly ranks them.</param>
    /// <param name="includePruned">Whether pruned trials contribute their recorded parameter distributions.</param>
    public static OrderedDict<string, BaseDistribution> IntersectionSearchSpaceOf(
        IReadOnlyList<FrozenTrial> trials, bool includePruned = false)
    {
        var (searchSpace, _) = Calculate(trials, includePruned);
        return Sorted(searchSpace ?? new OrderedDict<string, BaseDistribution>());
    }

    /// <summary>Returns a new insertion-ordered dictionary sorted by ordinal parameter name.</summary>
    /// <param name="searchSpace">The parameter distributions in the column order used by the transform or model.</param>
    /// <returns>A new insertion-ordered dictionary sorted by ordinal parameter name.</returns>
    /// <remarks>
    ///     Without LINQ (2026-12-07 perf pass: every relative sampler sorts its search space on every trial). The keys of a
    ///     dictionary are distinct, so their ordinal order is unique and any correct sort gives the order
    ///     <c>OrderBy(key, StringComparer.Ordinal)</c> gave. A space already in ordinal order (parameters suggested in name
    ///     order) is copied as it is; any other is sorted through one key array.
    /// </remarks>
    internal static OrderedDict<string, BaseDistribution> Sorted(OrderedDict<string, BaseDistribution> searchSpace)
    {
        int count = searchSpace.Count;
        var result = new OrderedDict<string, BaseDistribution>(count);
        if (IsOrdinallySorted(searchSpace))
        {
            foreach (var kv in searchSpace)
                result[kv.Key] = kv.Value;
            return result;
        }

        var keys = new string[count];
        int k = 0;
        foreach (var kv in searchSpace)
            keys[k++] = kv.Key;
        Array.Sort(keys, StringComparer.Ordinal);
        foreach (string key in keys)
            result[key] = searchSpace[key];
        return result;
    }

    /// <summary>Whether <paramref name="searchSpace" />'s keys are in strictly increasing ordinal order.</summary>
    /// <param name="searchSpace">The dictionary whose insertion order is tested.</param>
    /// <returns><c>true</c> when copying in insertion order already yields the sorted dictionary.</returns>
    private static bool IsOrdinallySorted(OrderedDict<string, BaseDistribution> searchSpace)
    {
        string? previous = null;
        foreach (var kv in searchSpace)
        {
            if (previous is not null && string.CompareOrdinal(previous, kv.Key) >= 0)
                return false;
            previous = kv.Key;
        }
        return true;
    }
}

/// <summary>
///     A class to calculate the intersection search space of a <see cref="Study" />.
///     Port of <c>optuna/search_space/intersection.py: IntersectionSearchSpace</c>.
///
///     Intersection search space contains the intersection of parameter distributions that have
///     been suggested in the completed trials of the study so far. If there are multiple
///     parameters that have the same name but different distributions, neither is included in the
///     resulting search space (i.e., the parameters with dynamic value ranges are excluded).
///
///     Note that an instance of this class is supposed to be used for only one study. If
///     different studies are passed to <see cref="Calculate(Study, bool)" />, a
///     <see cref="ValueError" /> is raised.
/// </summary>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/generated/optuna.search_space.IntersectionSearchSpace.html" />
public class IntersectionSearchSpace
{
    private int _cachedTrialNumber = -1;
    private OrderedDict<string, BaseDistribution>? _searchSpace;
    private int? _studyId;
    private WeakReference<object>? _history; // only set once the study's server has lost records

    private readonly bool _includePruned;

    /// <param name="includePruned">Whether pruned trials should be included in the search space.</param>
    /// <summary>Creates a per-study incremental intersection cache with optional pruned-trial handling.</summary>
    public IntersectionSearchSpace(bool includePruned = false)
    {
        _includePruned = includePruned;
    }

    /// <summary>
    ///     Returns the intersection search space of the <see cref="Study" />.
    /// </summary>
    /// <param name="study">
    ///     A study with completed trials. The same study must be passed for one instance of this
    ///     class through its lifetime.
    /// </param>
    /// <param name="useCache">An option to use cached trials for each trial.</param>
    /// <returns>
    ///     A dictionary containing the parameter names and parameter's distributions sorted by
    ///     parameter names.
    /// </returns>
    /// <exception cref="NumSharp.ValueError">This cache is reused with a different study identifier.</exception>
    /// <remarks>
    ///     <para>The returned dictionary is a new sorted container. Distribution objects are shared with trial snapshots and are treated as immutable.</para>
    ///     <para>
    ///         The trials are read through <c>Study.GetTrialsForSampler</c>: on an in-memory storage that is the
    ///         zero-copy view, so a call costs only the trials since the cached trial number, where Optuna copies the
    ///         whole history first. The walk below already stops at the cached number; the copy was the part that grew
    ///         with the study. Elsewhere the read is Optuna's, cache included.
    ///     </para>
    /// </remarks>
    public OrderedDict<string, BaseDistribution> Calculate(Study study, bool useCache = false)
    {
        if (_studyId is null)
        {
            _studyId = study.StudyId;
        }
        else
        {
            // Note that the check below is meaningless when InMemoryStorage is used because
            // InMemoryStorage.CreateNewStudy always returns the same study ID.
            if (_studyId != study.StudyId)
                throw new ValueError("`IntersectionSearchSpace` cannot handle multiple studies.");
        }

        // A server that has come back without its last records may have other trials below the cached number than before. The cached space is
        // then intersected with all of them once more. Any other storage only ever adds trials and is its own history; for it nothing
        // changes, also not for one instance that is used with one in-memory study after another, as in Optuna.
        object history = study.Storage.History;
        if (!ReferenceEquals(history, study.Storage)
            && (_history is null || !_history.TryGetTarget(out object? known) || !ReferenceEquals(known, history)))
        {
            _history = new WeakReference<object>(history);
            _cachedTrialNumber = -1;
        }

        (_searchSpace, _cachedTrialNumber) = SearchSpaceFunctions.Calculate(
            study.GetTrialsForSampler(useCache),
            _includePruned,
            _searchSpace,
            _cachedTrialNumber);
        var searchSpace = _searchSpace ?? new OrderedDict<string, BaseDistribution>();
        return SearchSpaceFunctions.Sorted(searchSpace);
    }
}
