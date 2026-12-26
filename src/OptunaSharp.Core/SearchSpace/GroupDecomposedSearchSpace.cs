using System.Collections.Generic;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Storages;

namespace OptunaSharp.SearchSpace;

/// <summary>Port of <c>optuna/search_space/group_decomposed.py: _SearchSpaceGroup</c>.</summary>
internal sealed class SearchSpaceGroup
{
    private List<OrderedDict<string, BaseDistribution>> _searchSpaces = new();

    /// <summary>The disjoint parameter-distribution groups inferred from observed trial co-occurrence.</summary>
    public List<OrderedDict<string, BaseDistribution>> SearchSpaces => _searchSpaces;

    /// <summary>Splits existing groups so every resulting group has the same presence pattern in the incoming trial.</summary>
    /// <param name="distributions">
    ///     The parameter distributions being incorporated into the decomposed search space; only read, so a compact
    ///     finished trial's read-only view (plan 13, item S12) serves as well as a dictionary.
    /// </param>
    public void AddDistributions(IReadOnlyDictionary<string, BaseDistribution> distributions)
    {
        // Fixed spaces never split after the first trial. Keep the first distribution
        // object for each key even when a later trial uses a different distribution.
        if (_searchSpaces.Count == 1 && _searchSpaces[0].Count == distributions.Count)
        {
            bool same = true;
            foreach (var (name, _) in distributions)
                if (!_searchSpaces[0].ContainsKey(name))
                {
                    same = false;
                    break;
                }
            if (same)
                return;
        }

        var distKeys = new HashSet<string>(distributions.Keys);
        var nextSearchSpaces = new List<OrderedDict<string, BaseDistribution>>(_searchSpaces.Count + 1);

        foreach (var searchSpace in _searchSpaces)
        {
            var intersection = new OrderedDict<string, BaseDistribution>();
            var difference = new OrderedDict<string, BaseDistribution>();
            foreach (var (name, dist) in searchSpace)
            {
                if (distKeys.Remove(name))
                    intersection[name] = dist;
                else
                    difference[name] = dist;
            }
            if (intersection.Count != 0)
                nextSearchSpaces.Add(intersection);
            if (difference.Count != 0)
                nextSearchSpaces.Add(difference);
        }

        if (distKeys.Count != 0)
        {
            var remainder = new OrderedDict<string, BaseDistribution>(distKeys.Count);
            foreach (var (name, dist) in distributions)
                if (distKeys.Contains(name))
                    remainder[name] = dist;
            nextSearchSpaces.Add(remainder);
        }
        _searchSpaces = nextSearchSpaces;
    }

    /// <summary>Returns a new group containing independently copied distribution dictionaries.</summary>
    /// <param name="sortKeys">
    ///     True to sort parameter names within each copied group, false to preserve insertion order.
    /// </param>
    /// <returns>A new group containing independently copied distribution dictionaries.</returns>
    internal SearchSpaceGroup DeepCopy(bool sortKeys = false)
    {
        var copy = new SearchSpaceGroup();
        foreach (var searchSpace in _searchSpaces)
            copy._searchSpaces.Add(sortKeys ? SearchSpaceFunctions.Sorted(searchSpace) : searchSpace.ShallowClone());
        return copy;
    }
}

/// <summary>Port of <c>optuna/search_space/group_decomposed.py: _GroupDecomposedSearchSpace</c>.</summary>
internal sealed class GroupDecomposedSearchSpace
{
    private readonly SearchSpaceGroup _searchSpace = new();
    private int? _studyId;
    private readonly bool _includePruned;
    private object? _storage; // its history: another object once the server behind it has lost records
    private int _finishedPrefix;
    private TrialAnchor _anchor;

    /// <summary>Creates an incremental co-occurrence decomposition for one study's parameter distributions.</summary>
    /// <param name="includePruned">Whether pruned trials contribute their recorded parameter distributions.</param>
    public GroupDecomposedSearchSpace(bool includePruned = false)
    {
        _includePruned = includePruned;
    }

    /// <summary>Updates the cached groups using the study's observed parameter distributions.</summary>
    /// <param name="study">The study supplying trial history, objective directions, and storage.</param>
    /// <param name="useCache">Whether the study may reuse its cached trial snapshots for this calculation.</param>
    /// <param name="sortKeys">
    ///     True to sort names within the returned groups without reordering the cached decomposition.
    /// </param>
    /// <returns>A copy of the groups with independent distribution dictionaries.</returns>
    /// <exception cref="NumSharp.ValueError">This cache is reused with a different study identifier.</exception>
    public SearchSpaceGroup Calculate(Study study, bool useCache = false, bool sortKeys = false)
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
                throw new ValueError("`_GroupDecomposedSearchSpace` cannot handle multiple studies.");
        }

        var trials = study.GetTrialsForSampler(useCache);
        // Groups can only split. Reapplying an observed distribution set cannot
        // split a group again, even after further refinements. Skip the immutable
        // prefix and revisit the tail in order until the earliest gap finishes.
        if (!ReferenceEquals(_storage, study.Storage.History) || trials.Count < _finishedPrefix
            || (_finishedPrefix > 0 && !_anchor.Matches(trials[_finishedPrefix - 1])))
        {
            // Replay the full list against the existing groups, as before, when
            // a different history has the same study id.
            _finishedPrefix = 0;
            _storage = study.Storage.History;
        }
        for (int i = _finishedPrefix; i < trials.Count; i++)
        {
            var trial = trials[i];
            if (trial.State == TrialState.Complete || (_includePruned && trial.State == TrialState.Pruned))
                _searchSpace.AddDistributions(trial.Distributions);
            if (i == _finishedPrefix && trial.State.IsFinished())
            {
                _anchor = TrialAnchor.Of(trial);
                _finishedPrefix++;
            }
        }

        return _searchSpace.DeepCopy(sortKeys);
    }
}
