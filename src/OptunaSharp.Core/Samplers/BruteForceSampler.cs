using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers;

/// <summary>
///     Sampler that performs exhaustive search over the define-by-run search space.
///     Port of <c>optuna/samplers/_brute_force.py: BruteForceSampler</c> (experimental since 3.1.0).
///
///     <para>This sampler performs exhaustive search on the defined search space. Each suggestion
///     builds a tree over the trials observed so far — each internal node is a parameter and its
///     children are keyed by the parameter's candidate values (internal repr); a root-to-leaf path
///     is one complete <c>params</c> — then samples an unexplored branch, blending exact-uniform
///     with flat-uniform weighting to prevent starvation of unexplored branches. It stops the study
///     (internally invoking <see cref="Study.Stop" />) once the space is exhausted.</para>
/// </summary>
/// <example>
///     <code>
///     double Objective(Trial trial)
///     {
///         var c = trial.SuggestCategorical("c", new CategoricalChoice[] { "float", "int" }).Value as string;
///         if (c == "float")
///             return trial.SuggestFloat("x", 1, 3, step: 0.5);
///         long a = trial.SuggestInt("a", 1, 3);
///         long b = trial.SuggestInt("b", a, 3);
///         return a + b;
///     }
///
///     var study = Optuna.CreateStudy(sampler: new BruteForceSampler());
///     study.Optimize(Objective);
///     </code>
/// </example>
/// <remarks>
///     The defined search space must be finite. Therefore, when using
///     <see cref="FloatDistribution" /> or <see cref="Trial.SuggestFloat(string, double, double, double?, bool)" />,
///     <c>step = null</c> is not allowed (a <see cref="ValueError" /> is raised). The sampler may fail
///     to try the entire search space when the suggestion ranges or parameters are changed in the
///     same <see cref="Study" />.
/// </remarks>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.BruteForceSampler.html">Official Optuna BruteForceSampler reference.</seealso>
public class BruteForceSampler : BaseSampler
{
    private readonly LazyRandomState _rng;
    private readonly bool _avoidPrematureStop;

    // Per study: the values this sampler handed to each trial still running, in suggestion order, with their
    // distributions. A value reaches the storage only after its sampler call returns, so a concurrent ask that read the
    // tree in between saw the trial's path one parameter short and could take the same point; the record closes that
    // window. Entries leave with AfterTrial. Guarded by the sampler's monitor, like every hook.
    private readonly PerStudyState<Dictionary<int, OrderedDict<string, (object? Value, BaseDistribution Distribution)>>>
        _pendingChoices = new();

    /// <param name="seed">
    ///     A seed to fix the order of trials as the search order is randomly shuffled. Please note
    ///     that it is not recommended using this option in distributed optimization settings since
    ///     this option cannot ensure the order of trials and may increase the number of duplicate
    ///     suggestions during distributed optimization.
    /// </param>
    /// <param name="avoidPrematureStop">
    ///     If <c>true</c>, the sampler performs a strict exhaustive search. Please note that enabling
    ///     this option may increase the likelihood of duplicate sampling. When this option is not
    ///     enabled (default), the sampler applies a looser criterion for determining when to stop the
    ///     search, which may result in incomplete coverage of the search space.
    /// </param>
    /// <summary>Configures traversal of finite parameter choices discovered while the objective runs.</summary>
    public BruteForceSampler(int? seed = null, bool avoidPrematureStop = false)
    {
        _rng = new LazyRandomState(seed);
        _avoidPrematureStop = avoidPrematureStop;
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
        => new();

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
        => new();

    /// <inheritdoc />
    /// <remarks>
    ///     <para>
    ///         <b>Diverges from Optuna under concurrent asks</b> (<c>[Misaligned]</c>, owner's decision 2026-11-08):
    ///         a point another running trial holds is never handed out again, in either mode. Optuna's default mode
    ///         already prefers points nobody runs but reads running trials from the storage, one parameter late; its
    ///         strict mode (<c>avoidPrematureStop: true</c>) hands running points out again on purpose, so that a dead
    ///         worker's point still gets evaluated. Measured before the change with 8 trials asked at once: 3-8
    ///         repeats per 88 trials of a 90-point space in strict mode, 0-1 in the default mode.
    ///     </para>
    ///     <para>
    ///         How: the values handed to each running trial are recorded, so the tree holds every running path as far
    ///         as it is chosen, and a running trial whose path ends above a branch counts as taking one of that branch's
    ///         points (<c>TreeNodeBase.CountFreeUnexplored</c>). A trial enters a branch only while it has a
    ///         point left for it, and re-evaluates a finished point only when no branch has an unexplored one. An
    ///         unexpanded branch counts as one point, so near the end of the space, when running trials hold nearly
    ///         every unexplored point, a trial may re-evaluate a finished point while one is still free.
    ///     </para>
    ///     <para>
    ///         Footgun: in strict mode, a point whose worker died is no longer re-run by another worker; once it is the
    ///         only unexplored point, asks receive finished points until the dead trial is failed (by a heartbeat, or
    ///         by hand) and its point is free again. A sequential run has no other running trial and is unchanged.
    ///     </para>
    /// </remarks>
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        var (trials, currentIdx) = GetNonWaitingTrialsAndCurrentTrialIndex(study, trial.Number);
        trials.RemoveAt(currentIdx);
        var pending = _pendingChoices.Resolve(study, static () => new());
        // The current trial was removed above. Its own pending choices cannot
        // modify any other path, which avoids a full scan on sequential asks.
        if (pending.Count != 1 || !pending.ContainsKey(trial.Number))
            WithPendingChoices(trials, pending);
        var tree = new TreeNode();
        var cArgs = ArgsForDistribution(paramDistribution);
        tree.Expand(paramName, cArgs);
        // Populating must happen after the initialization above to prevent `tree` from being
        // initialized as an empty graph, which is created with n_jobs > 1 where we get
        // trials[i].params = {} for some i.
        PopulateTree(tree, trials, trial.Params);
        double paramVal;
        // Both modes prefer branches with an unexplored point that no running trial holds or will take. Optuna's strict
        // mode weighed running points as unexplored here and could pick one, and both of its modes counted a point as
        // free while a trial still choosing toward it (its path ending higher up) was about to take it: at 8 asks at
        // once, 2 of 120 runs over a 90-point space still ended two trials on one point. Sequentially no trial runs, so
        // the test and the weights are Optuna's.
        if (tree.HasChildWithFreeUnexplored())
        {
            paramVal = tree.SampleChild(_rng.Rng, excludeRunning: true, netOfRunningTrials: true);
        }
        else
        {
            // Nothing unexplored is free: re-evaluate a point no running trial holds, choosing only among branches that
            // still have one (a branch whose points are all held would force this trial onto one of them a parameter
            // later); sequentially every branch has one and this is Optuna's choice over all candidates.
            var choices = tree.ChoicesWithAFreeEnd(EnumerateCandidates(cArgs));
            // numpy's choice(choices) with no size/replace/p reduces to choices[randint(0, len)].
            paramVal = choices[(int)NumPyDraws.RandInt(_rng.Rng, 0, choices.Count)];
        }

        object? external = paramDistribution.ToExternalRepr(paramVal);
        if (!pending.TryGetValue(trial.Number, out var chosen))
            pending[trial.Number] = chosen = new OrderedDict<string, (object?, BaseDistribution)>();
        chosen[paramName] = (external, paramDistribution);
        return external;
    }

    /// <summary>
    ///     Adds to each running trial the values this sampler handed it that the storage does not hold yet, so the tree
    ///     sees every running trial's path as far as it has been chosen.
    /// </summary>
    /// <param name="trials">The study's non-waiting trials; running ones with pending values are replaced by copies.</param>
    /// <param name="pending">This study's record of handed-out values, keyed by trial number.</param>
    private static void WithPendingChoices(
        List<FrozenTrial> trials, Dictionary<int, OrderedDict<string, (object? Value, BaseDistribution Distribution)>> pending)
    {
        if (pending.Count == 0)
            return;
        for (int i = 0; i < trials.Count; i++)
        {
            FrozenTrial t = trials[i];
            if (t.State != TrialState.Running || !pending.TryGetValue(t.Number, out var chosen))
                continue;

            OrderedDict<string, object?>? @params = null;
            OrderedDict<string, BaseDistribution>? distributions = null;
            foreach (var (name, (value, distribution)) in chosen)
            {
                if (t.Params.ContainsKey(name))
                    continue;
                // Copied on the first missing value only: the storage's record is shared and read-only.
                @params ??= new OrderedDict<string, object?>(t.Params);
                distributions ??= new OrderedDict<string, BaseDistribution>(t.Distributions);
                @params[name] = value;
                distributions[name] = distribution;
            }

            if (@params is not null)
                trials[i] = FrozenTrial.CreateTrial(state: TrialState.Running, @params: @params, distributions: distributions);
        }
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.RuntimeError">The search tree is exhausted and Study.Stop is invoked outside Study.Optimize.</exception>
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        bool excludeRunning = !_avoidPrematureStop;
        // The trial is finished: its path is in the storage now, and it holds no running point any more.
        var pending = _pendingChoices.Resolve(study, static () => new());
        pending.Remove(trial.Number);
        var (trials, currentIdx) = GetNonWaitingTrialsAndCurrentTrialIndex(study, trial.Number);
        WithPendingChoices(trials, pending);
        // Set current trial as complete.
        trials[currentIdx] = FrozenTrial.CreateTrial(
            state: state, values: values, @params: trial.ParamsDict, distributions: trial.DistributionsDict);

        // This routine checks whether any existing branch of the current trial is expandable
        // (unexplored). For example, if `params={"a": 1, "b": 2, "c": 3}`, we first check whether
        // all possible params represented by `{"a": 1, "b": 2} | X` exist. If there is any
        // unexplored `X` based on the search space, we still need to evaluate such `X`, so the study
        // does not have to be stopped yet. This search is much faster compared to a full tree build
        // because there are much fewer trials among all that take `{"a": 1, "b": 2}`. If such `X` is
        // already exhaustively searched, the condition is relaxed to `{"a": 1} | X`.
        var @params = trial.ParamsDict.ShallowClone();
        while (@params.Count > 0)
        {
            @params.RemoveAt(@params.Count - 1);
            var tree = new TreeNode();
            PopulateTree(tree, trials, @params);
            if (tree.IsAnyExpandable(excludeRunning))
                return;
        }

        study.Stop();
    }

    /// <summary>Python <c>_get_non_waiting_trials_and_current_trial_index</c>.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="currentTrialNumber">Public number identifying the current trial within the history.</param>
    /// <returns>Non-waiting trial snapshots and the position of the current trial.</returns>
    /// <exception cref="System.InvalidOperationException">The current trial is absent from non-waiting storage history.</exception>
    private static (List<FrozenTrial> Trials, int CurrentIndex) GetNonWaitingTrialsAndCurrentTrialIndex(
        Study study, int currentTrialNumber)
    {
        // We directly query the storage to get trials here instead of study.GetTrials, since some
        // pruners such as HyperbandPruner use the study transformed to filter trials.
        var states = new[] { TrialState.Complete, TrialState.Pruned, TrialState.Running, TrialState.Fail };
        var trials = study.Storage.GetAllTrials(study.StudyId, deepcopy: false, states: states);
        // `trials` is fetched by shallow copy, so removal or element replacement are safe operations.
        for (int i = 1; i <= trials.Count; i++)
        {
            // The current trial can be found at the later part for almost all cases.
            var t = trials[trials.Count - i];
            if (t.Number == currentTrialNumber)
                return (trials, trials.Count - i);
        }

        throw new InvalidOperationException("Should not reach");
    }

    /// <summary>Python <c>BruteForceSampler._populate_tree</c> — populate <paramref name="tree" /> under
    /// <paramref name="params" /> from the given trials.</summary>
    /// <param name="tree">Search tree being populated from observed objective paths.</param>
    /// <param name="trials">Trial history available to the operation, in its existing order.</param>
    /// <param name="params">External parameter values recorded along the objective path.</param>
    private static void PopulateTree(
        TreeNode tree, List<FrozenTrial> trials, IReadOnlyDictionary<string, object?> @params)
    {
        // name -> choices when categorical, else null (mirrors Optuna's cat_internal_repr_cache,
        // where the else branch stores an empty dict that reads as "not categorical").
        var catCache = new Dictionary<string, IReadOnlyList<CategoricalChoice>?>();

        var nonNanParams = new List<KeyValuePair<string, object?>>();
        var nanParamNames = new List<string>();
        bool hasPrefix = @params.Count != 0;
        foreach (var kv in @params)
        {
            if (IsNan(kv.Value))
                nanParamNames.Add(kv.Key);
            else
                nonNanParams.Add(kv);
        }

        // One path buffer serves every trial (plan 15): AddPath walks a path once and keeps nothing of it, so each trial's
        // path can overwrite the previous one. A list per trial was most of what a rebuild allocated, and a study rebuilds
        // the tree once per sampled parameter and per finished trial.
        var trialPath = new List<(string Name, ChoicesArgs Args, double Value)>();

        // Each new node used to enumerate its parameter's candidates again: Python-faithful decimal arithmetic (a float
        // repr, a decimal parse and a correctly rounded conversion per candidate) about a thousand times per rebuild,
        // for the handful of progressions a study has. One list per exact progression serves the whole rebuild (plan 15).
        var candidatesCache = new CandidateCache();

        // Reuse the path descriptors across adjacent rows with the same
        // numerical schema. Always reread the values, including repeated paths.
        OrderedDict<string, BaseDistribution>? numericSchema = null;
        bool TryRefreshValues(OrderedDict<string, BaseDistribution> schema,
            OrderedDict<string, object?> values)
        {
            if (numericSchema is null || trialPath.Count != schema.Count)
                return false;
            var path = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(trialPath);
            for (int i = 0; i < path.Length; i++)
            {
                var (name, distribution) = schema.GetAt(i);
                var value = values.GetAt(i);
                if (!ReferenceEquals(name, path[i].Name) || !ReferenceEquals(name, value.Key) ||
                    !ReferenceEquals(distribution, numericSchema.GetAt(i).Value))
                    return false;
                if (value.Value is long integer)
                    path[i].Value = integer;
                else if (value.Value is double real)
                    path[i].Value = real;
                else
                    return false;
            }
            return true;
        }

        List<(string Name, ChoicesArgs Args, double Value)> GetTrialPath(FrozenTrial trial)
        {
            var trialParams = trial.Params;
            // Avoid boxing the dictionary enumerator once per matching trial per rebuild.
            // Compact records keep their read-only view.
            if (trial.Distributions is OrderedDict<string, BaseDistribution> ordered
                && trialParams is OrderedDict<string, object?> values && ordered.Count == values.Count)
            {
                if (TryRefreshValues(ordered, values))
                    return trialPath;
                trialPath.Clear();
                numericSchema = hasPrefix ? null : ordered;
                for (int i = 0; i < ordered.Count; i++)
                {
                    var (name, dist) = ordered.GetAt(i);
                    if (hasPrefix && @params.ContainsKey(name))
                        continue;
                    // In-memory suggestions append the same name to both dictionaries.
                    // Imported records may order them differently, so check before pairing.
                    var entry = values.GetAt(i);
                    AddStep(name, dist, ReferenceEquals(entry.Key, name) ? entry.Value : values[name]);
                }
            }
            else
            {
                numericSchema = null;
                trialPath.Clear();
                foreach (var (name, dist) in trial.Distributions)
                    if (!hasPrefix || !@params.ContainsKey(name))
                        AddStep(name, dist, trialParams[name]);
            }

            void AddStep(string name, BaseDistribution dist, object? paramVal)
            {
                if (!catCache.TryGetValue(name, out var choicesOrNull))
                {
                    choicesOrNull = dist is CategoricalDistribution cd ? cd.Choices : null;
                    catCache[name] = choicesOrNull;
                }

                if (choicesOrNull is not null)
                {
                    numericSchema = null;
                    // most likely param_val is nan when the cache lookup misses.
                    double value = CategoricalInternalRepr(choicesOrNull, paramVal) ?? dist.ToInternalRepr(paramVal);
                    trialPath.Add((name, new ChoicesArgs(0, choicesOrNull.Count - 1, 1, isInt: true), value));
                }
                else
                {
                    ChoicesArgs args;
                    if (dist is IntDistribution id)
                        args = new ChoicesArgs(id.Low, id.High, id.Step, isInt: true);
                    else
                    {
                        var fd = (FloatDistribution)dist;
                        args = new ChoicesArgs(fd.Low, fd.High, fd.Step, isInt: false);
                    }

                    PyFloat.TryConvert(paramVal, out double numeric);
                    trialPath.Add((name, args, numeric));
                }
            }

            return trialPath;
        }

        foreach (var trial in trials)
        {
            if (hasPrefix)
            {
                var trialParams = trial.Params;
                // nonnan_params_items <= trial_params.items() (Python dict_items subset).
                bool isSubset = true;
                for (int i = 0; i < nonNanParams.Count; i++)
                {
                    var kv = nonNanParams[i];
                    object? existing;
                    // Most trials suggest the same prefix in order. A different
                    // order, omitted parameter or compact record still uses lookup.
                    if (trialParams is OrderedDict<string, object?> ordered && i < ordered.Count
                        && ReferenceEquals(ordered.GetAt(i).Key, kv.Key))
                        existing = ordered.GetAt(i).Value;
                    else if (!trialParams.TryGetValue(kv.Key, out existing))
                    {
                        isSubset = false;
                        break;
                    }
                    if (kv.Value is long integer && existing is long other
                        ? integer != other : !PyJson.ValueEquals(kv.Value, existing))
                    {
                        isSubset = false;
                        break;
                    }
                }
                if (!isSubset)
                    continue;

                // all(_is_nan(trial_params.get(p)) for p in nan_param_names).
                bool allNan = true;
                foreach (var p in nanParamNames)
                {
                    trialParams.TryGetValue(p, out var existing);  // dict.get(p) -> null when absent.
                    if (!IsNan(existing))
                    {
                        allNan = false;
                        break;
                    }
                }
                if (!allNan)
                    continue;
            }

            tree.AddPath(GetTrialPath(trial), candidatesCache, trial.State.IsFinished());
        }
    }

    /// <summary>The <c>choices_args</c> triple for the current trial's distribution.</summary>
    /// <param name="paramDistribution">Distribution defining the parameter domain and external representation.</param>
    /// <returns>A finite-choice progression descriptor for the supported distribution.</returns>
    /// <exception cref="System.InvalidOperationException">The distribution is not one of the supported finite distribution types.</exception>
    private static ChoicesArgs ArgsForDistribution(BaseDistribution paramDistribution) => paramDistribution switch
    {
        CategoricalDistribution cd => new ChoicesArgs(0, cd.Choices.Count - 1, 1, isInt: true),
        IntDistribution id => new ChoicesArgs(id.Low, id.High, id.Step, isInt: true),
        FloatDistribution fd => new ChoicesArgs(fd.Low, fd.High, fd.Step, isInt: false),
        _ => throw new InvalidOperationException("Should not reach."),
    };

    /// <summary>
    ///     Python <c>{c: i for i, c in enumerate(dist.choices)}.get(param_val)</c>: the (last) index
    ///     of a choice Python-equal to <paramref name="paramVal" />, or <c>null</c> when none match
    ///     (e.g. <paramref name="paramVal" /> is NaN, since <c>nan != nan</c>).
    /// </summary>
    /// <param name="choices">Categorical choices in distribution order.</param>
    /// <param name="paramVal">External categorical value whose last equal choice identifies the dictionary-backed branch.</param>
    /// <returns>The last matching categorical choice index, or null when the value is absent; duplicate-equal choices follow Python dictionary overwrite order.</returns>
    private static double? CategoricalInternalRepr(IReadOnlyList<CategoricalChoice> choices, object? paramVal)
    {
        object? raw = paramVal is CategoricalChoice cc ? cc.Value : paramVal;
        int? found = null;
        for (int i = 0; i < choices.Count; i++)
        {
            // Equal keys collapse in Python's dict comprehension (last write wins), so keep the last.
            if (PyJson.ValueEquals(choices[i].Value, raw))
                found = i;
        }

        return found;
    }

    /// <summary>Python <c>_is_nan</c>: <c>isinstance(v, Real) and math.isnan(float(v))</c>.</summary>
    /// <param name="v">Boxed value to inspect for floating-point NaN.</param>
    /// <returns>True when the boxed value is a floating-point NaN.</returns>
    private static bool IsNan(object? v)
    {
        object? x = v is CategoricalChoice cc ? cc.Value : v;
        return x is double d && double.IsNaN(d) || x is float f && float.IsNaN(f);
    }

    /// <summary>
    ///     <see cref="EnumerateCandidates" /> through a cache keyed by the progression's exact bits (low, high, whether a step
    ///     is given, the step, and whether it is an integer progression): enumerated once, then the same list returned to
    ///     every later caller with the same key.
    /// </summary>
    /// <param name="args">The progression to enumerate.</param>
    /// <param name="cache">The cache, owned by one tree rebuild on one thread.</param>
    /// <returns>The candidates, the very list an earlier call with an equal key returned; callers only read it.</returns>
    /// <exception cref="NumSharp.ValueError">The progression has no step (nothing is cached, so every call throws alike).</exception>
    /// <remarks>
    ///     The key compares bits, not values: <see cref="ChoicesArgs.Equals(ChoicesArgs)" /> treats -0.0 as 0.0 and
    ///     ignores <c>IsInt</c>, and a cache must never hand one progression's list to another that could enumerate
    ///     differently. <see cref="EnumerateCandidates" /> is deterministic, so a cached list holds what a fresh call
    ///     returns.
    /// </remarks>
    internal static List<double> CandidatesFor(ChoicesArgs args, Dictionary<(long, long, bool, long, bool), List<double>> cache)
    {
        var key = (BitConverter.DoubleToInt64Bits(args.Low), BitConverter.DoubleToInt64Bits(args.High),
            args.Step.HasValue, BitConverter.DoubleToInt64Bits(args.Step ?? 0.0), args.IsInt);
        if (!cache.TryGetValue(key, out var candidates))
        {
            candidates = EnumerateCandidates(args);
            cache[key] = candidates;
        }
        return candidates;
    }

    /// <summary>One ordered lookup per exact progression during a tree rebuild.</summary>
    private sealed class CandidateCache
    {
        private readonly Dictionary<(long, long, bool, long, bool), List<double>> _progressions = new();
        private readonly Dictionary<List<double>, OrderedDict<double, byte>> _indices = new();

        /// <summary>Caches an ordered membership index for a numeric candidate progression.</summary>
        /// <param name="args">Distribution arguments identifying the progression.</param>
        /// <returns>The index shared by queries for the same cached candidate list.</returns>
        internal OrderedDict<double, byte> GetIndex(ChoicesArgs args)
        {
            // CandidatesFor returns the same list instance for the same bitwise key.
            var values = CandidatesFor(args, _progressions);
            if (!_indices.TryGetValue(values, out var index))
                _indices.Add(values, index = Index(values));
            return index;
        }

        /// <summary>
        ///     Indexes distinct numerical candidates without moving equal values that recur after conversion.
        /// </summary>
        /// <param name="values">Candidate values in enumeration order.</param>
        /// <returns>An ordered set represented by dictionary keys in first-occurrence order.</returns>
        internal static OrderedDict<double, byte> Index(List<double> values)
        {
            // The indexer preserves the original first insertion position when
            // distinct integer or decimal candidates convert to the same double.
            var index = new OrderedDict<double, byte>(values.Count);
            foreach (double value in values)
                index[value] = 0;
            return index;
        }
    }

    /// <summary>
    ///     Port of <c>optuna/samplers/_brute_force.py: _enumerate_candidates</c>. The ordered,
    ///     uniformly-spaced set of candidate values for one parameter (the children keys of a node).
    /// </summary>
    /// <remarks>
    ///     Float progressions run in .NET <c>decimal</c> where Python uses <c>Decimal</c>. They agree for ordinary
    ///     ranges; a bound or step whose shortest repr needs more than 28 decimal places (a 17-digit value below about
    ///     <c>1e-11</c>), or lies below <c>1e-28</c>, can give one candidate more or less (QA-62:
    ///     <c>(2.942974008882182e-14, 5.614297400888218e-13, step 2e-15)</c> lists 267 values, Optuna 266). A kept
    ///     difference, the owner's decision of 2026-11-12; <see cref="Distributions.FloatDistribution" /> lists the
    ///     cases.
    /// </remarks>
    /// <exception cref="ValueError">When <c>step</c> is <c>null</c> (the search space would be infinite).</exception>
    /// <param name="args">Finite numerical progression descriptor.</param>
    /// <returns>All internal numerical choices of the finite progression.</returns>
    /// <exception cref="System.FormatException">A floating endpoint or step is NaN or infinity and cannot be represented as a decimal.</exception>
    /// <exception cref="System.OverflowException">A floating endpoint, step, or progression addition exceeds the decimal representation range.</exception>
    internal static List<double> EnumerateCandidates(ChoicesArgs args)
    {
        if (args.Step is null)
            throw new ValueError(
                "FloatDistribution.step must be given for BruteForceSampler" +
                " (otherwise, the search space will be infinite).");

        var result = new List<double>();
        if (args.IsInt)
        {
            // range(low, high + 1, step)
            long low = (long)args.Low, high = (long)args.High, step = (long)args.Step.Value;
            for (long v = low; v <= high; v += step)
                result.Add(v);
        }
        else
        {
            // Decimal arithmetic on the shortest reprs, exactly as Python does.
            decimal low = decimal.Parse(PythonRepr.FloatRepr(args.Low), NumberStyles.Float, CultureInfo.InvariantCulture);
            decimal high = decimal.Parse(PythonRepr.FloatRepr(args.High), NumberStyles.Float, CultureInfo.InvariantCulture);
            decimal step = decimal.Parse(PythonRepr.FloatRepr(args.Step.Value), NumberStyles.Float, CultureInfo.InvariantCulture);
            while (low <= high)
            {
                // Python's `Decimal` yields +0.0 at a zero crossing, but .NET's `decimal` keeps a
                // negative sign there (`-0.5m + 0.5m` -> -0.0 on cast). `+ 0.0` maps -0.0 to +0.0
                // and is a no-op for every other value, restoring bit-parity (and consistent
                // double keys, since .NET treats -0.0 and +0.0 as distinct dictionary keys). The conversion itself
                // must be correctly rounded like Python's float(Decimal); (double)decimal put 7% of candidates one
                // ULP off (QA-11).
                result.Add(PyNumbers.DecimalToDouble(low) + 0.0);
                low += step;
            }
        }

        return result;
    }

    /// <summary>
    ///     Python-repr of an enumerated candidate sequence for the search-space-mismatch error.
    ///     The reference prints <c>choices_old = list(self.children)</c> (a list, <c>[...]</c>) but
    ///     <c>choices_new = _enumerate_candidates(...)</c> (a tuple, <c>(...)</c>), so the two sides
    ///     bracket differently.
    /// </summary>
    /// <param name="args">Finite numerical progression descriptor.</param>
    /// <param name="asTuple">Whether diagnostics use tuple delimiters instead of list delimiters.</param>
    /// <returns>A Python-style list or tuple representation of the progression.</returns>
    private static string FormatCandidates(ChoicesArgs args, bool asTuple)
    {
        var candidates = EnumerateCandidates(args);
        var parts = (args.IsInt
            ? candidates.Select(v => ((long)v).ToString(CultureInfo.InvariantCulture))
            : candidates.Select(PythonRepr.FloatRepr)).ToList();
        if (!asTuple)
            return "[" + string.Join(", ", parts) + "]";
        // Python tuple repr: `()`, `(a,)`, `(a, b, ...)`.
        return parts.Count == 1 ? $"({parts[0]},)" : "(" + string.Join(", ", parts) + ")";
    }

    /// <summary>Python <c>!=</c> on the optional <c>choices_args</c> tuples (<c>None == None</c>).</summary>
    /// <param name="a">First finite-choice progression descriptor.</param>
    /// <param name="b">Second finite-choice progression descriptor.</param>
    /// <returns>True if both nullable progression descriptors agree.</returns>
    private static bool ArgsEqual(ChoicesArgs? a, ChoicesArgs? b)
        => a is null || b is null ? a is null && b is null : a.Value.Equals(b.Value);

    /// <summary>NumPy <c>searchsorted(cdf, v, side='right')</c> for an ascending array (bisect right).</summary>
    /// <param name="a">First numerical array operand.</param>
    /// <param name="v">Scalar operand used in the comparison or numerical transformation.</param>
    /// <returns>The insertion position after all entries equal to the target.</returns>
    private static int BisectRight(ReadOnlySpan<double> a, double v)
    {
        int lo = 0, hi = a.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (v < a[mid])
                hi = mid;
            else
                lo = mid + 1;
        }

        return lo;
    }

    /// <summary>
    ///     A <c>(low, high, step)</c> triple driving one parameter's candidate enumeration.
    ///     <see cref="IsInt" /> records whether the triple is integer-typed (Python's
    ///     <c>isinstance(low, int) and ...</c>) — it selects <c>range</c> vs. <c>Decimal</c>
    ///     enumeration. Equality is by numeric value only, matching Python tuple <c>==</c>.
    /// </summary>
    internal readonly struct ChoicesArgs : IEquatable<ChoicesArgs>
    {
        /// <summary>Lower endpoint of the represented numerical domain.</summary>
        internal readonly double Low;
        /// <summary>Upper endpoint of the represented numerical domain.</summary>
        internal readonly double High;
        /// <summary>Quantization spacing; null or zero denotes an unquantized domain where supported.</summary>
        internal readonly double? Step;
        /// <summary>Whether finite choices are converted back to integer values.</summary>
        internal readonly bool IsInt;

        /// <summary>Stores the arithmetic progression describing a finite numerical search-space branch.</summary>
        /// <param name="low">Lower endpoint of the numerical domain.</param>
        /// <param name="high">Upper endpoint of the numerical domain.</param>
        /// <param name="step">Positive spacing between adjacent quantized numerical values.</param>
        /// <param name="isInt">Whether finite numerical values are represented externally as integers.</param>
        internal ChoicesArgs(double low, double high, double? step, bool isInt)
        {
            Low = low;
            High = high;
            Step = step;
            IsInt = isInt;
        }

        /// <summary>Tests whether finite-choice progression descriptors have matching endpoints, spacing, and numeric kind.</summary>
        /// <param name="other">Second finite-choice progression descriptor.</param>
        /// <returns>True when all finite-choice descriptor fields compare equal.</returns>
        public bool Equals(ChoicesArgs other)
        {
            bool stepEqual = Step is null && other.Step is null
                || Step is not null && other.Step is not null && Step.Value == other.Step.Value;
            return Low == other.Low && High == other.High && stepEqual;
        }

        /// <inheritdoc />
        public override bool Equals(object? obj) => obj is ChoicesArgs other && Equals(other);

        /// <inheritdoc />
        public override int GetHashCode() => HashCode.Combine(Low, High, Step);
    }

    /// <summary>Python <c>_UnexpandedTreeNode</c> / <c>_TreeNode</c> common surface.</summary>
    private abstract class TreeNodeBase
    {
        // `is_running` is exposed on both node kinds; only running `_TreeNode`s ever set it.
        /// <summary>Whether the branch is currently assigned to an unfinished evaluation.</summary>
        internal bool IsRunning;

        /// <summary>Tests whether a search-tree subtree still contains eligible unexplored choices.</summary>
        /// <param name="excludeRunning">Whether subtrees assigned to running evaluations are excluded from traversal.</param>
        /// <returns>True when at least one eligible unexplored descendant exists.</returns>
        internal abstract bool IsAnyExpandable(bool excludeRunning);

        /// <summary>Counts eligible unexplored choices below a search-tree node.</summary>
        /// <param name="excludeRunning">Whether subtrees assigned to running evaluations are excluded from traversal.</param>
        /// <returns>The number of eligible unexplored descendants.</returns>
        internal abstract int CountUnexpanded(bool excludeRunning);

        /// <summary>
        ///     The unexplored points below this node that no running trial holds or will take: each running trial whose
        ///     known path ends at an internal node is still choosing below it and takes one of its points, so it is
        ///     subtracted there. An unexpanded branch counts as one point.
        /// </summary>
        /// <remarks>
        ///     <see cref="CountUnexpanded" /> skips a running trial only where its path ends at an unexpanded node, so
        ///     the last free point below a trial that is still choosing looked free to every concurrent ask, and two
        ///     trials could end on it. With no trial running the two counts agree, so a sequential run weighs its
        ///     choices exactly as Optuna does.
        /// </remarks>
        /// <returns>The free unexplored points, never negative.</returns>
        internal abstract int CountFreeUnexplored();

        /// <summary>
        ///     The points below this node, unexplored or finished, that no running trial holds or will take: the points a
        ///     trial can end on without sharing it with a running trial (a finished point can be evaluated again once).
        /// </summary>
        /// <returns>The free points, never negative; every point when no trial runs.</returns>
        internal abstract int CountFreeEnds();
    }

    /// <summary>
    ///     Port of <c>_UnexpandedTreeNode</c>. A shared sentinel that avoids the initialization
    ///     overhead of a full <see cref="TreeNode" /> until the branch is actually expanded.
    /// </summary>
    private sealed class UnexpandedTreeNode : TreeNodeBase
    {
        /// <summary>Shared sentinel representing a child whose search-tree path has not been expanded.</summary>
        internal static readonly UnexpandedTreeNode Instance = new();

        /// <inheritdoc />
        internal override bool IsAnyExpandable(bool excludeRunning) => true;

        /// <inheritdoc />
        internal override int CountUnexpanded(bool excludeRunning) => 1;

        /// <inheritdoc />
        internal override int CountFreeUnexplored() => 1;

        /// <inheritdoc />
        internal override int CountFreeEnds() => 1;
    }

    /// <summary>
    ///     Port of <c>_TreeNode</c>. A node in the brute-force search tree. It is in one of four
    ///     states: <c>Running</c> (<see cref="Children" /> null, <see cref="TreeNodeBase.IsRunning" />
    ///     true), <c>Unexpanded</c> (null, false), <c>Leaf</c> (empty), or <c>Internal</c> (non-empty).
    ///     A path from the root to a terminal node is one complete <c>params</c>.
    /// </summary>
    private sealed class TreeNode : TreeNodeBase
    {
        // A finished point without a running evaluation has no branch-specific state.
        // AddPath replaces this marker before setting any running state on the point.
        private static readonly TreeNode Finished = new() { Children = Array.Empty<TreeNodeBase>() };

        /// <summary>Parameter assigned to this search-tree branch, or null for a terminal path.</summary>
        internal string? ParamName;
        // null => Running or Unexpanded; empty => Leaf; non-empty => Internal.
        // A progression's key order is shared by all its branches. Only the
        // child state differs from branch to branch.
        private OrderedDict<double, byte>? _choices;
        private TreeNodeBase[]? Children;
        /// <summary>Finite numerical progression associated with the expanded branch.</summary>
        internal ChoicesArgs? ChoicesArgsValue;

        /// <summary>Rejects a branch whose parameter name or finite choice progression changed during traversal.</summary>
        /// <param name="paramName">Name of the parameter being suggested or looked up.</param>
        /// <param name="choicesArgs">Finite numerical progression assigned to the branch.</param>
        /// <exception cref="NumSharp.ValueError">An expanded branch is revisited with a different parameter name or choice progression.</exception>
        private void ValidateSearchSpaceConsistency(string? paramName, ChoicesArgs? choicesArgs)
        {
            if (ParamName != paramName)
                throw new ValueError($"param_name mismatch: {ParamName ?? "None"} != {paramName ?? "None"}");
            if (!ArgsEqual(choicesArgs, ChoicesArgsValue))
            {
                string choicesOld = FormatCandidates(ChoicesArgsValue!.Value, asTuple: false);
                string choicesNew = FormatCandidates(choicesArgs!.Value, asTuple: true);
                throw new ValueError($"search_space mismatch in {paramName ?? "None"}: {choicesOld} != {choicesNew}");
            }
        }

        /// <summary>Materializes a branch with one child per finite numerical choice.</summary>
        /// <param name="paramName">Name of the parameter being suggested or looked up.</param>
        /// <param name="choicesArgs">Finite numerical progression assigned to the branch.</param>
        /// <param name="candidatesCache">
        ///     The rebuild's candidate lists by exact progression (see <see cref="CandidatesFor" />), or null to enumerate
        ///     them here.
        /// </param>
        /// <exception cref="NumSharp.ValueError">An expanded branch has incompatible metadata, or its numerical choices are not finite.</exception>
        internal void Expand(
            string? paramName, ChoicesArgs choicesArgs,
            CandidateCache? candidatesCache = null)
        {
            // If the node is unexpanded, expand it. Otherwise, check compatibility.
            if (Children is null)
            {
                ParamName = paramName;
                _choices = candidatesCache is null
                    ? CandidateCache.Index(EnumerateCandidates(choicesArgs))
                    : candidatesCache.GetIndex(choicesArgs);
                Children = new TreeNodeBase[_choices.Count];
                Array.Fill(Children, UnexpandedTreeNode.Instance);
                ChoicesArgsValue = choicesArgs;
            }
            else if (ParamName != paramName || ChoicesArgsValue is not { } known || !known.Equals(choicesArgs))
            {
                ValidateSearchSpaceConsistency(paramName, choicesArgs);
            }
        }

        /// <summary>
        ///     How many running trials' known paths end at this node: trials still choosing below it (an internal node,
        ///     or an unexpanded one whose subtree they alone explore), or re-evaluating this finished point.
        /// </summary>
        internal int RunningEnds;

        /// <summary>Marks a search-tree branch as assigned to a running evaluation.</summary>
        internal void SetRunning()
        {
            IsRunning = true;
            // Counted as well, so a node several running trials share is not taken as having room for one more.
            RunningEnds++;
        }

        /// <summary>
        ///     The candidates whose branch still has a point no running trial holds or will take
        ///     (<see cref="TreeNodeBase.CountFreeEnds" />), or every candidate when none has. Used when nothing unexplored
        ///     is free, so a re-evaluation repeats a finished point rather than share a point another worker evaluates:
        ///     a branch whose every point is held would force the trial onto one of them a parameter later.
        /// </summary>
        /// <param name="candidates">This node's candidate values (internal representation), in enumeration order.</param>
        /// <returns>The candidates to choose from, in enumeration order; all of them when no trial is running.</returns>
        internal List<double> ChoicesWithAFreeEnd(List<double> candidates)
        {
            if (Children is null || Children.Length == 0)
                return candidates;
            var free = new List<double>(candidates.Count);
            foreach (double value in candidates)
            {
                int index = _choices!.IndexOf(value);
                if (index < 0 || Children[index].CountFreeEnds() > 0)
                    free.Add(value);
            }
            return free.Count > 0 ? free : candidates;
        }

        /// <summary>
        ///     Whether some child of this node has an unexplored point that no running trial holds or will take: the
        ///     test for sampling a fresh point rather than re-evaluating a finished one.
        /// </summary>
        /// <remarks>
        ///     The running trials whose path ends at this node itself are not subtracted: they choose this same
        ///     parameter, after or alongside the current trial, and see whatever it takes. Subtracting them made the first
        ///     of several trials asked at once yield the free points to the others and re-evaluate a finished point, while
        ///     the others then found a point to spare. An unexpanded branch counts as one point although it can hold more,
        ///     which only errs toward re-evaluating. With no trial running this is Optuna's
        ///     <see cref="TreeNodeBase.IsAnyExpandable" /> with running branches excluded.
        /// </remarks>
        /// <returns><c>true</c> when the current trial can take an unexplored point no running trial will reach.</returns>
        internal bool HasChildWithFreeUnexplored()
        {
            if (Children is null)
                return false;
            foreach (var child in Children)
                if (child.CountFreeUnexplored() > 0)
                    return true;
            return false;
        }

        /// <inheritdoc />
        internal override int CountFreeUnexplored()
        {
            if (Children is null)
                return IsRunning ? 0 : 1;
            int total = 0;
            foreach (var child in Children)
                total += child.CountFreeUnexplored();
            // Each running trial whose path ends here is still choosing below and will take one of these points.
            return Math.Max(0, total - RunningEnds);
        }

        /// <inheritdoc />
        internal override int CountFreeEnds()
        {
            // An unexpanded node is one point; an empty leaf is a finished one, free to evaluate again unless a running
            // trial does.
            if (Children is null || Children.Length == 0)
                return IsRunning ? 0 : 1;
            int total = 0;
            foreach (var child in Children)
                total += child.CountFreeEnds();
            return Math.Max(0, total - RunningEnds);
        }

        /// <summary>Marks a search-tree path as a finished objective evaluation.</summary>
        internal void SetLeaf()
        {
            if (Children is not null)
                ValidateSearchSpaceConsistency(null, null);
            Children = Finished.Children;
        }

        /// <summary>Add a path (the suggested parameters of one trial) to the tree.</summary>
        /// <param name="trialPath">Ordered parameter names, progression descriptors, and internal values of the objective path.</param>
        /// <param name="candidatesCache">Candidate lists shared by this rebuild.</param>
        /// <param name="finished">Whether to mark a leaf or a running path end.</param>
        /// <exception cref="NumSharp.ValueError">A node on the path has incompatible metadata, or a progression is not finite.</exception>
        internal void AddPath(
            List<(string Name, ChoicesArgs Args, double Value)> trialPath,
            CandidateCache candidatesCache, bool finished)
        {
            var currentNode = this;
            for (int i = 0; i < trialPath.Count; i++)
            {
                var (paramName, choicesArgs, value) = trialPath[i];
                currentNode.Expand(paramName, choicesArgs, candidatesCache);
                var children = currentNode.Children!;
                int index = currentNode._choices!.IndexOf(value);
                if (index < 0)
                    return; // Outside the defined grid.
                var nextNode = children[index];

                if (ReferenceEquals(nextNode, UnexpandedTreeNode.Instance))
                {
                    if (finished && i == trialPath.Count - 1)
                    {
                        children[index] = Finished;
                        return;
                    }
                    children[index] = nextNode = new TreeNode();
                }
                else if (ReferenceEquals(nextNode, Finished))
                {
                    if (finished && i == trialPath.Count - 1)
                        return; // The same finished path again.
                    // A running repeat needs its own counter. A longer path must still fail
                    // the next Expand's consistency check against an existing empty leaf.
                    children[index] = nextNode = new TreeNode { Children = Finished.Children };
                }
                currentNode = (TreeNode)nextNode;
            }

            if (finished)
                currentNode.SetLeaf();
            else
                currentNode.SetRunning();
        }

        /// <inheritdoc />
        internal override bool IsAnyExpandable(bool excludeRunning)
        {
            if (Children is null)
                return !excludeRunning || !IsRunning;
            foreach (var child in Children)
            {
                if (child.IsAnyExpandable(excludeRunning))
                    return true;
            }

            return false;
        }

        /// <inheritdoc />
        internal override int CountUnexpanded(bool excludeRunning)
        {
            // Count the number of unexpanded nodes in the subtree.
            if (Children is null)
                return excludeRunning && IsRunning ? 0 : 1;
            int total = 0;
            foreach (var child in Children)
                total += child.CountUnexpanded(excludeRunning);
            return total;
        }

        /// <summary>Chooses a child with probability proportional to its eligible unexplored descendants.</summary>
        /// <param name="rng">Random stream whose draw order is shared with the reference algorithm.</param>
        /// <param name="excludeRunning">Whether subtrees assigned to running evaluations are excluded from traversal.</param>
        /// <param name="netOfRunningTrials">
        ///     Whether to weigh each child by its unexplored points net of the running trials still choosing toward them
        ///     (<see cref="TreeNodeBase.CountFreeUnexplored" />) instead of <see cref="TreeNodeBase.CountUnexpanded" />.
        ///     The two agree when no trial runs, so the draw, and Optuna parity, is unchanged then. The caller must know
        ///     some child has a free point, or every weight is zero.
        /// </param>
        /// <returns>The internal parameter value identifying the selected child.</returns>
        internal double SampleChild(NumPyRandom rng, bool excludeRunning, bool netOfRunningTrials = false)
        {
            // The array stores the children in candidate order. Reuse one row
            // for counts, weights and the CDF. Each positive count contributes exactly 1 to
            // the flat sum, so even the largest possible child count is exactly representable.
            var children = Children!;
            int n = children.Length;
            Span<double> row = n <= 128 ? stackalloc double[n] : new double[n];
            int positive = 0;
            bool preferIdle = false;
            int position = 0;
            foreach (var child in children)
            {
                int count = netOfRunningTrials
                    ? child.CountFreeUnexplored()
                    : child.CountUnexpanded(excludeRunning);
                row[position++] = count;
                if (count > 0)
                {
                    positive++;
                    preferIdle |= !child.IsRunning;
                }
            }

            // Keep both divisions, the blend, the pairwise normalization and NumPy's
            // sequential cumsum in the same order. Only the intermediate arrays go away.
            const double alpha = 0.5;
            double countsSum = MathUtil.PairwiseSum(row);
            for (int i = 0; i < n; i++)
            {
                double exact = row[i] / countsSum;
                double flat = (row[i] > 0 ? 1.0 : 0.0) / positive;
                row[i] = preferIdle && children[i].IsRunning
                    ? 0.0
                    : (1.0 - alpha) * exact + alpha * flat;
            }

            double weightsSum = MathUtil.PairwiseSum(row);
            double acc = 0.0;
            for (int i = 0; i < n; i++)
            {
                acc += row[i] / weightsSum;
                row[i] = acc;
            }
            for (int i = 0; i < n; i++)
                row[i] /= acc;

            // random_sample(): one uniform draw, the value and generator state rng.random_sample(1) gives, read straight
            // from the bit generator instead of through a one-element NumSharp array (2026-12-07 perf pass: an array per
            // draw, each with a finalizer).
            double u = NumPyDraws.Rand(rng);
            return _choices!.GetAt(BisectRight(row, u)).Key;
        }
    }
}
