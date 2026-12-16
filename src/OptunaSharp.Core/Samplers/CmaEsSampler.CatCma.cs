using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.CmaEs;

namespace OptunaSharp.Samplers;

/// <summary>
///     The categorical half of <see cref="CmaEsSampler" /> (an OptunaSharp extension): a search space with categorical
///     parameters is sampled by CatCMA with margin (<see cref="CatCmaWm" />) the way OptunaHub's <c>catcmawm</c>
///     sampler (registry commit 403c2a27) samples it, so the categorical parameters are learned instead of drawn by the
///     independent sampler. <c>learnCategoricals: false</c> turns it off (Optuna's behavior, exactly).
/// </summary>
/// <remarks>
///     <para>
///         <b>Flow, per ask (the reference's).</b> Restore the latest stored CatCMAwM state, or build one from a seed
///         drawn from the sampler's generator while none is stored; when the generation's trials are all complete,
///         tell them and store the new state; draw the trial's seed (<c>randint(1, 2**16) + trial.number</c>), reseed,
///         ask one solution, and stamp the trial with the generation and the raw sample the next tell needs. Every
///         random draw happens in the reference's order, so a seeded study is the reference's trial for trial.
///     </para>
///     <para>
///         <b>Stored state.</b> The optimizer as cmaes 0.13.1 pickles it (<see cref="CmaPickle.ToHex(CatCmaWm, bool)" />),
///         byte-identical to Python's, in <c>catcmawm:optimizer:{i}</c> chunks; the generation in
///         <c>catcmawm:generation</c>; each trial's raw Gaussian sample in <c>catcmawm:v_raw</c> (when the space has a
///         continuous or integer parameter) and its one-hot categorical sample in <c>catcmawm:c</c>, as JSON lists,
///         the way Optuna's CMA-ES with margin keeps <c>x_for_tell</c>. The reference keeps those samples as numpy
///         arrays in user attributes, which no JSON storage accepts; the names differ for that reason, and so that
///         a study switched between the two modes never reads the other mode's state.
///     </para>
///     <para>
///         <b>The told optimizer stays cached.</b> Unlike Optuna's CMA (whose pickle keeps only half of a covariance
///         that a tell leaves asymmetric), CatCMAwM pickles every attribute whole, so the object that just told equals a
///         fresh restore of the state it stored, bit for bit; keeping it saves one unpickling per generation and changes
///         nothing. Its generator is rewound before every tell (<see cref="CatCmaWm.RewindRng" />), because Python
///         pickles a freshly restored object.
///     </para>
/// </remarks>
public partial class CmaEsSampler
{
    /// <summary>The generation stamp of a trial CatCMA asked.</summary>
    private const string CatAttrKeyGeneration = "catcmawm:generation";

    /// <summary>The key prefix of the stored CatCMAwM pickle's chunks (<c>catcmawm:optimizer:{i}</c>).</summary>
    private const string CatAttrKeyOptimizer = "catcmawm:optimizer";

    /// <summary>A trial's raw Gaussian sample (continuous then integer coordinates), the vector the tell updates from.</summary>
    private const string CatAttrKeyVRaw = "catcmawm:v_raw";

    /// <summary>A trial's one-hot categorical sample, one row of booleans per categorical parameter (padded to the widest).</summary>
    private const string CatAttrKeyC = "catcmawm:c";

    /// <summary>Whether the caller asked for categorical parameters to be learned (the <c>learnCategoricals</c> argument).</summary>
    private readonly bool _learnCategoricals;

    /// <summary>The history CatCMA reads (its own generation stamps and stored states), kept up to date incrementally.</summary>
    private readonly CmaTrialHistory _catHistory;

    /// <summary>
    ///     The CatCMAwM standing for the latest stored state: the one restored from it, or the one that told and stored
    ///     it. Null when nothing is cached. Touched only under the sampler's lock.
    /// </summary>
    private CatCmaWm? _cachedCatOptimizer;

    /// <summary>The trial holding the state <see cref="_cachedCatOptimizer" /> stands for; -1 when nothing is cached.</summary>
    private int _cachedCatHolderTrialId = -1;

    /// <summary>Whether this instance already warned that it leaves the categorical parameters to the independent sampler.</summary>
    private bool _warnedCategoricalsNotLearned;

    /// <summary>
    ///     Whether numeric-only spaces of two or more parameters are CatCMA's too (the <c>catCmaEverySpace</c> argument:
    ///     TraderLab's hybrid's candidate child, CatCMA on every space).
    /// </summary>
    private readonly bool _catCmaEverySpace;

    /// <summary>Whether this instance already warned that a numeric-only space was too large for CatCMA.</summary>
    private bool _warnedNumericSpaceRefused;

    /// <summary>
    ///     How many stored CatCMAwM states this instance deserialized: one in a sequential run (the told optimizer is
    ///     kept), more when other workers store states. Lets the tests assert the cache's contract.
    /// </summary>
    internal int CatRestoreCount { get; private set; }

    /// <summary>
    ///     Whether categorical parameters are learned: requested, and no option CatCMA has no counterpart for (an initial
    ///     point, separable or learning-rate-adapted CMA-ES, a warm start).
    /// </summary>
    private bool LearnsCategoricals
        => _learnCategoricals && _x0 is null && !_useSeparableCma && !_lrAdapt && _sourceTrials is null;

    /// <summary>
    ///     Whether a numeric-only space goes to CatCMA (<c>catCmaEverySpace</c>): two or more parameters (one stays with
    ///     Optuna's CMA-ES, which searches a single dimension where CatCMA's reference refuses it) whose grids CatCMA's
    ///     state can hold; a refused space stays with Optuna's CMA-ES, with a one-time warning.
    /// </summary>
    /// <param name="searchSpace">The relative space, without a categorical parameter.</param>
    /// <returns>True when CatCMA samples it.</returns>
    /// <exception cref="ArgumentException">A distribution that is neither a float nor an integer one.</exception>
    private bool TakesNumericSpace(OrderedDict<string, BaseDistribution> searchSpace)
    {
        if (!_catCmaEverySpace || searchSpace.Count < 2)
            return false;
        if (CatCmaSearchSpace.TryCreate(searchSpace, out _, out string? refusal))
            return true;
        if (!_warnedNumericSpaceRefused)
        {
            _warnedNumericSpaceRefused = true;
            Logger.Warning($"`CmaEsSampler` cannot sample this space with CatCMA: {refusal}. Optuna's CMA-ES samples it.");
        }
        return false;
    }

    /// <summary>
    ///     Samples a search space holding a categorical parameter with CatCMA with margin, as the reference sampler does
    ///     (see the class remarks for the flow and the stored state).
    /// </summary>
    /// <param name="study">The study being sampled.</param>
    /// <param name="trial">The trial being sampled.</param>
    /// <param name="searchSpace">The relative search space, at least one parameter categorical.</param>
    /// <returns>
    ///     The parameters, or an empty dictionary (everything to the independent sampler) before the startup trials, for
    ///     a categorical parameter searched alone, for a space CatCMA cannot hold, and after the space changed shape.
    /// </returns>
    /// <exception cref="ValueError">
    ///     The latest stored state is not a readable cmaes 0.13.1 CatCMAwM pickle, or a trial of the generation being told
    ///     lacks its stored sample or holds a malformed one (a storage edited by hand).
    /// </exception>
    /// <exception cref="KeyNotFoundException">The latest stored state is missing a chunk (a storage edited by hand).</exception>
    private OrderedDict<string, object?> SampleRelativeCatCma(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        RefreshCatHistory(study);
        if (_catHistory.CompletedCount < _nStartupTrials)
            return new OrderedDict<string, object?>();

        // The reference leaves a one-parameter space (here, one categorical parameter alone) to the independent
        // sampler; so does Optuna, which never samples a categorical parameter relatively.
        if (searchSpace.Count == 1)
            return new OrderedDict<string, object?>();

        // InferRelativeSearchSpace already left a refused space's categoricals out; this guards a caller that hands
        // its own space in.
        if (!CatCmaSearchSpace.TryCreate(searchSpace, out CatCmaSearchSpace? space, out _))
            return new OrderedDict<string, object?>();

        CatCmaWm? restored = RestoreCatOptimizer();
        // The seed is drawn only when nothing is restored, as the reference's _init_optimizer draws it, so the
        // sampler's generator advances exactly as Python's does.
        CatCmaWm optimizer = restored ?? new CatCmaWm(
            xSpace: space!.XSpace,
            zSpace: space.ZSpace,
            cSpace: space.CSpace,
            populationSize: _popsize,
            sigma: _sigma0,
            seed: (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 2147483646));

        if (!space!.Fits(optimizer))
        {
            if (_warnIndependentSampling)
            {
                string indName = _independentSampler.GetType().Name;
                Logger.Warning(
                    "`CmaEsSampler` does not support dynamic search space. " +
                    $"`{indName}` is used instead of `CmaEsSampler`.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        // The generation's first population of trials whose stored sample fits this optimizer, in trial order. In a
        // static space that is every trial stamped with the generation, as the reference reads them. Before the first
        // state is stored, though, every trial builds a fresh generation-0 optimizer for the space it saw, so after a
        // dynamic space changed shape the stamp alone mixes samples of two shapes: those cannot be told and are left
        // out (the reference fails the trial on them instead).
        var solutions = new List<(CatCmaWm.Solution Solution, double Value)>(optimizer.PopulationSize);
        foreach (var t in _catHistory.SolutionTrials(optimizer.Generation))
        {
            CatCmaWm.Solution? stored = StoredSolution(t, optimizer);
            if (stored is null)
                continue;
            double y = study.Direction == StudyDirection.Minimize ? t.Value!.Value : -t.Value!.Value;
            solutions.Add((stored, y));
            if (solutions.Count == optimizer.PopulationSize)
                break;
        }

        if (solutions.Count >= optimizer.PopulationSize)
        {
            // Python tells a freshly restored (or freshly built) object, whose generator is still the stored one; an
            // object this instance asked with since must give the stored generator back, or the pickle differs.
            optimizer.RewindRng();
            optimizer.Tell(solutions);

            // Store optimizer. A restored optimizer pickles its kept arrays on the dtype objects unpickling made.
            string optimizerStr = CmaPickle.ToHex(optimizer, restored: restored is not null);
            foreach (var (key, value) in SplitOptimizerStr(optimizerStr, CatAttrKeyOptimizer))
                study.Storage.SetTrialSystemAttr(trial.TrialId, key, value);

            // The told object equals a restore of what it stored (see the class remarks): it answers for this trial's
            // state from the moment the trial completes. If the trial fails instead, the previous holder is the latest
            // again, misses this cache, and is restored, as the reference would.
            _cachedCatOptimizer = optimizer;
            _cachedCatHolderTrialId = trial.TrialId;
        }

        // Caution: optimizer should update its seed value.
        int seed = (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 65536) + trial.Number;
        optimizer.ReseedRng(seed);
        CatCmaWm.Solution solution = optimizer.Ask();

        study.Storage.SetTrialSystemAttr(trial.TrialId, CatAttrKeyGeneration, optimizer.Generation);
        if (solution.VRaw is not null)
            study.Storage.SetTrialSystemAttr(trial.TrialId, CatAttrKeyVRaw, solution.VRaw.Select(v => (object?)v).ToList());
        // A numeric-only space (catCmaEverySpace) has no categorical sample to keep.
        if (solution.C is not null)
            study.Storage.SetTrialSystemAttr(trial.TrialId, CatAttrKeyC, OneHotRows(solution.C));

        return space.Untransform(solution);
    }

    /// <summary>
    ///     The reference's <c>_restore_optimizer</c> for CatCMA: the state stored on the latest completed trial holding
    ///     one, from <see cref="_cachedCatOptimizer" /> when that trial's state is the one cached.
    /// </summary>
    /// <returns>The optimizer, or null when no completed trial stores a CatCMAwM state.</returns>
    /// <exception cref="ValueError">The stored state is not a readable cmaes 0.13.1 CatCMAwM pickle.</exception>
    /// <exception cref="KeyNotFoundException">The stored state is missing a chunk.</exception>
    private CatCmaWm? RestoreCatOptimizer()
    {
        FrozenTrial? holder = _catHistory.LatestStateHolder;
        if (holder is null)
            return null;
        if (_cachedCatOptimizer is not null && _cachedCatHolderTrialId == holder.TrialId)
            return _cachedCatOptimizer;

        var optimizerAttrs = holder.SystemAttrs
            .Where(kv => kv.Key.StartsWith(CatAttrKeyOptimizer, StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key, kv => (string)kv.Value!);
        CatCmaWm restored = CmaPickle.CatCmaWmFromHex(ConcatOptimizerAttrs(optimizerAttrs, CatAttrKeyOptimizer));
        CatRestoreCount++;
        _cachedCatOptimizer = restored;
        _cachedCatHolderTrialId = holder.TrialId;
        return restored;
    }

    /// <summary>
    ///     Brings <see cref="_catHistory" /> up to date, forgetting the cached optimizer when the history started over
    ///     (another study or storage, whose trial ids may repeat this one's).
    /// </summary>
    /// <param name="study">The study being sampled.</param>
    /// <exception cref="KeyError">The study no longer exists in storage.</exception>
    private void RefreshCatHistory(Study study)
    {
        _catHistory.Refresh(study.GetTrialsForSampler(useCache: true), study.Storage, study.StudyId);
        if (_catHistory.WasReset)
        {
            _cachedCatOptimizer = null;
            _cachedCatHolderTrialId = -1;
        }
    }

    /// <summary>
    ///     A trial's solution as the tell needs it: the raw Gaussian sample and the one-hot categorical sample the trial
    ///     stored when it asked (the clipped and discretized values are not read by the tell).
    /// </summary>
    /// <param name="trial">A completed trial stamped with the generation being told.</param>
    /// <param name="optimizer">The optimizer about to tell (for the expected shapes).</param>
    /// <returns>
    ///     The solution, or null when the trial was asked for a space of another shape (a raw sample of another length,
    ///     another number of categorical rows, or rows of another width): a dynamic search space, which the caller skips.
    /// </returns>
    /// <exception cref="ValueError">
    ///     The trial lacks a stored sample, or holds one that is not a list of numbers (or of lists of booleans): a
    ///     storage edited by hand, which no shape explains.
    /// </exception>
    private static CatCmaWm.Solution? StoredSolution(FrozenTrial trial, CatCmaWm optimizer)
    {
        double[]? vRaw = null;
        int nmi = optimizer.NContinuous + optimizer.NInteger;
        if (nmi > 0)
        {
            // A space without a numerical parameter stores no raw sample: its absence is another shape, not damage.
            if (!trial.SystemAttrs.ContainsKey(CatAttrKeyVRaw))
                return null;
            vRaw = StoredList(trial, CatAttrKeyVRaw)
                .Select(v => ToStored(v, trial, CatAttrKeyVRaw, x => Convert.ToDouble(x, CultureInfo.InvariantCulture)))
                .ToArray();
            if (vRaw.Length != nmi)
                return null;
        }
        else if (trial.SystemAttrs.ContainsKey(CatAttrKeyVRaw))
        {
            return null;  // asked for a space with numerical parameters
        }

        IReadOnlyList<int> categories = optimizer.Categories;
        if (categories.Count == 0)
        {
            // A numeric-only space (catCmaEverySpace): a stored one-hot sample would be another shape's.
            return trial.SystemAttrs.ContainsKey(CatAttrKeyC) ? null : new CatCmaWm.Solution(null, null, null, vRaw);
        }
        int kmax = categories.Max();
        if (!trial.SystemAttrs.ContainsKey(CatAttrKeyC))
            return null;  // asked for a space without categoricals
        var rows = StoredList(trial, CatAttrKeyC);
        if (rows.Count != categories.Count)
            return null;
        var c = new bool[categories.Count, kmax];
        for (int i = 0; i < rows.Count; i++)
        {
            // A row is a JSON list of booleans; Convert also takes the 0/1 a storage might hand back as numbers.
            bool[] row = rows[i] is IEnumerable cells and not string
                ? cells.Cast<object?>()
                    .Select(v => ToStored(v, trial, CatAttrKeyC, x => Convert.ToBoolean(x, CultureInfo.InvariantCulture)))
                    .ToArray()
                : throw MalformedSample(trial, CatAttrKeyC, "rows of booleans");
            if (row.Length != kmax)
                return null;
            for (int j = 0; j < kmax; j++)
                c[i, j] = row[j];
        }
        return new CatCmaWm.Solution(null, null, c, vRaw);
    }

    /// <summary>Converts one stored element, reporting a malformed sample instead of a bare conversion error.</summary>
    /// <typeparam name="T">The element's type.</typeparam>
    /// <param name="value">The stored element.</param>
    /// <param name="trial">The trial (for the message).</param>
    /// <param name="key">The attribute (for the message).</param>
    /// <param name="convert">The conversion.</param>
    /// <returns>The converted element.</returns>
    /// <exception cref="ValueError">The element is null or not convertible.</exception>
    private static T ToStored<T>(object? value, FrozenTrial trial, string key, Func<object, T> convert)
    {
        try
        {
            return value is null ? throw new InvalidCastException() : convert(value);
        }
        catch (Exception e) when (e is InvalidCastException or FormatException or OverflowException)
        {
            throw MalformedSample(trial, key, typeof(T) == typeof(bool) ? "booleans" : "numbers");
        }
    }

    /// <summary>Reads a trial's stored sample attribute as a list.</summary>
    /// <param name="trial">The trial.</param>
    /// <param name="key">The attribute.</param>
    /// <returns>Its elements.</returns>
    /// <exception cref="ValueError">The attribute is missing or not a list.</exception>
    private static List<object?> StoredList(FrozenTrial trial, string key)
        => trial.SystemAttrs.TryGetValue(key, out object? value) && value is IEnumerable items and not string
            ? items.Cast<object?>().ToList()
            : throw MalformedSample(trial, key, "a list");

    /// <summary>The error for a trial whose stored CatCMA sample cannot be told.</summary>
    /// <param name="trial">The trial.</param>
    /// <param name="key">The attribute.</param>
    /// <param name="expected">What the attribute should hold.</param>
    /// <returns>The exception to throw.</returns>
    private static ValueError MalformedSample(FrozenTrial trial, string key, string expected)
        => new(string.Create(CultureInfo.InvariantCulture,
            $"Trial #{trial.Number} was asked by CmaEsSampler's CatCMA but its system attribute `{key}` is missing " +
            $"or malformed (expected {expected}); the generation it belongs to cannot be told."));

    /// <summary>A one-hot sample as JSON-friendly rows of booleans (padding columns included).</summary>
    /// <param name="c">The sample.</param>
    /// <returns>One list per categorical parameter.</returns>
    private static List<object?> OneHotRows(bool[,] c)
    {
        var rows = new List<object?>(c.GetLength(0));
        for (int i = 0; i < c.GetLength(0); i++)
        {
            var row = new List<object?>(c.GetLength(1));
            for (int j = 0; j < c.GetLength(1); j++)
                row.Add(c[i, j]);
            rows.Add(row);
        }
        return rows;
    }

    /// <summary>
    ///     Warns, once per sampler instance, that categorical parameters go to the independent sampler although
    ///     <c>learnCategoricals</c> is on.
    /// </summary>
    /// <param name="reason">Why CatCMA cannot take them.</param>
    private void WarnCategoricalsNotLearnedOnce(string reason)
    {
        if (_warnedCategoricalsNotLearned)
            return;
        _warnedCategoricalsNotLearned = true;
        Logger.Warning(
            $"{reason}. Categorical parameters are sampled by `{_independentSampler.GetType().Name}` instead, as in " +
            "Optuna's CmaEsSampler.");
    }
}
