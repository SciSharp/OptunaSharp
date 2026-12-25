using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.SearchSpace;
using OptunaSharp.Samplers.Tpe;

namespace OptunaSharp.Samplers;

/// <summary>
///     Sampler using the TPE (Tree-structured Parzen Estimator) algorithm — Optuna's default
///     sampler. Port of <c>optuna/samplers/_tpe/sampler.py: TPESampler</c>.
///
///     <para>On each trial, for each parameter, TPE fits one Gaussian Mixture Model <c>l(x)</c> to the
///     parameter values of the best trials, and another GMM <c>g(x)</c> to the rest, then picks the
///     value maximizing <c>l(x)/g(x)</c>.</para>
///
///     <para><b>Scope (PORTING_PLAN Phase 2.8/2.9).</b> The univariate (independent), the
///     non-group multivariate, and (Phase 2.9) the group-decomposed multivariate (<c>group=true</c>)
///     paths are implemented — so a default <see cref="TPESampler" /> works for single- and
///     multi-objective studies. Multi-objective splitting inherits the Phase 2.10 HSSP tie-break gap
///     (an explicit target avoids it).</para>
///
///     <para><b>[Misaligned] erf/ucrt tolerance.</b> The sampled values and acquisition densities
///     route through <see cref="TruncNorm" /> → <see cref="Erf" /> (FreeBSD <c>s_erf</c>), ~1-3 ULP
///     from Python's <c>math.erf</c> (ucrt). So TPE agrees with Optuna to a few ULP, not bit-for-bit —
///     the same bound documented for PED-ANOVA. RNG draw order and count are identical, so the study
///     trajectory stays aligned. See also the argsort tie-break note on <see cref="Tpe.ParzenEstimator" />.</para>
/// </summary>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html">Official Optuna TPESampler reference.</seealso>
public class TPESampler : BaseSampler
{
    private const string RelativeParamsKey = "tpe:relative_params";
    // The value of system_attrs must be less than 2046 characters on RDBStorage.
    private const int SystemAttrMaxLength = 2045;

    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.samplers._tpe.sampler");
    // GetTrialsCachedReadOnly filters locally. The fresh constant-liar read
    // passes a separate array to storage because a custom storage may keep it.
    private static readonly TrialState[] FinishedStates = { TrialState.Complete, TrialState.Pruned };

    private readonly ParzenEstimatorParameters _parzenEstimatorParameters;
    private readonly int _nStartupTrials;
    private readonly int _nEiCandidates;
    private Func<int, int>? _gamma;
    private readonly bool _warnIndependentSampling;
    private readonly LazyRandomState _rng;
    private readonly RandomSampler _randomSampler;
    private readonly bool? _multivariate;
    private readonly bool _group;
    private readonly GroupDecomposedSearchSpace? _groupDecomposedSearchSpace;
    private SearchSpaceGroup? _searchSpaceGroup;
    private readonly IntersectionSearchSpace _searchSpace;
    private readonly bool _constantLiar;
    private readonly Func<FrozenTrial, IEnumerable<double>>? _constraintsFunc;

    /// <summary>
    ///     The last below/above split, reused while the same records are split again (plan 13, item S5). Initialized
    ///     here, so the public constructors and the per-worker copy constructor each give an instance its own: the cache
    ///     is guarded by this sampler's monitor, which a worker instance does not share.
    /// </summary>
    private readonly TpeSplitCache _splitCache = new();

    /// <summary>The split cache, for the tests that count how many splits were computed rather than reused.</summary>
    internal TpeSplitCache SplitCache => _splitCache;

    /// <summary>
    ///     Finished trials' internal parameter values, by trial number (plan 14): <see cref="GetInternalRepr" /> converts
    ///     each finished trial's value once instead of on every ask. Initialized here for the same reason as
    ///     <see cref="_splitCache" />: each instance, a per-worker copy included, owns its cache under its own monitor.
    /// </summary>
    private readonly TpeObservationCache _observationCache = new();
    private KernelColumns? _belowColumns;
    private KernelColumns? _aboveColumns;
    private double[,]? _candidateBuffer;

    /// <summary>
    ///     The constant-liar history of the current suggestion (<see cref="ReadOtherTrials" />), one list reused by every
    ///     suggestion of this instance (2026-12-08 perf pass): constant liar is the default and re-reads the history for
    ///     every parameter of an independent-TPE trial, and a new list per read was a seventh of a large MOTPE study's
    ///     allocation. Guarded by the same monitor as <see cref="_splitCache" /> (sampling runs inside
    ///     <see cref="BaseSampler.Locked{TState}(TState, Action{TState})" />), and each instance, a per-worker copy included,
    ///     owns its own; nothing keeps the list past the suggestion that filled it (the split copies what it keeps).
    /// </summary>
    private readonly List<FrozenTrial> _otherTrials = new();

    /// <summary>The observation cache, for the tests that check what it holds.</summary>
    internal TpeObservationCache ObservationCache => _observationCache;

    /// <param name="considerPrior">Deprecated (v4.3.0). Falls back to <c>true</c>.</param>
    /// <param name="priorWeight">Deprecated (v4.9.0). Falls back to <c>1.0</c>.</param>
    /// <param name="considerMagicClip">Deprecated (v4.9.0). Falls back to <c>true</c>.</param>
    /// <param name="considerEndpoints">Deprecated (v4.9.0). Falls back to <c>false</c>.</param>
    /// <param name="nStartupTrials">Random sampling is used until this many trials finish.</param>
    /// <param name="nEiCandidates">Number of candidates for the expected-improvement computation.</param>
    /// <param name="gamma">Deprecated (v4.9.0). Splits finished trials into below/above.</param>
    /// <param name="weights">Deprecated (v4.9.0). Weight of each finished trial.</param>
    /// <param name="seed">Seed for the random number generator.</param>
    /// <param name="multivariate">
    ///     If <c>true</c>, multivariate TPE is used. If <c>null</c> (default), it is <c>true</c> for
    ///     single-objective and <c>false</c> for multi-objective optimization.
    /// </param>
    /// <param name="group">
    ///     If this and <paramref name="multivariate" /> are <c>true</c>, the multivariate TPE with a
    ///     group-decomposed search space is used: the search space is partitioned into maximal
    ///     subspaces from the past trials and each subspace is sampled jointly by multivariate TPE.
    ///     Requires <paramref name="multivariate" /> to not be <c>false</c> (experimental since v2.8.0).
    /// </param>
    /// <param name="warnIndependentSampling">Deprecated (v4.9.0). Falls back to <c>false</c>.</param>
    /// <param name="constantLiar">Penalize running trials to avoid nearby suggestions. Defaults to <c>true</c>.</param>
    /// <param name="constraintsFunc">Deprecated (v5.0.0). Optional constraint function evaluated after each trial.</param>
    /// <summary>Configures density estimation, startup sampling, and optional joint search-space groups.</summary>
    /// <exception cref="NumSharp.ValueError">Grouping is enabled while multivariate estimation is explicitly disabled.</exception>
    public TPESampler(
        bool? considerPrior = null,
        double? priorWeight = null,
        bool? considerMagicClip = null,
        bool? considerEndpoints = null,
        int nStartupTrials = 10,
        int nEiCandidates = 24,
        Func<int, int>? gamma = null,
        Func<int, double[]>? weights = null,
        int? seed = null,
        bool? multivariate = null,
        bool group = false,
        bool? warnIndependentSampling = null,
        bool constantLiar = true,
        Func<FrozenTrial, IEnumerable<double>>? constraintsFunc = null)
    {
        _ = WarnDeprecatedVal("`consider_prior`", considerPrior, true, "4.3.0", "6.0.0");
        double resolvedPriorWeight = WarnDeprecatedVal("`prior_weight`", priorWeight, 1.0, "4.9.0", "6.0.0");
        bool resolvedMagicClip = WarnDeprecatedVal("`consider_magic_clip`", considerMagicClip, true, "4.9.0", "6.0.0");
        bool resolvedEndpoints = WarnDeprecatedVal("`consider_endpoints`", considerEndpoints, false, "4.9.0", "6.0.0");
        Func<int, int>? resolvedGamma = WarnDeprecatedRef<Func<int, int>>("`gamma`", gamma, null, "4.9.0", "6.0.0");
        Func<int, double[]> resolvedWeights = WarnDeprecatedRef(
            "`weights`", weights, TpeTrialSplit.DefaultWeights, "4.9.0", "6.0.0")!;
        bool resolvedWarnIndependent = WarnDeprecatedVal("`warn_independent_sampling`", warnIndependentSampling, false, "4.9.0", "6.0.0");

        _parzenEstimatorParameters = new ParzenEstimatorParameters(
            priorWeight: resolvedPriorWeight,
            considerMagicClip: resolvedMagicClip,
            considerEndpoints: resolvedEndpoints,
            weights: resolvedWeights,
            // The `multivariate` field remains only for historical reasons and is unused.
            multivariate: true);

        _nStartupTrials = nStartupTrials;
        _nEiCandidates = nEiCandidates;
        _gamma = resolvedGamma;

        _warnIndependentSampling = resolvedWarnIndependent;
        _rng = new LazyRandomState(seed);
        _randomSampler = new RandomSampler(seed);

        _multivariate = multivariate;
        _group = group;
        _searchSpace = new IntersectionSearchSpace(includePruned: true);
        _constantLiar = constantLiar;
        _constraintsFunc = constraintsFunc;

        if (group)
        {
            if (multivariate == false)
                throw new ValueError(
                    "``group`` option can only be enabled when ``multivariate`` is enabled.");
            // Optuna raises an ExperimentalWarning (warn_experimental_argument) for the group option.
            // OptunaSharp targets the Optuna 5.x surface and treats it as stable, so it is omitted.
            _groupDecomposedSearchSpace = new GroupDecomposedSearchSpace(includePruned: true);
        }

        if (constraintsFunc is not null)
        {
            string msg = string.Format(
                Deprecations.Template, "`constraints_func`", "5.0.0", "7.0.0");
            OptunaWarnings.Warn(
                $"{msg} Use `optuna.trial.Trial.set_constraint` instead.", WarningCategory.FutureWarning);
        }
    }

    /// <summary>
    ///     A worker instance for <see cref="SamplerConcurrency.PerWorker" />: <paramref name="prototype" />'s configuration
    ///     (shared, all immutable or user functions) with a generator, a startup sampler and search-space caches of its own.
    /// </summary>
    /// <param name="prototype">The study's sampler whose configuration the worker instance takes.</param>
    /// <remarks>
    ///     Not the public constructor: that one re-validates and re-emits the deprecation warnings the user saw once for
    ///     the prototype, which every worker would otherwise print again.
    /// </remarks>
    private TPESampler(TPESampler prototype)
    {
        _parzenEstimatorParameters = prototype._parzenEstimatorParameters;
        _nStartupTrials = prototype._nStartupTrials;
        _nEiCandidates = prototype._nEiCandidates;
        _gamma = prototype._gamma;
        _warnIndependentSampling = prototype._warnIndependentSampling;
        // Fresh generators; the executor reseeds both from OS entropy before each trial (ReseedRng).
        _rng = new LazyRandomState(null);
        _randomSampler = new RandomSampler();
        _multivariate = prototype._multivariate;
        _group = prototype._group;
        // Search-space caches are per instance: IntersectionSearchSpace and its group variant remember the study they
        // last computed for, which a shared cache would let concurrent workers overwrite under each other.
        _searchSpace = new IntersectionSearchSpace(includePruned: true);
        _constantLiar = prototype._constantLiar;
        _constraintsFunc = prototype._constraintsFunc;
        if (_group)
            _groupDecomposedSearchSpace = new GroupDecomposedSearchSpace(includePruned: true);
    }

    /// <summary>
    ///     A new <see cref="TPESampler" /> with this one's configuration, for a <see cref="SamplerConcurrency.PerWorker" />
    ///     worker. TPE draws its candidates from Parzen estimators fitted on the stored history with its own generator, so
    ///     separate instances never correlate (0 duplicate samples in the measured eight-instance runs, multivariate or
    ///     not).
    /// </summary>
    /// <returns>A fresh instance, or <see langword="null" /> for a subclass, which keeps shared access.</returns>
    /// <remarks>
    ///     Footgun: the user functions it shares (<c>gamma</c>, <c>weights</c>, <c>constraintsFunc</c>) then run on several
    ///     workers at once, so they must be thread-safe.
    /// </remarks>
    internal override BaseSampler? CreateWorkerInstance()
        => GetType() == typeof(TPESampler) ? new TPESampler(this) : null;

    /// <inheritdoc />
    public override void ReseedRng()
    {
        // Python: self._rng.rng.seed(), fresh OS entropy: 128 bits through numpy's own key construction,
        // so concurrent workers never share a stream (THREADING.md §6.3).
        OsEntropySeed.Reseed(_rng.Rng);
        _randomSampler.ReseedRng();
    }

    /// <summary>Python <c>_is_multivariate</c>.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <returns>True if this study uses joint TPE estimation under the configured policy.</returns>
    private bool IsMultivariate(Study study)
    {
        if (_multivariate is not null)
            return _multivariate.Value;
        if (_group)
        {
            // `group` can only be enabled with the multivariate TPE.
            if (study.IsMultiObjective())
                OptunaWarnings.Warn(
                    "``multivariate`` defaults to False for multi-objective optimization, but"
                    + " it is treated as True because ``group`` can only be enabled with the"
                    + " multivariate TPE. Set ``multivariate=True`` explicitly to suppress this"
                    + " warning.");
            return true;
        }
        // By default, the multivariate TPE is used for single-objective optimization and
        // the independent TPE is used for multi-objective optimization.
        return !study.IsMultiObjective();
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        bool multivariate = IsMultivariate(study);
        if (!multivariate)
            return new OrderedDict<string, BaseDistribution>();

        bool useTrialCache = multivariate || !_constantLiar;

        if (_group)
        {
            var searchSpace = new OrderedDict<string, BaseDistribution>();
            // The private snapshot is sorted once for inference and sampling.
            _searchSpaceGroup = _groupDecomposedSearchSpace!.Calculate(study, useTrialCache, sortKeys: true);
            foreach (var subSpace in _searchSpaceGroup.SearchSpaces)
            {
                foreach (var (name, distribution) in subSpace)
                {
                    if (distribution.Single())
                        continue;
                    searchSpace[name] = distribution;
                }
            }
            return searchSpace;
        }

        return RelativeSearchSpaceFilter.MultiValued(_searchSpace.Calculate(study, useTrialCache));
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        OrderedDict<string, object?> @params;
        if (_group)
        {
            @params = new OrderedDict<string, object?>(searchSpace.Count);
            foreach (var subSpace in _searchSpaceGroup!.SearchSpaces)
            {
                var localSearchSpace = new OrderedDict<string, BaseDistribution>(subSpace.Count);
                foreach (var (name, distribution) in subSpace)
                {
                    if (distribution.Single())
                        continue;
                    if (!searchSpace.ContainsKey(name))
                        // When used together with PartialFixedSampler, the search space may be
                        // smaller than what is inferred from the study.
                        continue;
                    localSearchSpace[name] = distribution;
                }

                foreach (var (name, value) in SampleRelativeCore(study, trial, localSearchSpace))
                    @params[name] = value;
            }
        }
        else
        {
            @params = SampleRelativeCore(study, trial, searchSpace);
        }

        if (@params.Count != 0 && _constantLiar)
        {
            // Share the params obtained by the relative sampling with the other processes.
            string paramsStr = PyJson.Dumps(@params);
            for (int i = 0; i < paramsStr.Length; i += SystemAttrMaxLength)
            {
                int len = Math.Min(SystemAttrMaxLength, paramsStr.Length - i);
                study.Storage.SetTrialSystemAttr(
                    trial.TrialId,
                    string.Create(CultureInfo.InvariantCulture, $"{RelativeParamsKey}:{i / SystemAttrMaxLength}"),
                    paramsStr.Substring(i, len));
            }
        }
        return @params;
    }

    /// <summary>Python <c>_sample_relative</c> (called once per subspace in the <c>group</c> path).</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <returns>Joint TPE values, or an empty map when startup history or the subspace is insufficient.</returns>
    private OrderedDict<string, object?> SampleRelativeCore(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        if (searchSpace.Count == 0)
            return new OrderedDict<string, object?>();

        // Only counted: the shared read-only list of this trial's snapshot, which Sample reads again (plan 15).
        var trials = study.GetTrialsCachedReadOnly(FinishedStates);
        // If the number of samples is insufficient, we run random trial.
        if (trials.Count < _nStartupTrials)
            return new OrderedDict<string, object?>();

        return Sample(study, trial, searchSpace);
    }

    /// <inheritdoc />
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        // Only counted and searched: the shared read-only list, read again by Sample and by every other parameter of this
        // trial (plan 15).
        var trials = study.GetTrialsCachedReadOnly(FinishedStates);

        // If the number of samples is insufficient, we run random trial.
        if (trials.Count < _nStartupTrials)
            return _randomSampler.SampleIndependent(study, trial, paramName, paramDistribution);

        if (_warnIndependentSampling && IsMultivariate(study))
        {
            // Avoid independent warning at the first sampling of `param_name`.
            if (trials.Any(t => t.Params.ContainsKey(paramName)))
                _logger.Warning(string.Format(
                    CultureInfo.InvariantCulture,
                    IndependentSamplingWarningTemplate,
                    paramName,
                    trial.Number,
                    _randomSampler.GetType().Name,
                    GetType().Name,
                    "`multivariate=True,group=False` does not support dynamic search space" +
                    " (but `multivariate=True,group=True` works)"));
        }

        var singleSpace = new OrderedDict<string, BaseDistribution> { [paramName] = paramDistribution };
        return Sample(study, trial, singleSpace)[paramName];
    }

    /// <summary>Python <c>_get_params</c>.</summary>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <returns>Recorded external parameters supplemented with readable shared relative-sampling attributes.</returns>
    /// <remarks>
    ///     Read-only throughout (plan 13, item S12): it runs for every trial on every ask, and a finished record of a
    ///     storage built with <c>compactFinishedTrials</c> would get its dictionary back from the mutable accessor.
    /// </remarks>
    private IReadOnlyDictionary<string, object?> GetParams(FrozenTrial trial, Study study)
    {
        if (trial.State.IsFinished() || !IsMultivariate(study))
            return trial.Params;

        var paramsStrs = new List<string>();
        int i = 0;
        while (trial.SystemAttrs.TryGetValue(string.Create(CultureInfo.InvariantCulture,
            $"{RelativeParamsKey}:{i}"), out var chunk)
               && chunk is string s && s.Length > 0)
        {
            paramsStrs.Add(s);
            i++;
        }

        if (paramsStrs.Count == 0)
            return trial.Params;

        OrderedDict<string, object?> @params;
        try
        {
            @params = (OrderedDict<string, object?>)PyJson.Loads(string.Concat(paramsStrs))!;
        }
        catch
        {
            // Incomplete JSON from a concurrent write: fall back to trial.params.
            return trial.Params;
        }
        foreach (var (k, v) in trial.Params)
            @params[k] = v;
        return @params;
    }

    /// <summary>Python <c>_get_internal_repr</c>, in search-space order with a slot for the prior.</summary>
    /// <param name="trials">Trial history in its existing order.</param>
    /// <param name="names">Parameter names in search-space order.</param>
    /// <param name="distributions">The distribution for each name.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="columns">Temporary observation columns with room for the prior.</param>
    /// <returns>The number of contributing trials. Only trials carrying all parameters contribute.</returns>
    private int GetInternalRepr(
        IReadOnlyList<FrozenTrial> trials, string[] names, BaseDistribution[] distributions, Study study, double[][] columns)
    {
        int nParams = names.Length;
        // A finished trial never changes, so its conversions are kept in the observation cache (plan 14): once each of
        // this space's columns knows the trial, the row is copied from dense columns without touching the trial's
        // parameters; a column that knows the trial lacks a name skips it, as the subset test below would. The cache
        // first checks that every trial here is the one its row was read from, and starts over for a study recreated
        // under a reused id.
        var cached = _observationCache.ColumnsFor(study, trials, names, distributions);
        int rows = trials is List<FrozenTrial> list
            ? CopyCachedRows(CollectionsMarshal.AsSpan(list), cached, columns) : 0;
        if (rows == trials.Count)
            return rows;
        // The current trial's external values, read once each by name before any is converted (see below).
        var externals = new object?[nParams];
        // A compact finished trial (plan 13, item S12; InMemoryStorage built with compactFinishedTrials) stores each
        // value's internal form, exactly what ToInternalRepr would rebuild from its external one, so a parameter whose
        // search-space distribution converts as the trial's does is copied without boxing and converting it back. The
        // positions depend only on the trial's schema, which a static space shares across the whole history.
        ParamSchema? schema = null;
        int[] positions = Array.Empty<int>();
        int scannedTo = 0;
        for (int index = rows; index < trials.Count; index++)
        {
            var trial = trials[index];
            bool finished = trial.State.IsFinished();
            int number = trial.Number;
            if (finished)
            {
                // Splitting leaves long runs of consecutive trials in the larger
                // group. Copy hot columns one span at a time. A missing entry
                // falls back to the original row loop, which overwrites the
                // partial copy before any of it can contribute to the fit.
                if (nParams >= 4 && index >= scannedTo && index <= trials.Count - 8)
                {
                    scannedTo = index + 1;
                    while (scannedTo < trials.Count && trials[scannedTo].Number == number + (scannedTo - index)
                           && trials[scannedTo].State.IsFinished())
                        scannedTo++;
                    int length = scannedTo - index;
                    if (length >= 8)
                    {
                        int i = 0;
                        while (i < nParams && cached[i].TryCopy(number, columns[i].AsSpan(rows, length)))
                            i++;
                        if (i == nParams)
                        {
                            rows += length;
                            index = scannedTo - 1;
                            continue;
                        }
                    }
                }
                byte state = CachedRowState(cached, number);
                if (state == TpeObservationCache.Absent)
                    continue;
                if (state == TpeObservationCache.Present)
                {
                    for (int i = 0; i < nParams; i++)
                        columns[i][rows] = cached[i].ValueOf(number);
                    rows++;
                    continue;
                }
                // Some column has not seen this trial yet: convert the whole row as before and remember it.
            }

            var @params = GetParams(trial, study);
            if (@params is CompactParams compact)
            {
                if (!ReferenceEquals(compact.Schema, schema))
                {
                    schema = compact.Schema;
                    positions = schema.PositionsFor(names, distributions);
                }
                int absent = Array.IndexOf(positions, ParamSchema.Absent);
                if (absent >= 0)
                {
                    if (finished)
                    {
                        cached[absent].SetAbsent(number);
                        _observationCache.RememberTrial(trial);
                    }
                    continue;
                }
                for (int i = 0; i < nParams; i++)
                {
                    columns[i][rows] = positions[i] >= 0
                        ? compact.InternalAt(positions[i])
                        : distributions[i].ToInternalRepr(@params[names[i]]);
                }
                if (finished)
                {
                    RememberRow(cached, number, columns, rows);
                    _observationCache.RememberTrial(trial);
                }
                rows++;
                continue;
            }

            // search_space.keys() <= params.keys(): the trial must carry every search-space param. One lookup per name
            // (plan 14): each value is read while checking its key, and the conversions start only once every key is
            // known to be present, in search-space order, so a trial missing a name still converts nothing (and raises
            // nothing), as with Optuna's subset test followed by the conversion loop.
            int missing = -1;
            for (int i = 0; i < nParams; i++)
            {
                if (!@params.TryGetValue(names[i], out externals[i]))
                {
                    missing = i;
                    break;
                }
            }
            if (missing >= 0)
            {
                if (finished)
                {
                    cached[missing].SetAbsent(number);
                    _observationCache.RememberTrial(trial);
                }
                continue;
            }
            for (int i = 0; i < nParams; i++)
                columns[i][rows] = distributions[i].ToInternalRepr(externals[i]);
            if (finished)
            {
                RememberRow(cached, number, columns, rows);
                _observationCache.RememberTrial(trial);
            }
            rows++;
        }

        return rows;
    }

    // Finished observations normally cover every trial except the newest.
    // Gather the split's indices once, then copy one column at a time. The
    // first uncached, absent or running row goes through the original loop
    // along with everything after it, retaining conversion and error order.
    /// <summary>
    ///     Copies consecutive rows while every column has a cached value for each finished trial.
    ///     A subclass of <see cref="FrozenTrial" /> requires an individual lookup and ends the run.
    /// </summary>
    /// <param name="trials">Trials in the order required by this fit.</param>
    /// <param name="cached">Resolved parameter columns in search-space order.</param>
    /// <param name="columns">Destination columns, each filled from row zero.</param>
    /// <returns>Number of rows copied before the first trial requiring an individual lookup.</returns>
    private static int CopyCachedRows(ReadOnlySpan<FrozenTrial> trials,
        ReadOnlySpan<TpeObservationCache.Column> cached, double[][] columns)
    {
        int prefix = int.MaxValue;
        foreach (var column in cached)
            prefix = Math.Min(prefix, column.PresentPrefix);
        if (prefix == 0)
            return 0;

        Span<int> numbers = stackalloc int[256];
        int rows = 0;
        while (rows < trials.Length)
        {
            int limit = Math.Min(numbers.Length, trials.Length - rows);
            int count = 0;
            while (count < limit)
            {
                var trial = trials[rows + count];
                if (trial.GetType() != typeof(FrozenTrial) || !trial.State.IsFinished())
                    break;
                int number = trial.Number;
                if ((uint)number >= (uint)prefix)
                    break;
                numbers[count++] = number;
            }
            if (count == 0)
                break;
            for (int i = 0; i < cached.Length; i++)
                cached[i].CopySelected(numbers[..count], columns[i].AsSpan(rows, count));
            rows += count;
            if (count < limit)
                break;
        }
        return rows;
    }

    /// <summary>What the observation cache knows of one finished trial's row for a search space.</summary>
    /// <param name="cached">The search space's columns, in its order.</param>
    /// <param name="number">The finished trial's number.</param>
    /// <returns>
    ///     <see cref="TpeObservationCache.Absent" /> when some column knows the trial lacks its name (the row is skipped),
    ///     <see cref="TpeObservationCache.Present" /> when every column holds its value, otherwise
    ///     <see cref="TpeObservationCache.Unknown" /> (the row must be converted).
    /// </returns>
    private static byte CachedRowState(ReadOnlySpan<TpeObservationCache.Column> cached, int number)
    {
        byte result = TpeObservationCache.Present;
        for (int i = 0; i < cached.Length; i++)
        {
            byte state = cached[i].StateOf(number);
            if (state == TpeObservationCache.Absent)
                return TpeObservationCache.Absent;
            if (state == TpeObservationCache.Unknown)
                result = TpeObservationCache.Unknown;
        }
        return result;
    }

    /// <summary>Stores a finished trial's freshly converted row in the observation cache, one value per column.</summary>
    /// <param name="cached">The search space's columns, in its order.</param>
    /// <param name="number">The finished trial's number.</param>
    /// <param name="columns">The observation columns being built; row <paramref name="row" /> holds the trial's values.</param>
    /// <param name="row">The row just written.</param>
    private static void RememberRow(ReadOnlySpan<TpeObservationCache.Column> cached, int number, double[][] columns, int row)
    {
        for (int i = 0; i < cached.Length; i++)
            cached[i].SetPresent(number, columns[i][row]);
    }

    /// <summary>Python <c>_sample</c>.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <returns>External values of the candidate maximizing the preferred-versus-remaining density ratio.</returns>
    private OrderedDict<string, object?> Sample(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        IReadOnlyList<FrozenTrial> trials;
        if (!_constantLiar)
        {
            // The cached read, as Optuna's _sample makes it. Only read from here on (counted, split, read by
            // the estimators), so it is the shared list of this trial's snapshot rather than a copy per call (plan 15).
            trials = study.GetTrialsCachedReadOnly(FinishedStates);
        }
        else if (study.Storage.GetType() == typeof(Storages.InMemoryStorage)
                 && ((Storages.InMemoryStorage)study.Storage).TryReadTpePrefix(study.StudyId, trial.Number) is { } prefix)
        {
            trials = prefix;
        }
        else if (study.Storage.HasZeroCopyTrialsView)
        {
            // For constant_liar, filter out the current trial: here by never reading its record (plan 13, item S3). The
            // read below returns the stored records themselves, and a running record that is read must be copied before
            // its next write (InMemoryStorage, item S4); reading the current trial's record only to drop it made every
            // suggestion of an independent-TPE trial copy that trial. The zero-copy view yields the same records in the
            // same (trial number) order as GetAllTrials(deepcopy: false, states), minus the current trial.
            trials = ReadOtherTrials(study, trial.Number, _otherTrials);
        }
        else
        {
            var states = new[] { TrialState.Complete, TrialState.Pruned, TrialState.Running };
            List<FrozenTrial> read = study.GetTrialsInternal(deepcopy: false, states: states, useCache: false);
            trials = read.Where(t => trial.Number != t.Number).ToList();
        }

        // Divide data into below and above.
        if (_gamma is null)
            _gamma = study.Directions.Count <= 1
                ? TpeTrialSplit.DefaultGamma
                : TpeTrialSplit.DefaultGammaMultiObjective;

        // The cached read already excludes running trials.
        int n = !_constantLiar || trials is Storages.InMemoryStorage.SamplerHistory { Running: null }
            ? trials.Count : trials.Count(t => t.State != TrialState.Running);

        // The same split as TpeTrialSplit.SplitTrials, reused while the same records are split again: every parameter
        // of an independent-TPE trial splits the same history (plan 13, item S5; see TpeSplitCache).
        // The groups are only read by the two estimator builds below, so the cache's own lists serve without copies.
        var (belowTrials, aboveTrials) = _splitCache.SplitShared(study, trials, _gamma(n));

        // Both fits and the sample matrix share this one column order. Optuna's _untransform
        // followed by _transform only splits the matrix into named columns and stacks them back.
        var names = new string[searchSpace.Count];
        var distributions = new BaseDistribution[searchSpace.Count];
        int column = 0;
        foreach (var (name, distribution) in searchSpace)
        {
            names[column] = name;
            distributions[column++] = distribution;
        }
        // Each worker owns its buffers. Take them out of circulation through
        // selection so a nested suggestion cannot overwrite an outer fit.
        var lower = KernelColumns.Take(ref _belowColumns, distributions, belowTrials.Count);
        var below = BuildParzenEstimator(study, names, distributions, belowTrials, lower, handleBelow: true);
        var upper = KernelColumns.Take(ref _aboveColumns, distributions, aboveTrials.Count);
        var above = BuildParzenEstimator(study, names, distributions, aboveTrials, upper, handleBelow: false);
        var samples = below.Sample(_rng, _nEiCandidates,
            System.Threading.Interlocked.Exchange(ref _candidateBuffer, null));
        int best = above.SelectCandidate(samples, below);
        _belowColumns = lower.Reusable;
        _aboveColumns = upper.Reusable;

        var result = new OrderedDict<string, object?>(names.Length);
        for (int i = 0; i < names.Length; i++)
            result[names[i]] = distributions[i].ToExternalRepr(samples[best, i]);
        // A conversion can itself trigger a suggestion. Return the matrix only
        // after the last conversion, and retain at most 64 KiB per worker.
        if (samples.Length <= 8192)
            _candidateBuffer = samples;
        return result;
    }

    /// <summary>
    ///     The constant-liar history read for a storage whose
    ///     <see cref="OptunaSharp.Storages.BaseStorage.GetTrialsPrefixView" /> is zero-copy:
    ///     every complete, pruned or running trial by number, except trial <paramref name="currentNumber" />, whose
    ///     record is never read.
    /// </summary>
    /// <param name="study">The study being sampled; its storage has a zero-copy view.</param>
    /// <param name="currentNumber">The number of the trial being sampled, which constant liar leaves out.</param>
    /// <param name="result">The list to fill (cleared first): the instance's reused <see cref="_otherTrials" />.</param>
    /// <returns><paramref name="result" />, holding the records <c>GetAllTrials</c> returns for those states,
    ///     without the current trial's.</returns>
    /// <remarks>
    ///     In-memory trial numbers are positions in the study's trial list, which is the view's index, so skipping a
    ///     position skips the trial without reading it. Each other position is read once, as the view reads it: a finished
    ///     record without the lock, a running one under it. Another worker's running trial is read, and so copied before
    ///     that worker's next write, as before: constant liar uses those records.
    /// </remarks>
    private static List<FrozenTrial> ReadOtherTrials(
        Study study, int currentNumber, List<FrozenTrial> result)
    {
        IReadOnlyList<FrozenTrial> view = study.Storage.GetTrialsPrefixView(study.StudyId);
        // The previous suggestion's records go; the list keeps its capacity, and grows by doubling, so a history that grows
        // by one trial at a time reallocates it only now and then.
        result.Clear();
        if (result.Capacity < view.Count)
            result.Capacity = Math.Max(view.Count, 2 * result.Capacity);
        for (int i = 0; i < view.Count; i++)
        {
            if (i == currentNumber)
                continue;
            FrozenTrial other = view[i];
            if (other.State is TrialState.Complete or TrialState.Pruned or TrialState.Running)
                result.Add(other);
        }
        return result;
    }

    /// <summary>
    ///     Fits one side of the TPE split using trials that contain every requested parameter.
    ///     Corresponds to Optuna's <c>_build_parzen_estimator</c>.
    /// </summary>
    /// <param name="study">Study used to identify cached observations and determine the objective count.</param>
    /// <param name="names">Parameter names in the order used by the candidate matrix.</param>
    /// <param name="distributions">Distribution corresponding to each name.</param>
    /// <param name="trials">Trials on the selected side of the TPE split.</param>
    /// <param name="columns">
    ///     Reusable centers and widths reserved for this fit, including a slot for the prior.
    /// </param>
    /// <param name="handleBelow">
    ///     True for the preferred trials, which receive unit weights in a multi-objective study.
    /// </param>
    /// <returns>
    ///     The fitted product mixture backed by the supplied columns. Keep them reserved while the mixture is in
    ///     use.
    /// </returns>
    private MixtureOfProductDistribution BuildParzenEstimator(
        Study study, string[] names, BaseDistribution[] distributions, IReadOnlyList<FrozenTrial> trials,
        KernelColumns columns, bool handleBelow)
    {
        int rows = GetInternalRepr(trials, names, distributions, study, columns.Centers);
        double[]? weights = null;
        if (handleBelow && study.IsMultiObjective())
        {
            weights = new double[rows];
            Array.Fill(weights, 1.0);
        }
        return new ParzenEstimator(columns.Centers, distributions, _parzenEstimatorParameters, weights,
            rows, columns.Widths).MixtureDistribution;
    }

    // The history can grow by one observation on every suggestion. Only the
    // contributing prefix and its prior are read, even in conditional spaces.
    private sealed class KernelColumns
    {
        /// <summary>One buffer per parameter for the observed centers and the prior.</summary>
        internal readonly double[][] Centers;
        /// <summary>Kernel widths by parameter. Numerical parameters acquire buffers as needed.</summary>
        internal readonly double[][] Widths;
        private readonly int _capacity;

        // Bound retention to 8 MiB per fit (two double matrices).
        /// <summary>This workspace if the two dense matrices fit the retention budget, otherwise null.</summary>
        internal KernelColumns? Reusable => (long)_capacity * Centers.Length <= 512 * 1024 ? this : null;

        /// <summary>Allocates center columns and leaves width storage to the numerical parameters.</summary>
        /// <param name="dimensions">Number of parameters in the fitted space.</param>
        /// <param name="capacity">Slots per column including room for the prior.</param>
        private KernelColumns(int dimensions, int capacity)
        {
            _capacity = capacity;
            Centers = new double[dimensions][];
            Widths = new double[dimensions][];
            for (int i = 0; i < dimensions; i++)
                Centers[i] = new double[capacity];
        }

        /// <summary>Takes exclusive ownership of a cached workspace or creates one large enough for the fit.</summary>
        /// <param name="slot">Cache slot cleared atomically before any buffer is used.</param>
        /// <param name="distributions">
        ///     Distributions that determine the column count and which columns need widths.
        /// </param>
        /// <param name="observations">Maximum observation count before adding the prior.</param>
        /// <returns>A workspace with sufficient capacity and width buffers for all numerical parameters.</returns>
        internal static KernelColumns Take(ref KernelColumns? slot, BaseDistribution[] distributions, int observations)
        {
            var buffer = System.Threading.Interlocked.Exchange(ref slot, null);
            int required = observations + 1;
            if (buffer is null || buffer.Centers.Length != distributions.Length || buffer._capacity < required)
            {
                int capacity = (long)distributions.Length * required <= 256 * 1024
                    ? Math.Max(16, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)required))
                    : required;
                buffer = new KernelColumns(distributions.Length, capacity);
            }
            for (int i = 0; i < distributions.Length; i++)
                if (distributions[i] is not CategoricalDistribution)
                    buffer.Widths[i] ??= new double[buffer._capacity];
            return buffer;
        }
    }

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _randomSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    /// <exception cref="System.Exception">A configured after-trial or constraint callback fails; its exception propagates.</exception>
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        System.Diagnostics.Debug.Assert(
            state is TrialState.Complete or TrialState.Fail or TrialState.Pruned);
        if (_constraintsFunc is not null)
            SamplerHelpers.ProcessConstraintsAfterTrial(_constraintsFunc, study, trial, state);
        _randomSampler.AfterTrial(study, trial, state, values);
    }

    /// <summary>Python <c>_warn_if_deprecated_argument</c> — reference-typed arguments (<c>gamma</c>/<c>weights</c>).</summary>
    /// <param name="name">Argument name included in deprecation diagnostics.</param>
    /// <param name="value">Input value used by the comparison or compatibility fallback.</param>
    /// <param name="defaultValue">Fallback used when the deprecated argument was omitted.</param>
    /// <param name="dVer">Version in which the argument was deprecated.</param>
    /// <param name="rVer">Version scheduled to remove the deprecated argument.</param>
    /// <typeparam name="T">Type of the compatibility argument whose supplied value or default is returned.</typeparam>
    /// <returns>The supplied compatibility value, or its default when omitted.</returns>
    private static T? WarnDeprecatedRef<T>(string name, T? value, T? defaultValue, string dVer, string rVer)
        where T : class
    {
        if (value is not null)
        {
            OptunaWarnings.Warn(string.Format(Deprecations.Template, name, dVer, rVer), WarningCategory.FutureWarning);
            return value;
        }
        return defaultValue;
    }

    /// <summary>Python <c>_warn_if_deprecated_argument</c> — value-typed arguments (bool / double).</summary>
    /// <param name="name">Argument name included in deprecation diagnostics.</param>
    /// <param name="value">Input value used by the comparison or compatibility fallback.</param>
    /// <param name="defaultValue">Fallback used when the deprecated argument was omitted.</param>
    /// <param name="dVer">Version in which the argument was deprecated.</param>
    /// <param name="rVer">Version scheduled to remove the deprecated argument.</param>
    /// <typeparam name="T">Type of the compatibility argument whose supplied value or default is returned.</typeparam>
    /// <returns>The supplied compatibility value, or its default when omitted.</returns>
    private static T WarnDeprecatedVal<T>(string name, T? value, T defaultValue, string dVer, string rVer)
        where T : struct
    {
        if (value.HasValue)
        {
            OptunaWarnings.Warn(string.Format(Deprecations.Template, name, dVer, rVer), WarningCategory.FutureWarning);
            return value.Value;
        }
        return defaultValue;
    }
}

/// <summary>Shared deprecation message template (<c>optuna/_deprecated.py</c>).</summary>
internal static class Deprecations
{
    /// <summary>Versioned deprecation message shared by compatibility arguments.</summary>
    internal const string Template =
        "{0} has been deprecated in v{1}. " +
        "This feature will be removed in v{2}. " +
        "See https://github.com/optuna/optuna/releases/tag/v{1}.";
}
