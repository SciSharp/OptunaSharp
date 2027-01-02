// Sampler for VkD-CMA — Projection-Based Restricted Covariance Matrix Adaptation for high dimension.
//
// Reference papers:
//   Youhei Akimoto and Nikolaus Hansen. "Projection-Based Restricted Covariance Matrix Adaptation for
//   High Dimension." Proc. of GECCO 2016, pp. 197–204.
//   Youhei Akimoto and Nikolaus Hansen. "Online Model Selection for Restricted Covariance Matrix
//   Adaptation." Proc. of PPSN 2016, pp. 3–13.
//
// This sampler drives the `VkdCma` optimizer (a port of Akimoto's `GaussVkDSampler`; see VkdCma.cs)
// through the Optuna study protocol. The two protocol-forced concessions (box-clamping and single-ask
// per-trial TPA driving) are documented on the type <summary> below and on the optimizer.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Samplers.CmaEs;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers;

/// <summary>
///     A sampler driving the <see cref="VkdCma" /> optimizer — VkD-CMA-ES (Akimoto &amp; Hansen, GECCO/PPSN
///     2016), a port of Akimoto's own <c>GaussVkDSampler</c>. VkD-CMA restricts the covariance to a
///     <b>rank-<c>k</c> term plus a diagonal</b> and adapts the diagonal, the low-rank basis, AND the rank
///     <c>k</c> online — cost <c>O(N k² + k³)</c> per generation, the middle point between a diagonal-only
///     model (<see cref="CmaEsSampler" /> with <c>useSeparableCma</c>) and full <see cref="CmaEsSampler" />'s
///     <c>O(N²)</c> covariance. It targets high-dimensional problems whose covariance is well-approximated
///     by a few dominant directions, and learns how many directions (<c>k</c>) that is as it runs.
///
///     <para><b>Distinct from <see cref="CmaEsSampler" /> and <see cref="LmCmaSampler" />.</b> Like
///     <see cref="LmCmaSampler" />, this is a separate standalone sampler, not a flag on
///     <see cref="CmaEsSampler" />, and it shares none of that sampler's <c>with_margin</c> /
///     <c>use_separable_cma</c> / warm-start / restart machinery. VkD-CMA is <b>not</b> part of the Optuna
///     ecosystem (no <c>cmaes</c> class, no Optuna sampler, no OptunaHub package), so — like
///     <see cref="LmCmaSampler" /> — it is a native, reference-faithful implementation validated by
///     convergence, with no upstream to bit-match. It sits beside <see cref="LmCmaSampler" /> in the
///     restricted-covariance family (both approximate the covariance; LM-CMA with stored direction
///     vectors, VkD-CMA with an adapting rank-<c>k</c>+diagonal factorization).</para>
///
///     <para><b>Two concessions the per-trial protocol forces (both documented on the optimizer):</b>
///     (1) The optimizer is <b>unconstrained</b>; Optuna needs in-box params, so the sampler <b>clamps</b>
///     each asked candidate to the transformed bounds and the next <c>tell</c> re-derives x from the stored
///     (clamped) params — the optimizer learns from the actually-evaluated points. (2) VkD-CMA adapts its
///     step-size by <b>TPA</b>, which injects a mirrored pair as a generation's first two samples and
///     recovers them <b>by direction</b>; Optuna asks one candidate per trial from freshly-restored state,
///     so the sampler drives the generation through <see cref="VkdCma.AskCandidate" />, passing the true
///     generation position — positions 1 and 2 emit the exact <c>±dx</c> directions (with independent
///     lengths, which TPA's direction recovery does not depend on).</para>
///
///     <para>Categorical parameters and single-value distributions are handled by the independent sampler,
///     as in <see cref="CmaEsSampler" />. The optimizer needs <c>n &gt; 1</c>; a single-dimensional relative
///     space falls back to independent sampling.</para>
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(sampler: new VkdCmaSampler(seed: 42));
///     study.Optimize(t =>
///     {
///         double s = 0;
///         for (int i = 0; i &lt; 20; i++) { double x = t.SuggestFloat($"x{i}", -5, 5); s += x * x; }
///         return s;
///     }, nTrials: 200);
///     </code>
/// </example>
public sealed class VkdCmaSampler : BaseSampler
{
    private static readonly Logger Logger = OptunaLogging.GetLogger("optuna.samplers.vkd_cmaes");

    private readonly BaseSampler _independentSampler;
    private readonly int _nStartupTrials;
    private bool _warnIndependentSampling;
    private readonly LazyRandomState _cmaRng;
    private readonly IntersectionSearchSpace _searchSpace;
    private readonly CmaTrialHistory _history;
    private readonly bool _considerPrunedTrials;
    private readonly int? _popsize;
    private readonly int? _kInit;
    private readonly bool _kAdapt;

    /// <param name="nStartupTrials">Independent sampling is used until this many trials finish.</param>
    /// <param name="independentSampler">Sampler for parameters outside the relative search space (default <see cref="RandomSampler" />).</param>
    /// <param name="warnIndependentSampling">Emit a warning when a parameter is sampled independently.</param>
    /// <param name="seed">Random seed for VkD-CMA.</param>
    /// <param name="considerPrunedTrials">If <c>true</c>, PRUNED trials are considered for sampling (experimental).</param>
    /// <param name="popsize">Population size λ (default <c>4 + ⌊3 ln n⌋</c>). At least 2: the recombination keeps
    ///     μ = ⌊λ/2⌋ parents, and μ = 0 leaves no weights to recombine.</param>
    /// <param name="kInit">Initial rank k of the low-rank covariance term (default 0 — starts diagonal and grows). Not
    ///     negative. The largest usable rank is one less than the search space's dimension, which is known only at the
    ///     first relative sample: a larger value is lowered to it there, with a warning.</param>
    /// <param name="kAdapt">Whether the rank k adapts online (PPSN-2016 model selection); default <c>true</c>.</param>
    /// <summary>Configures covariance adaptation with a diagonal-plus-low-rank model of the numerical search space.</summary>
    /// <exception cref="ArgumentException"><paramref name="popsize" /> is given and below 2, or <paramref name="kInit" />
    ///     is negative.</exception>
    /// <remarks>
    ///     Both values are checked here rather than when the optimizer is built: the optimizer is built at the first
    ///     relative sample, inside a trial, so a value accepted here used to fail a later trial instead (QA-96 of
    ///     <c>docs/qa/QA_RUN_2026-12-11.md</c>).
    /// </remarks>
    public VkdCmaSampler(
        int nStartupTrials = 1,
        BaseSampler? independentSampler = null,
        bool warnIndependentSampling = true,
        int? seed = null,
        bool considerPrunedTrials = false,
        int? popsize = null,
        int? kInit = null,
        bool kAdapt = true)
    {
        if (popsize is < 2)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"popsize must be at least 2, got {popsize}."), nameof(popsize));
        if (kInit is < 0)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"kInit must not be negative, got {kInit}."), nameof(kInit));
        _independentSampler = independentSampler ?? new RandomSampler(seed);
        _nStartupTrials = nStartupTrials;
        _warnIndependentSampling = warnIndependentSampling;
        _cmaRng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();
        _considerPrunedTrials = considerPrunedTrials;
        _history = new CmaTrialHistory(AttrKeyGeneration, AttrKeyOptimizer, _considerPrunedTrials);
        _popsize = popsize;
        _kInit = kInit;
        _kAdapt = kAdapt;
    }

    /// <summary>
    ///     A worker instance for <see cref="SamplerConcurrency.PerWorker" />: <paramref name="prototype" />'s configuration
    ///     with a generator, a search-space cache and an independent sampler of its own.
    /// </summary>
    /// <param name="prototype">The study's sampler whose configuration the worker instance takes.</param>
    /// <param name="independentSampler">A worker instance of the prototype's independent sampler.</param>
    private VkdCmaSampler(VkdCmaSampler prototype, BaseSampler independentSampler)
    {
        _independentSampler = independentSampler;
        _nStartupTrials = prototype._nStartupTrials;
        _warnIndependentSampling = prototype._warnIndependentSampling;
        // OS entropy, for the same reason as CmaEsSampler's: the per-trial optimizer seed is drawn from this generator.
        _cmaRng = new LazyRandomState(null);
        _searchSpace = new IntersectionSearchSpace();
        _considerPrunedTrials = prototype._considerPrunedTrials;
        _history = new CmaTrialHistory(AttrKeyGeneration, AttrKeyOptimizer, _considerPrunedTrials);
        _popsize = prototype._popsize;
        _kInit = prototype._kInit;
        _kAdapt = prototype._kAdapt;
    }

    /// <summary>
    ///     A new <see cref="VkdCmaSampler" /> with this one's configuration, for a <see cref="SamplerConcurrency.PerWorker" />
    ///     worker; the optimizer state lives in the storage and each trial reseeds it, as for CMA-ES (0 duplicate samples in
    ///     the measured eight-instance runs).
    /// </summary>
    /// <returns>
    ///     A fresh instance, or <see langword="null" /> (shared access) for a subclass or when the independent sampler has
    ///     no worker instance.
    /// </returns>
    internal override BaseSampler? CreateWorkerInstance()
    {
        if (GetType() != typeof(VkdCmaSampler))
            return null;
        BaseSampler? independent = _independentSampler.CreateWorkerInstance();
        return independent is null ? null : new VkdCmaSampler(this, independent);
    }

    /// <inheritdoc />
    public override void ReseedRng()
    {
        // _cmaRng needs no reseed here: relative sampling reseeds per trial (see SampleRelative).
        _independentSampler.ReseedRng();
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
        => RelativeSearchSpaceFilter.MultiValued(_searchSpace.Calculate(study), numericOnly: true);

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">The study has multiple objectives, but this sampler requires a scalar objective.</exception>
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        RaiseErrorIfMultiObjective(study);

        if (searchSpace.Count == 0)
            return new OrderedDict<string, object?>();

        _history.RefreshFromCache(study);
        if (_history.CompletedCount < _nStartupTrials)
            return new OrderedDict<string, object?>();

        var trans = new SearchSpaceTransform(searchSpace, transformStep: true, transform01: true);

        // transform01 puts every encoded coordinate in [0, 1].
        int nDim = trans.RawBounds.GetLength(0);

        // VkD-CMA requires n > 1 (a rank-k+diagonal model is meaningless in 1-D) → independent sampling.
        if (nDim < 2)
        {
            if (_warnIndependentSampling)
            {
                Logger.Warning(
                    "`VkdCmaSampler` requires a search space of dimension > 1. " +
                    $"`{_independentSampler.GetType().Name}` is used instead.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        var snapshot = OptimizerSnapshot<VkdCma>.Take(ref _snapshot, _history.LatestStateHolder, AttrKeyOptimizer, DeserializeOptimizer);
        var optimizer = snapshot?.Optimizer ?? InitOptimizer(nDim);

        if (optimizer.Dim != nDim)
        {
            if (_warnIndependentSampling)
            {
                Logger.Warning(
                    "`VkdCmaSampler` does not support dynamic search space. " +
                    $"`{_independentSampler.GetType().Name}` is used instead of `VkdCmaSampler`.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        var solutionTrials = _history.ReadGeneration(optimizer.Generation);

        if (solutionTrials.Count >= optimizer.PopulationSize)
        {
            var solutions = new List<(double[] X, double Value)>(optimizer.PopulationSize);
            for (int i = 0; i < optimizer.PopulationSize; i++)
            {
                var t = solutionTrials[i];
                // Re-derive x in optimizer space from the stored (clamped) params, so the optimizer learns
                // from the actually-evaluated points. Flip sign for maximization.
                double[] x = trans.TransformValues(t.Params);
                double y = study.Direction == StudyDirection.Minimize ? t.Value!.Value : -t.Value!.Value;
                solutions.Add((x, y));
            }

            optimizer.Tell(solutions);

            string optimizerStr = SerializeOptimizer(optimizer);
            OptimizerStateJson.WriteChunks(study.Storage, trial.TrialId, AttrKeyOptimizer, optimizerStr);
            snapshot = OptimizerSnapshot<VkdCma>.FromPersisted(optimizerStr, optimizer);
        }

        // Each trial reseeds so its single ask is reproducible and differs from its siblings' asks.
        int seed = (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 65536) + trial.Number;
        optimizer.ReseedRng(seed);

        // TPA generation: k is this candidate's 1-based position within the current generation.
        int k = solutionTrials.Count + 1;
        double[] cmaParams = optimizer.AskCandidate(k);
        for (int i = 0; i < nDim; i++)
            cmaParams[i] = Math.Min(Math.Max(cmaParams[i], 0.0), 1.0);   // clamp to the box

        study.Storage.SetTrialSystemAttr(trial.TrialId, AttrKeyGeneration, optimizer.Generation);

        // A candidate draw only changes the RNG, which is reseeded on the next ask.
        _snapshot = snapshot;
        return trans.UntransformValues(cmaParams);
    }

    private const string AttrPrefix = "vkdcma:";
    private static string AttrKeyGeneration => AttrPrefix + "generation";
    private static string AttrKeyOptimizer => AttrPrefix + "optimizer";

    /// <summary>Encodes the optimizer type and serializable state for storage on a trial.</summary>
    /// <remarks>
    ///     Written through <see cref="OptimizerStateJson" />, so a state that picks up a non-finite value (an
    ///     overflowing log-scale tracker, for example) is stored as named literals instead of failing the ask.
    /// </remarks>
    /// <param name="optimizer">Optimizer whose proposal and adaptation state are persisted.</param>
    /// <returns>A tagged JSON representation of the optimizer state.</returns>
    private static string SerializeOptimizer(VkdCma optimizer)
        => "vkdcma\n" + OptimizerStateJson.Serialize(optimizer.ToState());

    private OptimizerSnapshot<VkdCma>? _snapshot;

    /// <summary>Decodes a persisted optimizer tag and reconstructs its matching state type.</summary>
    /// <param name="optimizerStr">Tagged serialized optimizer state, after any chunk reassembly.</param>
    /// <returns>A new optimizer reconstructed from the tagged state; the caller may change it freely.</returns>
    /// <exception cref="System.NotSupportedException">The serialized optimizer tag is unknown.</exception>
    /// <exception cref="System.Text.Json.JsonException">The persisted optimizer payload is not valid JSON for its state type, or is the literal null.</exception>
    /// <exception cref="System.ArgumentException">The decoded state contains invalid optimizer constructor settings.</exception>
    /// <exception cref="System.ArgumentOutOfRangeException">The stored text has no <c>&lt;tag&gt;\n</c> line.</exception>
    private static VkdCma DeserializeOptimizer(string optimizerStr)
    {
        int nl = optimizerStr.IndexOf('\n');
        string tag = optimizerStr[..nl];
        string json = optimizerStr[(nl + 1)..];
        if (tag != "vkdcma")
            throw new NotSupportedException($"Unknown optimizer state tag '{tag}'.");
        VkdCmaState state = OptimizerStateJson.Deserialize<VkdCmaState>(json);
        return VkdCma.FromState(state);
    }


    /// <summary>Creates the initial optimizer in the transformed numerical box.</summary>
    /// <param name="nDim">Number of coordinates in the transformed unit box.</param>
    /// <returns>The initialized proposal optimizer.</returns>
    /// <remarks>
    ///     A requested initial rank at or above the dimension is lowered to <c>dimension − 1</c> here, with a warning: the
    ///     constructor could not check it, because the dimension is known only now.
    /// </remarks>
    private VkdCma InitOptimizer(int nDim)
    {
        var mean = new double[nDim];
        Array.Fill(mean, 0.5);
        const double sigma0 = 1.0 / 6.0;

        // The low-rank term holds at most nDim − 1 vectors (k < N, the bound VkD-CMA's own k-adaptation keeps). A larger
        // requested rank used to fail inside a trial: k = N made the low-rank update singular and every candidate NaN, and
        // k > N indexed past the rank arrays (QA-96 of docs/qa/QA_RUN_2026-12-11.md). Lowering it keeps the user's intent
        // ("start with as much rank as possible") within what the model can represent. The clamped value is what the
        // optimizer stores, so a restored optimizer never sees the oversized one.
        int? kInit = _kInit;
        if (kInit is { } requested && requested > nDim - 1)
        {
            Logger.Warning(string.Create(CultureInfo.InvariantCulture,
                $"`VkdCmaSampler`'s kInit={requested} is not below the search space's dimension {nDim}; " +
                $"using {nDim - 1}, the largest rank the low-rank term can hold."));
            kInit = nDim - 1;
        }

        int seed = (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 2147483646);
        return new VkdCma(mean, sigma0, seed: seed, populationSize: _popsize, kInit: kInit, kAdapt: _kAdapt);
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">The study has multiple objectives, but this sampler requires a scalar objective.</exception>
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        RaiseErrorIfMultiObjective(study);

        if (_warnIndependentSampling)
        {
            _history.RefreshFromCache(study);
            if (_history.CompletedCount >= _nStartupTrials)
                LogIndependentSampling(trial, paramName);
        }

        return _independentSampler.SampleIndependent(study, trial, paramName, paramDistribution);
    }

    /// <summary>Explains why the current parameter is delegated to the independent sampler.</summary>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="paramName">Name of the parameter being suggested or looked up.</param>
    private void LogIndependentSampling(FrozenTrial trial, string paramName)
    {
        Logger.Warning(string.Format(
            CultureInfo.InvariantCulture,
            IndependentSamplingWarningTemplate,
            paramName,
            trial.Number,
            _independentSampler.GetType().Name,
            GetType().Name,
            "dynamic search space and `CategoricalDistribution` are not supported by `VkdCmaSampler`"));
    }

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _independentSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        // Python `if trial.constraints:` — FrozenTrial.Constraints is never null (an empty dict when
        // unset), so warn only when at least one constraint was actually set on the trial.
        if (trial.Constraints.Count > 0)
            OptunaWarnings.Warn(
                "Constraints have been set, but VkdCmaSampler will not use them for optimization.",
                WarningCategory.UserWarning);
        _independentSampler.AfterTrial(study, trial, state, values);
    }
}
