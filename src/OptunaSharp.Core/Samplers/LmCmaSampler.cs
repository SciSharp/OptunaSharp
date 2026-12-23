// Sampler for LM-CMA — Limited-Memory Covariance Matrix Adaptation Evolution Strategy.
//
// Reference paper:
//   Ilya Loshchilov. "LM-CMA: an Alternative to L-BFGS for Large Scale Black-box Optimization."
//   Evolutionary Computation (MIT Press). arXiv:1511.00221 (2015).  https://arxiv.org/abs/1511.00221
//
// This sampler drives the paper-identical `LmCma` optimizer (see LmCma.cs) through the Optuna
// study protocol. The two protocol-forced concessions to the paper (box-clamping and non-mirrored
// per-trial driving) are documented on the type <summary> below.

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
///     A sampler driving the paper-identical <see cref="LmCma" /> optimizer — Limited-Memory CMA-ES
///     (Ilya Loshchilov, <i>"LM-CMA: an Alternative to L-BFGS for Large Scale Black-box Optimization"</i>,
///     Evolutionary Computation 2015; arXiv:1511.00221). LM-CMA stores only <c>m ≪ n</c> direction vectors
///     and reconstructs the Cholesky factor on the fly (<c>O(mn)</c> memory and per-sample time, no
///     eigendecomposition), which targets very high-dimensional search spaces where full <see cref="Cma" />'s
///     <c>O(n²)</c> covariance is impractical. On low-dimensional / ill-conditioned problems it converges
///     more slowly than full CMA-ES — that is the documented large-scale trade-off, not a defect.
///
///     <para><b>Distinct from <see cref="CmaEsSampler" />.</b> This is a separate, standalone sampler, not a
///     flag on <see cref="CmaEsSampler" />: LM-CMA shares none of that sampler's <c>with_margin</c> /
///     <c>use_separable_cma</c> / warm-start / restart machinery, and reusing it would force-fit features the
///     paper does not define. LM-CMA is <b>not</b> part of the Optuna ecosystem (no <c>cmaes</c> class, no
///     Optuna sampler, no OptunaHub package), so — unlike the other CMA variants — this is a native
///     paper-faithful implementation validated by convergence, with no upstream to bit-match.</para>
///
///     <para><b>Two paper concessions the per-trial protocol forces (both documented on the optimizer):</b>
///     (1) LM-CMA (the paper) is <b>unconstrained</b>; Optuna needs in-box params, so the sampler <b>clamps</b>
///     each asked candidate to the transformed bounds and the next <c>tell</c> re-derives x from the stored
///     (clamped) params — the optimizer learns from the actually-evaluated points. (2) Optuna asks one
///     candidate per trial from freshly-restored state, which cannot carry the intra-generation mirror
///     pairing (Alg. 7 l.9–10), so the sampler drives the <b>non-mirrored</b> generation via
///     <see cref="LmCma.AskCandidate" />, passing the true generation position so SelectSubset's <c>k==1</c>
///     boost still fires once per generation.</para>
///
///     <para>Categorical parameters and single-value distributions are handled by the independent sampler,
///     as in <see cref="CmaEsSampler" />. The optimizer needs <c>n &gt; 1</c>; a single-dimensional relative
///     space falls back to independent sampling.</para>
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(sampler: new LmCmaSampler(seed: 42));
///     study.Optimize(t =>
///     {
///         double s = 0;
///         for (int i = 0; i &lt; 20; i++) { double x = t.SuggestFloat($"x{i}", -5, 5); s += x * x; }
///         return s;
///     }, nTrials: 200);
///     </code>
/// </example>
public sealed class LmCmaSampler : BaseSampler
{
    private static readonly Logger Logger = OptunaLogging.GetLogger("optuna.samplers.lm_cmaes");

    private readonly BaseSampler _independentSampler;
    private readonly int _nStartupTrials;
    private bool _warnIndependentSampling;
    private readonly LazyRandomState _cmaRng;
    private readonly IntersectionSearchSpace _searchSpace;
    private readonly CmaTrialHistory _history;
    private readonly bool _considerPrunedTrials;
    private readonly int? _popsize;
    private readonly int? _nVectors;

    // Per study: the candidate each running trial received (generation, clamped point in the optimizer's unit box), so
    // a point a running trial evaluates is not handed out again. Entries leave with AfterTrial. Guarded by the
    // sampler's monitor, like every hook.
    private readonly HandedOutPoints _handedOut = new();

    // Trials sampled independently on purpose because every redraw met a point a running trial holds; their
    // independent draws are not warned about. Guarded by the sampler's monitor.
    private readonly OverrunTrials _overrun = new();

    /// <param name="nStartupTrials">Independent sampling is used until this many trials finish.</param>
    /// <param name="independentSampler">Sampler for parameters outside the relative search space (default <see cref="RandomSampler" />).</param>
    /// <param name="warnIndependentSampling">Emit a warning when a parameter is sampled independently.</param>
    /// <param name="seed">Random seed for LM-CMA.</param>
    /// <param name="considerPrunedTrials">If <c>true</c>, PRUNED trials are considered for sampling (experimental).</param>
    /// <param name="popsize">Population size λ (default <c>4 + ⌊3 ln n⌋</c>, the paper's value). At least 2: the
    ///     recombination keeps μ = ⌊λ/2⌋ parents, and μ = 0 leaves no weights to recombine.</param>
    /// <param name="nVectors">Number of stored direction vectors m (default <c>4 + ⌊3 ln n⌋</c>; the paper notes ≈√n can
    ///     do better when memory allows). At least 2: once the store is full, the update replaces one of the two closest
    ///     consecutive vectors, which needs a pair.</param>
    /// <summary>Configures limited-memory covariance adaptation for a fixed numerical search space.</summary>
    /// <exception cref="ArgumentException"><paramref name="popsize" /> or <paramref name="nVectors" /> is given and below 2.</exception>
    /// <remarks>
    ///     Both values are checked here rather than when the optimizer is built: the optimizer is built at the first
    ///     relative sample, inside a trial, so a value accepted here used to fail a later trial instead (QA-96 of
    ///     <c>docs/qa/QA_RUN_2026-12-11.md</c>: <c>nVectors</c> 0 or 1 threw <see cref="IndexOutOfRangeException" /> once
    ///     the store filled, a negative one <see cref="OverflowException" />, and <c>popsize</c> 1 drove every candidate to
    ///     NaN).
    /// </remarks>
    public LmCmaSampler(
        int nStartupTrials = 1,
        BaseSampler? independentSampler = null,
        bool warnIndependentSampling = true,
        int? seed = null,
        bool considerPrunedTrials = false,
        int? popsize = null,
        int? nVectors = null)
    {
        if (popsize is < 2)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"popsize must be at least 2, got {popsize}."), nameof(popsize));
        if (nVectors is < 2)
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"nVectors must be at least 2, got {nVectors}."), nameof(nVectors));
        _independentSampler = independentSampler ?? new RandomSampler(seed);
        _nStartupTrials = nStartupTrials;
        _warnIndependentSampling = warnIndependentSampling;
        _cmaRng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();
        _considerPrunedTrials = considerPrunedTrials;
        _history = new CmaTrialHistory(AttrKeyGeneration, AttrKeyOptimizer, _considerPrunedTrials);
        _popsize = popsize;
        _nVectors = nVectors;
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

        // LM-CMA requires n > 1 (a rank-one direction store is meaningless in 1-D) → independent sampling.
        if (nDim < 2)
        {
            if (_warnIndependentSampling)
            {
                Logger.Warning(
                    "`LmCmaSampler` requires a search space of dimension > 1. " +
                    $"`{_independentSampler.GetType().Name}` is used instead.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        var snapshot = OptimizerSnapshot<LmCma>.Take(ref _snapshot, _history.LatestStateHolder, AttrKeyOptimizer, DeserializeOptimizer);
        var optimizer = snapshot?.Optimizer ?? InitOptimizer(nDim);

        if (optimizer.Dim != nDim)
        {
            if (_warnIndependentSampling)
            {
                Logger.Warning(
                    "`LmCmaSampler` does not support dynamic search space. " +
                    $"`{_independentSampler.GetType().Name}` is used instead of `LmCmaSampler`.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        var solutionTrials = _history.SolutionTrials(optimizer.Generation);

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
            snapshot = OptimizerSnapshot<LmCma>.FromPersisted(optimizerStr, optimizer);
        }

        // Each trial reseeds so its single ask is reproducible and differs from its siblings' asks.
        int seed = (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 65536) + trial.Number;
        optimizer.ReseedRng(seed);

        // Non-mirrored generation: k is this candidate's 1-based position within the current generation.
        int k = solutionTrials.Count + 1;
        // A Rademacher candidate is one of few points per generation (mean ± σ along each stored direction), so
        // workers asking at the same time drew the same point: 8-9 of 64 trials at 8 workers. Hand out the first draw
        // no other running trial of this generation is evaluating. A sequential run has no such trial, so it never
        // redraws and its RNG stream, and seeded results, are unchanged; its own repeats of finished points (as many
        // sequentially) are the algorithm's and stay.
        double[]? claimed = _handedOut.Claim(study, trial, optimizer.Generation,
            (optimizer, k), static s => s.optimizer.AskCandidate(s.k));
        if (claimed is null)
        {
            // No free point within the redraws: sample this trial independently instead of handing out a point
            // another worker is evaluating. It joins no generation, as its generation is never stamped.
            _overrun.Add(study, trial.Number);
            return new OrderedDict<string, object?>();
        }

        study.Storage.SetTrialSystemAttr(trial.TrialId, AttrKeyGeneration, optimizer.Generation);

        // A candidate draw only changes the RNG, which is reseeded on the next ask.
        _snapshot = snapshot;
        return trans.UntransformValues(claimed);
    }

    private const string AttrPrefix = "lmcma:";
    private static string AttrKeyGeneration => AttrPrefix + "generation";
    private static string AttrKeyOptimizer => AttrPrefix + "optimizer";

    /// <summary>Encodes the optimizer type and serializable state for storage on a trial.</summary>
    /// <remarks>
    ///     The state carries the previous generation's fitness values, so an infinite objective value reaches
    ///     it; <see cref="OptimizerStateJson" /> keeps ±inf and NaN as named JSON literals instead of failing.
    /// </remarks>
    /// <param name="optimizer">Optimizer whose proposal and adaptation state are persisted.</param>
    /// <returns>A tagged JSON representation of the optimizer state.</returns>
    private static string SerializeOptimizer(LmCma optimizer)
        => "lmcma\n" + OptimizerStateJson.Serialize(optimizer.ToState());

    private OptimizerSnapshot<LmCma>? _snapshot;

    /// <summary>Decodes a persisted optimizer tag and reconstructs its matching state type.</summary>
    /// <param name="optimizerStr">Tagged serialized optimizer state, after any chunk reassembly.</param>
    /// <returns>A new optimizer reconstructed from the tagged state; the caller may change it freely.</returns>
    /// <exception cref="System.NotSupportedException">The serialized optimizer tag is unknown.</exception>
    /// <exception cref="System.Text.Json.JsonException">The persisted optimizer payload is not valid JSON for its state type, or is the literal null.</exception>
    /// <exception cref="System.ArgumentException">The decoded state contains invalid optimizer constructor settings.</exception>
    /// <exception cref="System.ArgumentOutOfRangeException">The stored text has no <c>&lt;tag&gt;\n</c> line.</exception>
    private static LmCma DeserializeOptimizer(string optimizerStr)
    {
        int nl = optimizerStr.IndexOf('\n');
        string tag = optimizerStr[..nl];
        string json = optimizerStr[(nl + 1)..];
        if (tag != "lmcma")
            throw new NotSupportedException($"Unknown optimizer state tag '{tag}'.");
        LmCmaState state = OptimizerStateJson.Deserialize<LmCmaState>(json);
        return LmCma.FromState(state);
    }


    /// <summary>Creates the initial optimizer in the transformed numerical box.</summary>
    /// <param name="nDim">Number of coordinates in the transformed unit box.</param>
    /// <returns>The initialized proposal optimizer.</returns>
    private LmCma InitOptimizer(int nDim)
    {
        var mean = new double[nDim];
        Array.Fill(mean, 0.5);
        const double sigma0 = 1.0 / 6.0;

        int seed = (int)NumPyDraws.RandInt(_cmaRng.Rng, 1, 2147483646);
        return new LmCma(mean, sigma0, seed: seed, populationSize: _popsize, nVectors: _nVectors);
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">The study has multiple objectives, but this sampler requires a scalar objective.</exception>
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        RaiseErrorIfMultiObjective(study);

        // An overrun trial is independent on purpose (no free point was found), so it is not warned about.
        if (_warnIndependentSampling && !_overrun.Contains(study, trial.Number))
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
            "dynamic search space and `CategoricalDistribution` are not supported by `LmCmaSampler`"));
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
                "Constraints have been set, but LmCmaSampler will not use them for optimization.",
                WarningCategory.UserWarning);
        _overrun.Remove(study, trial.Number);
        _handedOut.Forget(study, trial.Number);
        _independentSampler.AfterTrial(study, trial, state, values);
    }
}
