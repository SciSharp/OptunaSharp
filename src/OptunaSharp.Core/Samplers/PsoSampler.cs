// Sampler for Particle Swarm Optimization (PSO) — Kennedy & Eberhart's canonical scalar swarm baseline.
//
// References:
//   James Kennedy and Russell Eberhart. "Particle Swarm Optimization." Proc. IEEE Int. Conf. on
//   Neural Networks, 1995.
//   Yuhui Shi and Russell Eberhart. "A Modified Particle Swarm Optimizer." Proc. IEEE Congress on
//   Evolutionary Computation, 1998 (the linearly-decreasing inertia weight).
//
// This sampler drives the textbook-faithful `Pso` optimizer (see Pso/Pso.cs) through the Optuna study
// protocol, following the `DifferentialEvolutionSampler` idiom exactly: the optimizer state is serialized
// into trial system attrs (so a PSO study resumes across process boundaries / distributed workers), each
// trial re-seeds the optimizer and asks a single candidate, and every asked candidate is clamped to the
// transformed unit box. Optuna itself has no PSO sampler (and `cmaes` no PSO class). OptunaHub has one
// (`samplers/pso`, `PSOSampler`, since 2025-09), but this port follows Kennedy & Eberhart with Shi &
// Eberhart's decreasing inertia, not that package, so parameters, defaults and seeded trajectories differ
// (the map is in the class remarks; QA-70 of docs/qa/PARITY_QA_2026-11-10.md, where the owner chose on
// 2026-11-12 to keep this port). Like `DifferentialEvolutionSampler` / `LmCmaSampler` it is a native
// implementation validated by convergence, with no upstream trajectory to bit-match. Plan 07 baseline.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Samplers.ParticleSwarm;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers;

/// <summary>
///     A sampler driving a textbook-faithful global-best <see cref="Pso" /> Particle Swarm optimizer
///     (Kennedy &amp; Eberhart 1995; Shi &amp; Eberhart 1998 inertia weight) through the Optuna protocol.
///     PSO maintains a swarm of particles, each carrying a position, a velocity and a personal-best
///     memory, and the swarm shares one global best; each particle's velocity is nudged toward its
///     personal best and the global best (with an inertia term), giving a robust derivative-free scalar
///     optimizer that complements <see cref="CmaEsSampler" /> and <see cref="DifferentialEvolutionSampler" />
///     as a benchmark baseline.
///
///     <para><b>Bootstrapping.</b> PSO needs an initial swarm before it can move particles, so the first
///     <c>max(nStartupTrials, populationSize)</c> completed trials are drawn by the independent sampler and
///     become the initial swarm (velocities start at rest); swarm moves are proposed from then on.</para>
///
///     <para><b>Two protocol concessions (as <see cref="DifferentialEvolutionSampler" />):</b> (1) the
///     canonical PSO velocity/position update is <b>unconstrained</b>, so each asked candidate is
///     <b>clamped</b> to the transformed unit box and the next generation recovers each particle's realized
///     velocity as <c>x_evaluated − x_previous</c> (a velocity reset on bound contact — a standard PSO
///     bound-handling rule). (2) The per-trial protocol asks one candidate per trial from freshly-restored
///     state; each trial is stamped with its <c>generation</c> and its <c>target index</c> so the swarm's
///     update pairs each evaluated position with the right particle once the generation completes.</para>
///
///     <para><b>Inertia schedule.</b> Optuna is trial-budget-driven and does not expose a maximum
///     generation to the sampler, so the linearly-decreasing inertia weight decays from <c>w</c> to
///     <c>wMin</c> over <c>inertiaDecayGenerations</c> generations (constant at <c>wMin</c> thereafter).
///     Categorical parameters and single-value distributions are handled by the independent sampler, as in
///     <see cref="CmaEsSampler" />.</para>
///
///     <para><b>Not OptunaHub's <c>PSOSampler</c>.</b> OptunaHub's <c>samplers/pso</c> is another PSO, with a
///     constant inertia, which this class does not follow, so a study moved over from it gets other defaults and
///     other trials (registry pinned in <c>refs/optunahub-registry</c>):</para>
///     <list type="table">
///         <listheader><term>OptunaHub <c>PSOSampler</c></term><description>This class</description></listheader>
///         <item><term><c>n_particles=10</c></term><description><c>popsize</c>: <c>max(10, 4 + ⌊3 ln d⌋)</c></description></item>
///         <item><term><c>inertia=0.5</c>, constant</term><description><c>w = 0.9</c> decreasing linearly to
///             <c>wMin = 0.4</c> over <c>inertiaDecayGenerations = 100</c></description></item>
///         <item><term><c>cognitive=1.5</c>, <c>social=1.5</c></term><description><c>c1 = c2 = 1.49445</c></description></item>
///         <item><term>velocity clamped to the full range of each parameter</term><description><c>maxVelocityRate = 0.2</c>
///             of the unit box</description></item>
///         <item><term><c>search_space</c>, <c>seed</c></term><description><c>seed</c>; the search space is inferred; plus
///             <c>nStartupTrials</c>, <c>independentSampler</c>, <c>warnIndependentSampling</c></description></item>
///     </list>
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(sampler: new PsoSampler(seed: 42));
///     study.Optimize(t =>
///     {
///         double s = 0;
///         for (int i = 0; i &lt; 10; i++) { double x = t.SuggestFloat($"x{i}", -5, 5); s += x * x; }
///         return s;
///     }, nTrials: 400);
///     </code>
/// </example>
public sealed class PsoSampler : BaseSampler
{
    // system_attrs values must stay under 2046 characters on RDBStorage (same limit as CmaEsSampler).
    private const int SystemAttrMaxLength = 2045;

    private static readonly Logger Logger = OptunaLogging.GetLogger("optuna.samplers.pso");

    private readonly BaseSampler _independentSampler;
    private readonly int _nStartupTrials;
    private bool _warnIndependentSampling;
    private readonly LazyRandomState _psoRng;
    private readonly IntersectionSearchSpace _searchSpace;
    private readonly int? _popsize;
    private readonly double _w0;
    private readonly double _w1;
    private readonly int _inertiaDecayGenerations;
    private readonly double _c1;
    private readonly double _c2;
    private readonly double _maxVelocityRate;

    // Trials sampled independently on purpose because every particle of the generation was held by a running
    // trial, or every redraw met a point a running trial holds; their independent draws are not warned about.
    // Guarded by the sampler's monitor, like every hook.
    private readonly OverrunTrials _overrun = new();

    // Per study: the position each running trial received (generation, clamped point in the optimizer's unit box), so
    // a point a running trial evaluates is not handed out again. Entries leave with AfterTrial. Guarded by the
    // sampler's monitor.
    private readonly HandedOutPoints _handedOut = new();

    /// <param name="nStartupTrials">Minimum independent trials before PSO begins; PSO always waits for at
    ///     least <c>populationSize</c> completed trials to seed the initial swarm, whichever is larger.</param>
    /// <param name="independentSampler">Sampler for parameters outside the relative search space (default <see cref="RandomSampler" />).</param>
    /// <param name="warnIndependentSampling">Emit a warning when a parameter is sampled independently.</param>
    /// <param name="seed">Random seed for PSO.</param>
    /// <param name="popsize">Swarm size (default <c>max(10, 4 + ⌊3 ln d⌋)</c>; must be ≥ 2).</param>
    /// <param name="w">Initial inertia weight (Shi &amp; Eberhart's <c>w_max</c>, default 0.9).</param>
    /// <param name="wMin">Final inertia weight (Shi &amp; Eberhart's <c>w_min</c>, default 0.4).</param>
    /// <param name="inertiaDecayGenerations">Generations over which the inertia weight decays linearly from
    ///     <paramref name="w" /> to <paramref name="wMin" /> (default 100).</param>
    /// <param name="c1">Cognitive (personal-best) acceleration coefficient (default 1.49445).</param>
    /// <param name="c2">Social (global-best) acceleration coefficient (default 1.49445).</param>
    /// <param name="maxVelocityRate">Per-coordinate velocity clamp as a fraction of the box width (default 0.2).</param>
    /// <summary>Configures particle velocities, inertia decay, and independent startup sampling.</summary>
    /// <exception cref="System.ArgumentException">The requested population size is below two or maximum velocity rate is nonpositive.</exception>
    public PsoSampler(
        int nStartupTrials = 1,
        BaseSampler? independentSampler = null,
        bool warnIndependentSampling = true,
        int? seed = null,
        int? popsize = null,
        double w = 0.9,
        double wMin = 0.4,
        int inertiaDecayGenerations = 100,
        double c1 = 1.49445,
        double c2 = 1.49445,
        double maxVelocityRate = 0.2)
    {
        if (popsize is int p && p < 2)
            throw new ArgumentException("populationSize must be at least 2.", nameof(popsize));
        if (maxVelocityRate <= 0.0)
            throw new ArgumentException("maxVelocityRate must be positive.", nameof(maxVelocityRate));

        _independentSampler = independentSampler ?? new RandomSampler(seed);
        _nStartupTrials = nStartupTrials;
        _warnIndependentSampling = warnIndependentSampling;
        _psoRng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();
        _popsize = popsize;
        _w0 = w;
        _w1 = wMin;
        _inertiaDecayGenerations = inertiaDecayGenerations;
        _c1 = c1;
        _c2 = c2;
        _maxVelocityRate = maxVelocityRate;
    }

    /// <inheritdoc />
    public override void ReseedRng()
    {
        // _psoRng needs no reseed here: relative sampling reseeds per trial (see SampleRelative).
        _independentSampler.ReseedRng();
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        var calculated = _searchSpace.Calculate(study);
        // Calculate returns a sorted dictionary of its own on every call. When every distribution is a numerical one with
        // more than one value (the usual case) it already is the result, entry for entry, and is handed out instead of
        // copied (2026-12-08 perf pass; nothing else holds it, see RelativeSearchSpaceFilter). Otherwise the copy is sized
        // for the whole calculated space instead of growing from empty on every trial.
        if (RelativeSearchSpaceFilter.IsAllNumericMultiValued(calculated))
            return calculated;

        var searchSpace = new OrderedDict<string, BaseDistribution>(calculated.Count);
        foreach (var (name, distribution) in calculated)
        {
            // A single-valued distribution is sampled inside Trial; a categorical one is unsupported.
            if (distribution.Single()) continue;
            if (distribution is not FloatDistribution && distribution is not IntDistribution) continue;
            searchSpace[name] = distribution;
        }
        return searchSpace;
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">The study has multiple objectives, but this sampler requires a scalar objective.</exception>
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        RaiseErrorIfMultiObjective(study);

        if (searchSpace.Count == 0)
            return new OrderedDict<string, object?>();

        var completedTrials = GetTrials(study);

        // The optimizer works in the transformed unit box [0,1]^d; clamp to that box (PSO is unconstrained).
        var trans = new SearchSpaceTransform(searchSpace, transformStep: true, transform01: true);
        double[] boundsFlat = trans.Bounds.ToArray<double>();
        int nDim = boundsFlat.Length / 2;
        var lower = new double[nDim];
        var upper = new double[nDim];
        for (int i = 0; i < nDim; i++) { lower[i] = boundsFlat[i * 2]; upper[i] = boundsFlat[i * 2 + 1]; }

        int popsize = _popsize ?? Pso.DefaultPopulationSize(nDim);

        // PSO needs a full initial swarm before it can move particles.
        if (completedTrials.Count < Math.Max(_nStartupTrials, popsize))
            return new OrderedDict<string, object?>();

        var optimizer = RestoreOptimizer(completedTrials)
                        ?? BuildInitialOptimizer(completedTrials, trans, nDim, popsize, study.Direction);
        if (optimizer is null)
            return new OrderedDict<string, object?>();

        if (optimizer.Dim != nDim)
        {
            if (_warnIndependentSampling)
            {
                Logger.Warning(
                    "`PsoSampler` does not support dynamic search space. " +
                    $"`{_independentSampler.GetType().Name}` is used instead of `PsoSampler`.");
                _warnIndependentSampling = false;
            }
            return new OrderedDict<string, object?>();
        }

        // Complete a generation once all NP target-ordered particles have finished, then re-serialize.
        var solutionTrials = GetSolutionTrials(completedTrials, optimizer.Generation);
        if (solutionTrials.Count >= optimizer.PopulationSize)
        {
            var solutions = new List<(double[] X, double Value)>(optimizer.PopulationSize);
            foreach (var t in solutionTrials.Take(optimizer.PopulationSize))
            {
                double[] x = trans.Transform(t.Params).ToArray<double>();
                double y = study.Direction == StudyDirection.Minimize ? t.Value!.Value : -t.Value!.Value;
                solutions.Add((x, y));
            }
            optimizer.Tell(solutions);

            string optimizerStr = SerializeOptimizer(optimizer);
            foreach (var (key, value) in SplitOptimizerStr(optimizerStr))
                study.Storage.SetTrialSystemAttr(trial.TrialId, key, value);

            solutionTrials = GetSolutionTrials(completedTrials, optimizer.Generation);
        }

        // Target index (particle) within the current generation (0-based): the first particle no finished or running
        // trial of the generation holds. Counting only the finished ones gave every worker asking at the same time
        // the same particle, and past the population clamped them all onto the last one: at nJobs 8, 1-9 of 64 trials
        // received a point a running trial already had. A sequential run holds only its finished particles
        // 0..count-1, so the target is still solutionTrials.Count and seeded runs are unchanged.
        if (FirstFreeParticle(study, trial, optimizer.Generation, optimizer.PopulationSize, solutionTrials) is not int target)
        {
            // Every particle is held by a running trial (more workers than particles): rather than hand this trial a
            // particle another worker is evaluating, sample it independently. It joins no generation, as its
            // generation and index are never stamped.
            _overrun.Add(study, trial.Number);
            return new OrderedDict<string, object?>();
        }

        // Each trial reseeds so its single ask is reproducible and differs from its siblings' asks.
        int seed = (int)_psoRng.Rng.randint(1, 65536) + trial.Number;
        optimizer.ReseedRng(seed);

        double[] psoParams = optimizer.AskCandidate(target);
        for (int i = 0; i < nDim; i++)
            psoParams[i] = Math.Min(Math.Max(psoParams[i], lower[i]), upper[i]);   // clamp to the box

        // Distinct particles do not make distinct points: particles flying out of the box clamp onto the same face or
        // corner, and two particles that converged on one point move alike. Hand out the first draw no other running
        // trial of the generation is evaluating; a particle at rest at the global best moves nowhere whatever it
        // draws, so its trial ends up sampled independently. A sequential run has no such trial, so it never redraws
        // and its RNG stream, and seeded results, are unchanged.
        double[]? claimed = _handedOut.Claim(study, trial, optimizer.Generation, psoParams, () =>
        {
            double[] next = optimizer.AskCandidate(target);
            for (int i = 0; i < nDim; i++)
                next[i] = Math.Min(Math.Max(next[i], lower[i]), upper[i]);   // clamp to the box
            return next;
        });
        if (claimed is null)
        {
            // Every redraw met a held point: sample this trial independently instead of handing out a point another
            // worker is evaluating. It joins no generation, as its generation and index are never stamped.
            _overrun.Add(study, trial.Number);
            return new OrderedDict<string, object?>();
        }

        psoParams = claimed;
        study.Storage.SetTrialSystemAttr(trial.TrialId, AttrKeyGeneration, optimizer.Generation);
        study.Storage.SetTrialSystemAttr(trial.TrialId, AttrKeyIndex, target);

        // View the candidate zero-copy; Untransform copies it into a managed dict, so dispose here.
        using NDArray nd = np.array(psoParams, copy: false);
        return trans.Untransform(nd);
    }

    /// <summary>Builds the first population from compatible completed trials when enough individuals are available.</summary>
    /// <param name="completedTrials">Completed trial snapshots used as historical observations.</param>
    /// <param name="trans">Search-space transform between external parameter values and the numerical box.</param>
    /// <param name="nDim">Number of numerical decision coordinates.</param>
    /// <param name="popsize">Number of individuals evaluated per generation.</param>
    /// <param name="direction">Whether objective values are minimized or maximized.</param>
    /// <returns>The initialized population optimizer, or null when compatible startup history is insufficient.</returns>
    private Pso? BuildInitialOptimizer(
        List<FrozenTrial> completedTrials, SearchSpaceTransform trans, int nDim, int popsize, StudyDirection direction)
    {
        // The first NP completed trials (by number) that carry the full relative param set become the
        // initial swarm; their objective values (minimization) seed the personal/global bests.
        var pop = new List<double[]>(popsize);
        var vals = new List<double>(popsize);
        foreach (var t in completedTrials.OrderBy(t => t.Number))
        {
            if (t.Value is null) continue;
            double[] x;
            try { x = trans.Transform(t.Params).ToArray<double>(); }
            catch (Exception) { continue; }
            if (x.Length != nDim) continue;
            pop.Add(x);
            vals.Add(direction == StudyDirection.Minimize ? t.Value.Value : -t.Value.Value);
            if (pop.Count == popsize) break;
        }
        // The startup gate guarantees ≥ popsize completed trials, but a dynamic space could still starve
        // this — fall back to waiting (independent sampling) rather than a malformed optimizer.
        if (pop.Count < popsize) return null;
        return new Pso(pop.ToArray(), vals.ToArray(),
            _w0, _w1, _inertiaDecayGenerations, _c1, _c2, _maxVelocityRate, seed: null);
    }

    // ---- optimizer (de)serialization (mirrors DifferentialEvolutionSampler) -----------------------

    private const string AttrPrefix = "pso:";
    private static string AttrKeyGeneration => AttrPrefix + "generation";
    private static string AttrKeyIndex => AttrPrefix + "index";
    private static string AttrKeyOptimizer => AttrPrefix + "optimizer";

    /// <summary>Reassembles serialized optimizer chunks in numeric chunk order.</summary>
    /// <param name="optimizerAttrs">Stored serialized optimizer chunks keyed by chunk identifier.</param>
    /// <returns>The full serialized optimizer string in chunk-index order.</returns>
    private static string ConcatOptimizerAttrs(IReadOnlyDictionary<string, string> optimizerAttrs)
        => string.Concat(Enumerable.Range(0, optimizerAttrs.Count)
            .Select(i => optimizerAttrs[string.Create(CultureInfo.InvariantCulture, $"{AttrKeyOptimizer}:{i}")]));

    /// <summary>Splits a serialized optimizer into storage-sized system-attribute chunks.</summary>
    /// <param name="optimizerStr">Tagged serialized optimizer state, after any chunk reassembly.</param>
    /// <returns>Chunk-indexed system attributes within the storage string-length limit.</returns>
    private static Dictionary<string, string> SplitOptimizerStr(string optimizerStr)
    {
        int optimizerLen = optimizerStr.Length;
        var attrs = new Dictionary<string, string>();
        int chunks = (int)Math.Ceiling(optimizerLen / (double)SystemAttrMaxLength);
        for (int i = 0; i < chunks; i++)
        {
            int start = i * SystemAttrMaxLength;
            int end = Math.Min((i + 1) * SystemAttrMaxLength, optimizerLen);
            attrs[string.Create(CultureInfo.InvariantCulture, $"{AttrKeyOptimizer}:{i}")] = optimizerStr[start..end];
        }
        return attrs;
    }

    /// <summary>Encodes the optimizer type and serializable state for storage on a trial.</summary>
    /// <remarks>
    ///     The state holds the personal-best and global-best fitness, which start at +inf and take on any
    ///     infinite objective value; <see cref="OptimizerStateJson" /> keeps ±inf and NaN as named JSON literals.
    /// </remarks>
    /// <param name="optimizer">Optimizer whose proposal and adaptation state are persisted.</param>
    /// <returns>A tagged JSON representation of the optimizer state.</returns>
    private static string SerializeOptimizer(Pso optimizer)
        => "pso\n" + OptimizerStateJson.Serialize(optimizer.ToState());

    /// <summary>
    ///     The last stored optimizer text this instance parsed, and the state parsed from it (plan 15, as
    ///     <c>DifferentialEvolutionSampler</c> keeps it): the text changes once per generation, and every ask in between
    ///     parsed the same JSON again. Guarded by the sampler's monitor, like every hook; a per-worker instance has its
    ///     own.
    /// </summary>
    /// <remarks>
    ///     Safe to share across asks because FromState never changes the state it reads: the <see cref="Pso" /> constructor clones the positions and values it is given, and FromState then assigns fresh clones of every evolving array. A parse that throws
    ///     stores nothing, so the next ask parses (and throws) again, as before.
    /// </remarks>
    private (string Text, PsoState State)? _parsedState;

    /// <summary>Decodes a persisted optimizer tag and reconstructs its matching state type.</summary>
    /// <param name="optimizerStr">Tagged serialized optimizer state, after any chunk reassembly.</param>
    /// <returns>A new optimizer reconstructed from the tagged state; the caller may change it freely.</returns>
    /// <exception cref="System.NotSupportedException">The serialized optimizer tag is unknown.</exception>
    /// <exception cref="System.Text.Json.JsonException">The persisted optimizer payload is not valid JSON for its state type, or is the literal null.</exception>
    /// <exception cref="System.ArgumentException">The decoded state contains invalid optimizer constructor settings.</exception>
    /// <exception cref="System.ArgumentOutOfRangeException">The stored text has no <c>&lt;tag&gt;\n</c> line.</exception>
    /// <remarks>Parses the JSON only when the text differs from the last one parsed (<see cref="_parsedState" />); a new optimizer is built from the state every time.</remarks>
    private Pso DeserializeOptimizer(string optimizerStr)
    {
        // The same stored text as the last parse: the same state, without parsing the JSON again (see _parsedState).
        // The whole text, tag included, is the key, so a hit has passed the tag check before.
        if (_parsedState is { } parsed && string.Equals(parsed.Text, optimizerStr, StringComparison.Ordinal))
            return Pso.FromState(parsed.State);

        int nl = optimizerStr.IndexOf('\n');
        string tag = optimizerStr[..nl];
        string json = optimizerStr[(nl + 1)..];
        if (tag != "pso")
            throw new NotSupportedException($"Unknown optimizer state tag '{tag}'.");
        PsoState state = OptimizerStateJson.Deserialize<PsoState>(json);
        _parsedState = (optimizerStr, state);
        return Pso.FromState(state);
    }

    /// <summary>Finds the newest stored optimizer snapshot in completed trial history.</summary>
    /// <param name="completedTrials">Completed trial snapshots used as historical observations.</param>
    /// <returns>The newest available optimizer, or null when no stored snapshot exists.</returns>
    /// <exception cref="System.NotSupportedException">The newest stored snapshot carries an unknown optimizer tag.</exception>
    /// <exception cref="System.Text.Json.JsonException">The newest stored snapshot's payload is not valid JSON for the state type.</exception>
    /// <exception cref="System.ArgumentException">The decoded state contains invalid optimizer constructor settings.</exception>
    private Pso? RestoreOptimizer(List<FrozenTrial> completedTrials)
    {
        for (int idx = completedTrials.Count - 1; idx >= 0; idx--)
        {
            var trial = completedTrials[idx];
            var optimizerAttrs = trial.SystemAttrs
                .Where(kv => kv.Key.StartsWith(AttrKeyOptimizer, StringComparison.Ordinal))
                .ToDictionary(kv => kv.Key, kv => (string)kv.Value!);
            if (optimizerAttrs.Count == 0) continue;
            return DeserializeOptimizer(ConcatOptimizerAttrs(optimizerAttrs));
        }
        return null;
    }

    /// <inheritdoc />
    /// <exception cref="NumSharp.ValueError">The study has multiple objectives, but this sampler requires a scalar objective.</exception>
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        RaiseErrorIfMultiObjective(study);

        // An overrun trial is independent on purpose (every particle was held), so it is not warned about.
        if (_warnIndependentSampling && !_overrun.Contains(study, trial.Number))
        {
            var completeTrials = GetTrials(study);
            if (completeTrials.Count >= _nStartupTrials)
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
            "dynamic search space and `CategoricalDistribution` are not supported by `PsoSampler`"));
    }

    /// <summary>Collects historical trials eligible for this sampler, applying its completed/pruned-trial policy.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <returns>Trial snapshots eligible for the sampler history.</returns>
    private List<FrozenTrial> GetTrials(Study study)
    {
        List<FrozenTrial> all = study.GetTrialsInternal(deepcopy: false, states: null, useCache: true);
        // Sized for the whole history (plan 15): nearly every trial is complete, so the list never regrows on an ask.
        var completeTrials = new List<FrozenTrial>(all.Count);
        foreach (var t in all)
            if (t.State == TrialState.Complete)
                completeTrials.Add(t);
        return completeTrials;
    }

    /// <summary>
    ///     The first particle of <paramref name="generation" /> that no finished trial and no other running trial of the
    ///     generation holds, so concurrent asks never evaluate one particle twice.
    /// </summary>
    /// <param name="study">
    ///     The study, whose complete and running trials are read from the storage in one read (their stamps are fresh
    ///     there, and a trial told since this trial read its history is still seen).
    /// </param>
    /// <param name="trial">The trial being sampled; it holds no particle yet.</param>
    /// <param name="generation">The current generation.</param>
    /// <param name="popsize">The number of particles.</param>
    /// <param name="finished">The finished trials of the generation in the history snapshot, whose particles are taken.</param>
    /// <returns>The free particle's index, or <c>null</c> when every particle is held.</returns>
    /// <exception cref="NumSharp.KeyError">The study no longer exists in storage.</exception>
    private static int? FirstFreeParticle(
        Study study, FrozenTrial trial, int generation, int popsize, List<FrozenTrial> finished)
    {
        var held = new HashSet<long>();
        foreach (var t in finished)
            held.Add(t.SystemAttrs.TryGetValue(AttrKeyIndex, out var v) ? Convert.ToInt64(v) : -1);
        foreach (var t in ConcurrentAsks.OtherCompleteOrRunningTrials(study, trial))
        {
            long g = t.SystemAttrs.TryGetValue(AttrKeyGeneration, out var gv) ? Convert.ToInt64(gv) : -1;
            if (g == generation)
                held.Add(t.SystemAttrs.TryGetValue(AttrKeyIndex, out var v) ? Convert.ToInt64(v) : -1);
        }

        for (int i = 0; i < popsize; i++)
            if (!held.Contains(i))
                return i;
        return null;
    }

    /// <summary>The particles of one generation, ordered by their target index (so <c>result[i]</c> is
    ///     particle <c>i</c>) — the pairing PSO's swarm update needs.</summary>
    /// <param name="trials">Trial history available to the operation, in its existing order.</param>
    /// <param name="generation">Zero-based generation whose individuals or optimizer state are requested.</param>
    /// <returns>Trials from the requested optimizer generation.</returns>
    private static List<FrozenTrial> GetSolutionTrials(List<FrozenTrial> trials, int generation)
    {
        var result = new List<(FrozenTrial Trial, long Index)>();
        foreach (var t in trials)
        {
            long g = t.SystemAttrs.TryGetValue(AttrKeyGeneration, out var v) ? Convert.ToInt64(v) : -1;
            if (generation != g) continue;
            long idx = t.SystemAttrs.TryGetValue(AttrKeyIndex, out var iv) ? Convert.ToInt64(iv) : -1;
            result.Add((t, idx));
        }
        return result.OrderBy(e => e.Index).Select(e => e.Trial).ToList();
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
                "Constraints have been set, but PsoSampler will not use them for optimization.",
                WarningCategory.UserWarning);
        _overrun.Remove(study, trial.Number);
        _handedOut.Forget(study, trial.Number);
        _independentSampler.AfterTrial(study, trial, state, values);
    }
}
