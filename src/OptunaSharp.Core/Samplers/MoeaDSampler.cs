// MOEA/D sampler — Multiobjective Evolutionary Algorithm based on Decomposition.
//
// Reference: Qingfu Zhang & Hui Li, "MOEA/D: A Multiobjective Evolutionary Algorithm Based on
// Decomposition", IEEE Transactions on Evolutionary Computation 11(6), 2007. The structure (Das-Dennis
// weight vectors, neighborhood mating, ideal-point update, decomposition-based replacement) follows
// pymoo's `MOEAD` (pymoo/algorithms/moo/moead.py, Apache-2.0). Optuna itself has no MOEA/D. OptunaHub
// does (`samplers/moead`, `MOEADSampler`, since 2024-09), but this port follows pymoo, not that package,
// so names, parameters, defaults and seeded trajectories differ (the map is in the class remarks; QA-70
// of docs/qa/PARITY_QA_2026-11-10.md, where the owner chose on 2026-11-12 to keep this port). Like
// `SmsEmoaSampler` / `LmCmaSampler` it is a native, paper-faithful port validated by convergence /
// hypervolume, not bit-matched to an upstream trajectory. Plan 07 baseline.
//
// Design (steady-state per-subproblem over Optuna's per-trial protocol, mirroring SmsEmoaSampler):
//   • N = the Das-Dennis lattice size closest to (≤) the target `populationSize`; each weight vector is
//     one subproblem, and B[i] is its `nNeighbors` nearest weight vectors (including itself).
//   • The first N completed trials are the random initial population (subproblem i ← the i-th trial),
//     and the ideal point z* is their per-objective minimum.
//   • Every subsequent trial proposes ONE offspring for subproblem k = (#offspring so far) mod N: two
//     parents are drawn (from B[k] with probability `neighborSelectionProb`, else from the whole
//     population) and mated by the shared SBX + polynomial mutation. The subproblem index is stamped on
//     the trial.
//   • When an offspring completes it is folded in (in trial-number order): z* is updated with its
//     objectives, then up to `nReplacements` neighbors j∈B[k] whose scalarized fitness the offspring
//     improves are replaced by it. The population is reconstructed incrementally in memory — like
//     `SmsEmoaSampler` / `JanusSampler`, the algorithm state lives for the study's process lifetime and
//     does not resume across process boundaries (a documented beyond-core concession).

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;
using OptunaSharp.Samplers.Moead;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.SearchSpace;

namespace OptunaSharp.Samplers;

/// <summary>
///     Multi-objective sampler using the MOEA/D algorithm (Zhang &amp; Li, 2007): a decomposition-based
///     evolutionary algorithm that splits the multi-objective problem into a spread of scalar subproblems
///     (one per Das-Dennis weight vector) and optimizes them cooperatively through neighborhood mating and
///     decomposition-based replacement. The scalarizing function is Tchebycheff by default
///     (<see cref="MoeadScalarization" /> also offers PBI and weighted sum).
///
///     <para><b>Beyond-core.</b> Optuna has no MOEA/D. OptunaHub's <c>samplers/moead</c>
///     (<c>MOEADSampler</c>) is another implementation of the algorithm, which this class does not follow: it
///     ports pymoo's <c>MOEAD</c>, so a study moved over from the hub package gets other defaults and other
///     trials (map below). Like <see cref="SmsEmoaSampler" /> it is validated by convergence and achieved
///     hypervolume, not bit-matched to an upstream. The crossover/mutation are the shared NSGA operators
///     (<see cref="SBXCrossover" /> + <see cref="PolynomialMutation" /> by default), so only the selection
///     and replacement differ from the NSGA-II family.</para>
///
///     <para><b>OptunaHub's <c>MOEADSampler</c> and this class</b> (registry pinned in <c>refs/optunahub-registry</c>):</para>
///     <list type="table">
///         <listheader><term>OptunaHub <c>MOEADSampler</c></term><description>This class</description></listheader>
///         <item><term><c>population_size=100</c></term><description><c>populationSize = 50</c>, rounded down to a
///             Das-Dennis lattice size (the hub uses the number as given)</description></item>
///         <item><term><c>n_neighbors=None</c> (then <c>population_size // 10</c>)</term><description><c>nNeighbors = 20</c></description></item>
///         <item><term><c>scalar_aggregation_func="tchebycheff"</c> (also <c>"weighted_sum"</c>, <c>"PBI"</c>)</term><description><c>scalarization</c>:
///             <see cref="MoeadScalarization.Tchebycheff" /> by default, plus PBI and weighted sum</description></item>
///         <item><term><c>crossover=None</c>, meaning <c>UniformCrossover(swapping_prob)</c></term><description><c>crossover</c>:
///             <see cref="SBXCrossover" /> by default</description></item>
///         <item><term><c>mutation=None</c>, meaning <c>UniformMutation()</c></term><description><c>mutation</c>:
///             <see cref="PolynomialMutation" /> by default</description></item>
///         <item><term><c>crossover_prob=0.9</c> (otherwise a random parent is copied)</term><description>none: every
///             offspring is crossed</description></item>
///         <item><term><c>mutation_prob=None</c> (1 / number of parameters), <c>swapping_prob=0.5</c>, <c>seed</c></term><description><c>mutationProb</c>,
///             <c>swappingProb</c>, <c>seed</c>, same defaults</description></item>
///         <item><term>(mates within the neighborhood)</term><description><c>neighborSelectionProb = 0.9</c> (pymoo's
///             <c>prob_neighbor_mating</c>) and <c>nReplacements = 2</c></description></item>
///     </list>
///
///     <para><b>In-memory state.</b> The N-solution population, its ideal point and the folded-offspring
///     bookkeeping are reconstructed incrementally and held in memory for the study's process lifetime, so
///     a MOEA/D study does not resume across process boundaries (same concession as
///     <see cref="SmsEmoaSampler" />). Categorical and single-value distributions are handled by the
///     independent sampler.</para>
///
///     <para><b>Actual population size.</b> The structured Das-Dennis lattice has a fixed size for each
///     (objectives, partitions) pair, so the sampler uses the largest lattice whose size does not exceed
///     the requested <c>populationSize</c>; the effective N (and hence the number of subproblems) can
///     therefore be slightly below <c>populationSize</c>.</para>
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(
///         directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
///         sampler: new MoeaDSampler(populationSize: 50, nNeighbors: 15, seed: 0));
///     study.Optimize(t =>
///     {
///         double x = t.SuggestFloat("x", 0, 1), y = t.SuggestFloat("y", 0, 1);
///         return new[] { x, (1 - Math.Sqrt(x)) + y };
///     }, nTrials: 600);
///     </code>
/// </example>
public class MoeaDSampler : BaseSampler
{
    private static readonly Logger Logger = OptunaLogging.GetLogger("optuna.samplers.moead");

    private const string AttrKeySubproblem = "moead:subproblem";

    private readonly int _populationSizeTarget;
    private readonly int _nNeighbors;
    private readonly double _neighborSelectionProb;
    private readonly int _nReplacements;
    private readonly MoeadScalarization _scalarization;
    private readonly BaseCrossover _crossover;
    private readonly BaseMutation _mutation;
    private readonly double? _mutationProb;
    private readonly double _swappingProb;
    private readonly RandomSampler _randomSampler;
    private readonly LazyRandomState _rng;
    private readonly IntersectionSearchSpace _searchSpace;

    private readonly object _stateLock = new();
    // The decomposition and population of each study this instance serves, keyed by storage object and study id:
    // instance fields carried study A's population, ideal point and weight vectors (built for A's objective
    // count) into study B when the sampler was reused (pre-release review item H3).
    private readonly PerStudyState<StudyDecomposition> _studies = new();

    // Per study: the child each running trial received, so a child equal to one a running trial asked on another
    // thread evaluates is generated again (HandedOutParams; one caller's single-thread batch is not redrawn, QA-57).
    // Entries leave with AfterTrial. Guarded by the sampler's monitor.
    private readonly HandedOutParams _handedOutChildren = new();
    private bool _warnedSingleObjective;

    /// <summary>The weight vectors, neighborhoods and per-subproblem population of one study.</summary>
    private sealed class StudyDecomposition
    {
        /// <summary>N × m weight vectors (Das-Dennis), built once the study's objective count m is known.</summary>
        public double[][]? Weights;

        /// <summary>N × T nearest-weight-vector indices (including self).</summary>
        public int[][]? Neighbors;

        /// <summary>Effective population size / number of subproblems.</summary>
        public int N;

        /// <summary>Trial numbers of the current per-subproblem solutions (size N); <c>null</c> until the initial population is complete.</summary>
        /// <remarks>
        ///     Numbers rather than storage ids (plan 15): within one study a number names one trial for good, as its id
        ///     does, so both resolve to the same records; a number is found in the number-ordered history by binary search
        ///     (<see cref="TrialsByNumber" />), where an id needed a dictionary over the whole history rebuilt on every
        ///     ask. A study recreated under the same id reuses numbers, but its decomposition is discarded first
        ///     (<see cref="Anchor" />).
        /// </remarks>
        public List<int>? PopulationNumbers;

        /// <summary>Running ideal point z* (minimization convention, length m).</summary>
        public double[]? Ideal;

        /// <summary>Trial numbers of offspring already folded into the population.</summary>
        public HashSet<int>? FoldedNumbers;

        /// <summary>
        ///     The first member of the initial population: if the study now stored under this id no longer has
        ///     it, the study was recreated and this decomposition is stale. <c>null</c> while the population is empty.
        /// </summary>
        public TrialAnchor? Anchor;
    }

    /// <param name="populationSize">Target number of subproblems / weight vectors. The effective N is the
    ///     largest Das-Dennis lattice size not exceeding this (see the class remarks).</param>
    /// <param name="nNeighbors">Neighborhood size T — how many nearest weight vectors form each
    ///     subproblem's mating/replacement neighborhood (clamped to N). Default 20.</param>
    /// <param name="neighborSelectionProb">Probability δ that a subproblem's parents are drawn from its
    ///     neighborhood rather than the whole population (Zhang &amp; Li's <c>δ</c>). Default 0.9.</param>
    /// <param name="nReplacements">Maximum number of neighbors an offspring may replace (Zhang &amp; Li's
    ///     <c>nr</c>, which preserves diversity). Default 2.</param>
    /// <param name="scalarization">Decomposition / scalarizing function (default
    ///     <see cref="MoeadScalarization.Tchebycheff" />).</param>
    /// <param name="mutation">Mutation applied to child individuals; defaults to <see cref="PolynomialMutation" />.</param>
    /// <param name="mutationProb">Probability of mutating each parameter. If <c>null</c>, <c>1 / len(params)</c> is used.</param>
    /// <param name="crossover">Crossover applied to child individuals; defaults to <see cref="SBXCrossover" />
    ///     (MOEA/D's classic SBX). <see cref="UniformCrossover" />-style crossover is always applied to categorical parameters.</param>
    /// <param name="swappingProb">Probability of swapping each categorical parameter of the parents during crossover.</param>
    /// <param name="seed">Seed for the random number generator.</param>
    /// <summary>Configures decomposition weights, neighborhood mating, and bounded incumbent replacement.</summary>
    /// <exception cref="NumSharp.ValueError">Population size is below two or the crossover parent count, neighborhood/replacement counts are below one, or neighborhood-selection probability is outside [0, 1].</exception>
    public MoeaDSampler(
        int populationSize = 50,
        int nNeighbors = 20,
        double neighborSelectionProb = 0.9,
        int nReplacements = 2,
        MoeadScalarization scalarization = MoeadScalarization.Tchebycheff,
        BaseMutation? mutation = null,
        double? mutationProb = null,
        BaseCrossover? crossover = null,
        double swappingProb = 0.5,
        int? seed = null)
    {
        if (populationSize < 2)
            throw new ValueError("`population_size` must be greater than or equal to 2.");
        if (nNeighbors < 1)
            throw new ValueError("`n_neighbors` must be greater than or equal to 1.");
        if (neighborSelectionProb < 0.0 || neighborSelectionProb > 1.0)
            throw new ValueError("`neighbor_selection_prob` must be a float value within the range [0.0, 1.0].");
        if (nReplacements < 1)
            throw new ValueError("`n_replacements` must be greater than or equal to 1.");

        crossover ??= new SBXCrossover();
        mutation ??= new PolynomialMutation();

        if (populationSize < crossover.NParents)
            throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                $"Using {crossover}," +
                $" the population size should be greater than or equal to {crossover.NParents}." +
                $" The specified `population_size` is {populationSize}."));

        _populationSizeTarget = populationSize;
        _nNeighbors = nNeighbors;
        _neighborSelectionProb = neighborSelectionProb;
        _nReplacements = nReplacements;
        _scalarization = scalarization;
        _crossover = crossover;
        _mutation = mutation;
        _mutationProb = mutationProb;
        _swappingProb = swappingProb;
        _randomSampler = new RandomSampler(seed);
        _rng = new LazyRandomState(seed);
        _searchSpace = new IntersectionSearchSpace();
    }

    /// <inheritdoc />
    public override void ReseedRng()
    {
        _randomSampler.ReseedRng();
        // Python: self._rng.rng.seed(), fresh OS entropy: 128 bits through numpy's own key construction,
        // so concurrent workers never share a stream (THREADING.md §6.3).
        OsEntropySeed.Reseed(_rng.Rng);
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        var calculated = _searchSpace.Calculate(study);
        // Calculate returns a sorted dictionary of its own on every call: when no distribution is a single value it
        // already is the result and is handed out instead of copied; otherwise the copy is sized for it (2026-12-07 perf
        // pass: the copy grew from empty on every trial).
        bool anySingle = false;
        foreach (var (_, distribution) in calculated)
        {
            if (distribution.Single())
            {
                anySingle = true;
                break;
            }
        }
        if (!anySingle)
            return calculated;

        var searchSpace = new OrderedDict<string, BaseDistribution>(calculated.Count);
        foreach (var (name, distribution) in calculated)
        {
            // Single-value distributions are sampled in Trial; the GA works on the multi-value space.
            if (distribution.Single())
                continue;
            searchSpace[name] = distribution;
        }
        return searchSpace;
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        if (searchSpace.Count == 0)
            return new OrderedDict<string, object?>();

        int m = study.Directions.Count;
        if (m < 2)
        {
            // MOEA/D decomposes a multi-objective problem; on a single objective it degenerates, so fall
            // back to the independent sampler (matching the "unsupported → random" fallback idiom).
            if (!_warnedSingleObjective)
            {
                Logger.Warning(
                    "`MoeaDSampler` requires a multi-objective study (>= 2 objectives). " +
                    $"`{_randomSampler.GetType().Name}` is used instead.");
                _warnedSingleObjective = true;
            }
            return new OrderedDict<string, object?>();
        }

        var completed = study.GetTrialsInternal(
            deepcopy: false, states: new[] { TrialState.Complete }, useCache: true);
        double[] signs = DirectionSigns(study);

        List<FrozenTrial> population;
        int subproblem;
        int[] neighbors;
        int n;
        lock (_stateLock)
        {
            // This study's own decomposition. A completed trial never stops being completed, so a decomposition
            // whose anchor is gone belongs to a study deleted and recreated under the same id: start afresh.
            StudyDecomposition decomposition = _studies.Resolve(
                study,
                static () => new StudyDecomposition(),
                completed,
                // The history travels as the argument of a static test (2026-12-07 perf pass): no closure per ask.
                static (state, trials) => state.Anchor is not { } anchor || anchor.IsIn(trials));
            EnsureWeights(decomposition, m);
            n = decomposition.N;
            if (completed.Count < n)
                return new OrderedDict<string, object?>();   // still filling the random initial population

            population = ReconstructPopulation(decomposition, study, completed, signs);
            if (population.Count < n)
                return new OrderedDict<string, object?>();

            // Cyclic subproblem assignment: the c-th offspring targets subproblem c mod N. Under sequential
            // execution c equals the number of completed offspring at generation time.
            int offspringCompleted = completed.Count(t => t.SystemAttrs.ContainsKey(AttrKeySubproblem));
            subproblem = offspringCompleted % n;
            neighbors = decomposition.Neighbors![subproblem];
        }

        // Mating pool: the subproblem's neighborhood with probability δ, else the whole population.
        IReadOnlyList<FrozenTrial> matingPool =
            NumPyDraws.Rand(_rng.Rng) < _neighborSelectionProb
                ? NeighborhoodOf(population, neighbors)
                : population;

        var child = MoeadOffspring.Generate(
            study, searchSpace, matingPool, _crossover, _mutation, _mutationProb, _swappingProb, _rng.Rng);

        // Two trials asked at once that draw the same parents and crossover mask, with no mutation, build one child;
        // generate again from the same mating pool while a running trial holds it. Never redraws sequentially, so
        // seeded runs are unchanged. When every redraw is held, the trial is sampled independently: without the
        // subproblem stamp it is no offspring, so it is never folded into the population.
        // The redraw's arguments travel as a value tuple to a static lambda (2026-12-07 perf pass): the lambda captured this
        // method's parameters, so a closure was allocated at its entry on every trial, though a sequential run never redraws.
        var claimed = _handedOutChildren.Claim(study, trial, child,
            (self: this, study, searchSpace, matingPool),
            static s => MoeadOffspring.Generate(
                s.study, s.searchSpace, s.matingPool, s.self._crossover, s.self._mutation, s.self._mutationProb,
                s.self._swappingProb, s.self._rng.Rng));
        if (claimed is null)
            return new OrderedDict<string, object?>();
        child = claimed;

        study.Storage.SetTrialSystemAttr(trial.TrialId, AttrKeySubproblem, subproblem);
        return child;
    }

    /// <inheritdoc />
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
        => _randomSampler.SampleIndependent(study, trial, paramName, paramDistribution);

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _randomSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        // The trial is finished: its child is no longer held by a running trial.
        _handedOutChildren.Forget(study, trial.Number);
        _randomSampler.AfterTrial(study, trial, state, values);
    }

    // ---- weight vectors / neighborhoods (built once m is known) ----------------------------------

    /// <summary>Build the Das-Dennis weight vectors and their neighborhoods on first use, deriving the
    ///     effective population size N from the target and the objective count.</summary>
    /// <param name="decomposition">The study's decomposition; its weights are built once, from that study's objective count.</param>
    /// <param name="m">Number of objective or residual components.</param>
    private void EnsureWeights(StudyDecomposition decomposition, int m)
    {
        if (decomposition.Weights is not null)
            return;

        int partitions = ReferenceDirections.PartitionClosestToPoints(_populationSizeTarget, m);
        decomposition.Weights = ReferenceDirections.DasDennis(partitions, m);
        decomposition.N = decomposition.Weights.Length;

        int t = Math.Min(Math.Max(1, _nNeighbors), decomposition.N);
        decomposition.Neighbors = ComputeNeighbors(decomposition.Weights, t);
    }

    /// <summary>For each weight vector, the indices of its <paramref name="t" /> nearest weight vectors by
    ///     Euclidean distance (including itself, which sorts first at distance 0) — the mating/replacement
    ///     neighborhood B[i], mirroring pymoo's <c>argsort(cdist(ref_dirs, ref_dirs))[:, :n_neighbors]</c>.</summary>
    /// <param name="weights">Decomposition weight vectors, one row per subproblem.</param>
    /// <param name="t">Scalar operand used in the comparison or numerical transformation.</param>
    /// <returns>Neighbor weight indices for each decomposition subproblem.</returns>
    private static int[][] ComputeNeighbors(double[][] weights, int t)
    {
        int n = weights.Length;
        int m = weights[0].Length;
        var neighbors = new int[n][];
        for (int i = 0; i < n; i++)
        {
            var dist = new (double D, int J)[n];
            for (int j = 0; j < n; j++)
            {
                double s = 0.0;
                for (int d = 0; d < m; d++)
                {
                    double diff = weights[i][d] - weights[j][d];
                    s += diff * diff;
                }
                dist[j] = (s, j);
            }
            // Ascending by distance, ties broken by index (stable, deterministic).
            Array.Sort(dist, (a, b) =>
            {
                int c = a.D.CompareTo(b.D);
                return c != 0 ? c : a.J.CompareTo(b.J);
            });
            var row = new int[t];
            for (int k = 0; k < t; k++) row[k] = dist[k].J;
            neighbors[i] = row;
        }
        return neighbors;
    }

    // ---- steady-state population reconstruction --------------------------------------------------

    /// <summary>
    ///     The mating pool of a subproblem's neighborhood: <c>neighbors.Select(j =&gt; population[j]).ToList()</c> as a loop
    ///     (2026-12-07 perf pass: the lambda captured the population, which made SampleRelative allocate a closure on
    ///     every ask). The same members in the same order.
    /// </summary>
    /// <param name="population">The current population, indexed by subproblem.</param>
    /// <param name="neighbors">The subproblem's neighbor indices, in order.</param>
    /// <returns>A new list holding the neighbors' members.</returns>
    private static List<FrozenTrial> NeighborhoodOf(List<FrozenTrial> population, int[] neighbors)
    {
        var pool = new List<FrozenTrial>(neighbors.Length);
        foreach (int j in neighbors)
            pool.Add(population[j]);
        return pool;
    }

    /// <summary>
    ///     Advance the in-memory per-subproblem population to cover every completed offspring, then return
    ///     it (index i ↔ subproblem i). The initial population is the first N completed trials without a
    ///     subproblem stamp; each offspring (a completed trial carrying <see cref="AttrKeySubproblem" />) is
    ///     folded once, in trial-number order: it updates the ideal point and replaces up to
    ///     <see cref="_nReplacements" /> neighbors whose scalarized fitness it improves.
    /// </summary>
    /// <param name="decomposition">The study's decomposition (weights built), advanced in place; caller holds the state lock.</param>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="completed">Completed trial snapshots available for harvesting.</param>
    /// <param name="signs">One multiplier per objective: +1 for minimization and -1 for maximization.</param>
    /// <returns>The incumbent trial population reconstructed from persisted replacement history.</returns>
    /// <exception cref="System.FormatException">A stored subproblem stamp cannot be parsed as an integer.</exception>
    /// <exception cref="System.InvalidCastException">A stored subproblem stamp does not support integer conversion.</exception>
    /// <exception cref="System.OverflowException">A stored subproblem stamp exceeds Int32.</exception>
    private List<FrozenTrial> ReconstructPopulation(
        StudyDecomposition decomposition, Study study, List<FrozenTrial> completed, double[] signs)
    {
        // Lookups by number: a binary search over the number-ordered history instead of a dictionary over every
        // completed trial rebuilt on each ask (plan 15: over a third of the sampler's allocations, O(n) per ask).
        var byNumber = TrialsByNumber.Over(completed);

        int m = signs.Length;

        if (decomposition.PopulationNumbers is null)
        {
            var initTrials = completed
                .Where(t => !t.SystemAttrs.ContainsKey(AttrKeySubproblem))
                .OrderBy(t => t.Number)
                .ToList();
            if (initTrials.Count < decomposition.N)
                return new List<FrozenTrial>();   // initial population not complete yet

            decomposition.PopulationNumbers = initTrials.Take(decomposition.N).Select(t => t.Number).ToList();
            decomposition.Anchor = TrialAnchor.Of(initTrials[0]);
            decomposition.Ideal = new double[m];
            for (int j = 0; j < m; j++) decomposition.Ideal[j] = double.PositiveInfinity;
            foreach (int number in decomposition.PopulationNumbers)
            {
                double[] loss = Loss(Member(byNumber, number), signs);
                for (int j = 0; j < m; j++)
                    if (loss[j] < decomposition.Ideal[j]) decomposition.Ideal[j] = loss[j];
            }
            decomposition.FoldedNumbers = new HashSet<int>();
        }

        // Fold every offspring not yet folded, in ascending trial-number order (steady-state: each fold
        // sees the population and ideal point left by the previous folds).
        // The filter stays LINQ: the framework ships it precompiled, where a hand-written loop here ran as unoptimized
        // tier-0 code for the first few thousand asks of a process and measured slower until it tiered up (plan 15).
        var newOffspring = completed
            .Where(t => t.SystemAttrs.ContainsKey(AttrKeySubproblem) && !decomposition.FoldedNumbers!.Contains(t.Number))
            .ToList();
        // LINQ's stable OrderBy(t => t.Number) leaves a list already in strictly ascending number order as it is, so it
        // runs only when the history came out of order (plan 15: its buffers were 13% of the allocations).
        if (!byNumber.IsAscending)
            newOffspring = newOffspring.OrderBy(t => t.Number).ToList();

        foreach (var off in newOffspring)
        {
            int sc = Convert.ToInt32(off.SystemAttrs[AttrKeySubproblem]);
            if (sc < 0 || sc >= decomposition.N)   // guard against a stale/foreign stamp (e.g., a changed population size)
            {
                decomposition.FoldedNumbers!.Add(off.Number);
                continue;
            }

            double[] offLoss = Loss(off, signs);
            for (int j = 0; j < m; j++)
                if (offLoss[j] < decomposition.Ideal![j]) decomposition.Ideal[j] = offLoss[j];

            int replaced = 0;
            foreach (int j in decomposition.Neighbors![sc])
            {
                var current = Member(byNumber, decomposition.PopulationNumbers[j]);
                double gOff = MoeadDecomposition.Scalarize(_scalarization, offLoss, decomposition.Weights![j], decomposition.Ideal!);
                double gCur = MoeadDecomposition.Scalarize(_scalarization, Loss(current, signs), decomposition.Weights[j], decomposition.Ideal!);
                if (gOff < gCur)
                {
                    decomposition.PopulationNumbers[j] = off.Number;
                    replaced++;
                    if (replaced >= _nReplacements) break;
                }
            }
            decomposition.FoldedNumbers!.Add(off.Number);
        }

        var members = new List<FrozenTrial>(decomposition.PopulationNumbers.Count);
        foreach (int number in decomposition.PopulationNumbers)
            members.Add(Member(byNumber, number));
        return members;
    }

    /// <summary>The population member with this trial number, which the completed history always holds.</summary>
    /// <param name="byNumber">The completed history, searchable by number.</param>
    /// <param name="number">A population member's trial number.</param>
    /// <returns>The member's record.</returns>
    /// <exception cref="KeyNotFoundException">The history does not hold the number: the exception the replaced id dictionary's indexer threw.</exception>
    private static FrozenTrial Member(TrialsByNumber byNumber, int number)
        => byNumber.TryGetValue(number, out FrozenTrial trial)
            ? trial
            : throw new KeyNotFoundException(string.Create(CultureInfo.InvariantCulture,
                $"The given key '{number}' was not present in the dictionary."));

    /// <summary>Per-objective sign so every objective becomes a minimization (Optuna internal convention).</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <returns>One multiplier per objective: plus one for minimization and minus one for maximization.</returns>
    private static double[] DirectionSigns(Study study)
    {
        var directions = study.Directions;
        var signs = new double[directions.Count];
        for (int j = 0; j < directions.Count; j++)
            signs[j] = directions[j] == StudyDirection.Minimize ? 1.0 : -1.0;
        return signs;
    }

    /// <summary>Converts objective values into minimization-oriented losses using one sign per objective.</summary>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="signs">One multiplier per objective: +1 for minimization and -1 for maximization.</param>
    /// <returns>Minimization-oriented objective values in study objective order.</returns>
    private static double[] Loss(FrozenTrial trial, double[] signs)
    {
        var values = trial.Values!;
        var loss = new double[signs.Length];
        for (int j = 0; j < signs.Length; j++)
            loss[j] = signs[j] * values[j];
        return loss;
    }
}
