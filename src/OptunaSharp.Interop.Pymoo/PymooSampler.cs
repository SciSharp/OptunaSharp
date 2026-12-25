using System;
using System.Collections.Generic;
using System.Globalization;
using NumSharp;
using Python.Runtime;
using OptunaSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.SearchSpace;
using OptunaSharp.Interop.PythonNet;

namespace OptunaSharp.Interop.Pymoo;

/// <summary>
///     A multi-objective sampler that drives the <b>real pymoo</b> in-process via pythonnet: one
///     OptunaSharp <see cref="BaseSampler" /> that exposes pymoo's whole multi-objective evolutionary
///     zoo through the <see cref="PymooAlgorithm" /> enum (NSGA-II/III, R-NSGA-II/III, U-NSGA-III,
///     AGE-MOEA/AGE-MOEA-2, RVEA, SMS-EMOA, SPEA2, C-TAEA). The Optuna side — study, storage,
///     ask/tell, search space, direction flipping, seeding — is native OptunaSharp; the operators,
///     reference-direction machinery and hypervolume/decomposition survival are genuine pymoo.
///
///     <para><b>Configurable surface.</b> <see cref="PymooAlgorithmOptions" /> exposes the genetic
///     operators every algorithm honors — SBX crossover (<c>CrossoverEta</c>/<c>CrossoverProbability</c>),
///     PM mutation (<c>MutationEta</c>/<c>MutationProbability</c>), <c>EliminateDuplicates</c> — plus the
///     per-family knobs (reference directions / points, RVEA's <c>alpha</c>/<c>adapt_freq</c>, R-NSGA's
///     <c>weights</c>/<c>mu</c>/<c>epsilon</c>). Constrained optimization (pymoo's <c>G ≤ 0</c>, matching
///     Optuna's constraint sign) is driven by <c>Trial.SetConstraint</c> or the
///     <c>constraintsFunc</c> — pymoo then optimizes with feasibility-first survival, and
///     C-TAEA becomes meaningful. Single- <b>and</b> multi-objective studies (1, 2, 3+ objectives) and
///     Optuna's full parameter space (float / int with log / step, categoricals, dynamic spaces) are all
///     supported.</para>
///
///     <para><b>How it works — the reconstruct-from-trials bridge.</b> pymoo exposes a native
///     <c>ask()</c>/<c>tell()</c> interface, so — exactly like <c>OptunaSharp.Interop.PyCma</c>'s
///     <c>PyCmaSampler</c> — the pymoo <c>Algorithm</c> lives <b>only</b> inside a single
///     <see cref="SampleRelative" /> GIL scope: built fresh, seeded, and replayed generation by
///     generation from the study's completed trials (for each full generation, <c>ask()</c>, which
///     advances pymoo, then <c>tell()</c> it <b>the trials' own points</b> with their stored values),
///     then <c>ask()</c>ed once more to dole out one individual's parameters for the current trial. The
///     study storage is the single source of truth — nothing pymoo-side persists between trials — which
///     keeps the sampler correct under resumption, after failed trials, with several workers and with
///     another seed: whatever pymoo would propose now, it learns only what was really evaluated. Under a
///     fixed seed an undisturbed sequential run is reproducible (pymoo's <c>ask()</c> is deterministic
///     under <c>seed</c>, so rebuilding-and-replaying reproduces the exact population it doled out —
///     verified: a rebuild-each-generation replay equals a single continuous run). This is the same
///     one-row-per-trial doling as OptunaSharp's native <c>NSGAIISampler</c> / <c>AgeMoea2Sampler</c>.</para>
///
///     <para><b>The initial generation.</b> Like every relative sampler under Optuna's define-by-run
///     model (and the native <c>NSGAIISampler</c> / <c>AgeMoea2Sampler</c>), the first
///     <c>population_size</c> trials — generation 0 — are sampled by the <see cref="_independentSampler" />
///     (a <see cref="RandomSampler" /> by default), because the search space is not known until at least
///     one trial has completed. Once generation 0 is complete, pymoo takes over: it is rebuilt with that
///     generation <b>injected as its initial population</b> (pymoo's <c>sampling=</c>), so the tell-replay
///     is coherent (pymoo's population is exactly the trials it is told the objectives of) and every
///     later generation is pymoo's genuine offspring. The independent sampler also covers parameters
///     <b>outside</b> the relative search space (single-value and conditional/dynamic parameters).</para>
///
///     <para><b>Scope of the parity guarantee.</b> Validated <b>behaviorally</b> (every algorithm
///     completes a seeded multi-objective study, drives a spreading front, and reproduces across runs)
///     and by <b>value-parity vs live pymoo</b> (given the same injected initial generation and seed, the
///     bridge's trajectory matches a direct pymoo <c>ask</c>/<c>tell</c> run). It is <b>not</b> bit-exact
///     with a monolithic <c>pymoo.minimize</c> through the sampler: generation 0 uses OptunaSharp's RNG
///     rather than pymoo's own initial sampling, and the Optuna search-space transform differs from a
///     monolithic run. Bit-exactness is the job of the <em>native</em> Layer-1 optimizers (e.g.
///     <c>AgeMoea2Optimizer</c>). Beyond Optuna core (Optuna ships only NSGA-II/III), this is an
///     OptunaSharp extension — the live-runtime complement to the native <c>AgeMoea2Sampler</c>.</para>
///
///     <para>Unlike a Python glue package, this requires no <c>optuna_integration</c>-style dependency;
///     install <c>pymoo</c>, and <c>numba</c> for the two AGE-MOEA algorithms, into a discoverable
///     CPython (<c>pip install pymoo numba</c>). The constructor checks both.</para>
///
///     <para><b>Search-space transform (the one lossy seam).</b> Parameters are mapped to a continuous
///     unit cube via the bit-exact one-hot <see cref="SearchSpaceTransform" /> (<c>transform01</c>):
///     <c>float</c>/<c>int</c> (with <c>log</c>/<c>step</c>) scale to <c>[0,1]</c>, and categoricals are
///     one-hot encoded (pymoo's continuous operators move each one-hot column, and the argmax on the way
///     back selects the choice). Integer and stepped parameters are rounded on untransform.</para>
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
///                                    sampler: new PymooSampler(PymooAlgorithm.SmsEmoa, populationSize: 40, seed: 0));
///     study.Optimize(t =>
///     {
///         double x = t.SuggestFloat("x", 0, 1);
///         double y = t.SuggestFloat("y", 0, 1);
///         return new[] { x, (1 - x) + y };   // a simple 2-objective trade-off
///     }, nTrials: 400);
///     </code>
/// </example>
public sealed class PymooSampler : BaseSampler
{
    private readonly PymooAlgorithm _algorithm;
    private readonly PymooAlgorithmOptions _options;
    private readonly int _populationSize;
    private readonly BaseSampler _independentSampler;
    private readonly Func<FrozenTrial, IEnumerable<double>>? _constraintsFunc;
    private readonly IntersectionSearchSpace _searchSpace = new();
    private int _seed;

    /// <param name="algorithm">Which pymoo multi-objective algorithm to drive. Default
    /// <see cref="PymooAlgorithm.Nsga2" />.</param>
    /// <param name="populationSize">
    ///     Number of individuals per generation, for the algorithms that take a <c>pop_size</c>
    ///     (NSGA-II, R-NSGA-II, AGE-MOEA, AGE-MOEA-2, SMS-EMOA, SPEA2). For the
    ///     reference-direction algorithms (NSGA-III, U-NSGA-III, RVEA, C-TAEA) and R-NSGA-III the
    ///     population size is derived by pymoo from the reference directions / points and this is ignored
    ///     (for the Riesz-energy reference directions it is the default direction count). Must be &gt;= 2.
    /// </param>
    /// <param name="seed">A random seed for pymoo (and the default independent sampler). <c>null</c> ⇒ a
    /// non-reproducible OS-random seed, mirroring pymoo.</param>
    /// <param name="options">Algorithm-specific knobs (reference directions / points / …). Required
    /// content depends on <paramref name="algorithm" /> — see <see cref="PymooAlgorithmOptions" />.</param>
    /// <param name="independentSampler">Sampler for the initial generation and for parameters outside the
    /// relative search space (default <see cref="RandomSampler" /> with the same <paramref name="seed" />).</param>
    /// <param name="constraintsFunc">
    ///     Optional function computing the inequality constraints of a completed <see cref="FrozenTrial" />
    ///     — pymoo's <c>G ≤ 0</c> convention (a value &gt; 0 marks a violated constraint, ≤ 0 feasible),
    ///     which matches Optuna's own constraint sign. When supplied (or when the objective calls
    ///     <c>Trial.SetConstraint</c>), pymoo optimizes with feasibility-first (constrained-domination)
    ///     survival, and C-TAEA (the constrained two-archive EA) becomes meaningful. The constraint count
    ///     is fixed by the first completed trial. The sampler is then stateful — do not reuse it across
    ///     studies.
    /// </param>
    /// <summary>Creates a multi-objective pymoo sampler with a fixed algorithm configuration.</summary>
    /// <exception cref="NumSharp.ValueError">The requested population size is less than two.</exception>
    /// <exception cref="OptunaSharp.Interop.PythonNet.PythonInteropException">
    ///     CPython or the required Python package cannot be initialized or imported, the installed pymoo does not work with the
    ///     installed NumPy, or the chosen algorithm needs a package that is missing (<c>numba</c>). Such an environment would run
    ///     the first generation and fail in the middle of the study.
    /// </exception>
    public PymooSampler(
        PymooAlgorithm algorithm = PymooAlgorithm.Nsga2,
        int populationSize = 50,
        int? seed = null,
        PymooAlgorithmOptions? options = null,
        BaseSampler? independentSampler = null,
        Func<FrozenTrial, IEnumerable<double>>? constraintsFunc = null)
    {
        if (populationSize < 2)
            throw new NumSharp.ValueError("`population_size` must be greater than or equal to 2.");

        // Fail fast with a helpful "pip install" message if something is missing.
        PythonRuntime.Run(() => Python.pymoo.check(algorithm));

        // An explicit seed is used verbatim (the reproducible path); a null seed resolves to an
        // OS-random int (non-reproducible), and the SAME resolved seed is shared with the default
        // RandomSampler.
        int resolvedSeed = seed ?? Random.Shared.Next(1, int.MaxValue);

        _algorithm = algorithm;
        _populationSize = populationSize;
        _options = options ?? new PymooAlgorithmOptions();
        _seed = resolvedSeed;
        _independentSampler = independentSampler ?? new RandomSampler(resolvedSeed);
        _constraintsFunc = constraintsFunc;
    }

    /// <inheritdoc />
    public override void ReseedRng()
    {
        _seed = Random.Shared.Next(1, int.MaxValue);
        _independentSampler.ReseedRng();
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        var searchSpace = new OrderedDict<string, BaseDistribution>();
        foreach (var (name, distribution) in _searchSpace.Calculate(study))
        {
            // pymoo cannot optimize a distribution that contains just a single value; skip it (the
            // parameter is sampled in the Trial).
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

        var trans = new SearchSpaceTransform(searchSpace, transform01: true);
        IReadOnlyList<StudyDirection> directions = study.Directions;

        // All trials (any state) — the complete ones drive the tell-replay and seed pymoo's initial
        // population; the any-state count after the last told generation gives the current trial's index
        // within its generation.
        List<FrozenTrial> trials = study.GetTrialsInternal(deepcopy: false, states: null, useCache: false);
        IReadOnlyList<string> constraintKeys = FirstCompleteConstraintKeys(trials);

        // The pymoo optimizer lives ONLY inside this GIL scope: built, replayed (tell), asked, disposed.
        return PythonRuntime.Run(() =>
        {
            using var optimizer = new Optimizer(
                _algorithm, _options, _populationSize, _seed, trans, searchSpace, directions, constraintKeys);

            List<FrozenTrial> complete = optimizer.CollectComplete(trials);
            // Generation 0 is not complete yet — defer to the independent sampler (the house pattern:
            // the search space is unknown until trials complete, so pymoo cannot own generation 0).
            if (complete.Count < optimizer.PopulationSize)
                return new OrderedDict<string, object?>();

            // Rebuild pymoo with generation 0 injected as its initial population, replay, dole.
            optimizer.Reinitialize(complete);
            int lastToldTrialNumber = optimizer.Tell(complete);
            return optimizer.Ask(trials, lastToldTrialNumber, trial.Number);
        });
    }

    /// <inheritdoc />
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
        // The initial generation and any out-of-space parameter are sampled independently — same as the
        // native NSGAIISampler / AgeMoea2Sampler (which do not warn: independent sampling is expected).
        => _independentSampler.SampleIndependent(study, trial, paramName, paramDistribution);

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _independentSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
    {
        // Compute + store the constraintsFunc values (into system_attrs, read back as FrozenTrial.Constraints),
        // then delegate — the same after_trial path as BoTorchSampler.
        if (_constraintsFunc is not null)
            SamplerHelpers.ProcessConstraintsAfterTrial(_constraintsFunc, study, trial, state);
        _independentSampler.AfterTrial(study, trial, state, values);
    }

    /// <summary>The constraint key set, fixed by the first completed trial (Optuna's convention, as in
    /// BoTorchSampler). Empty when the study is unconstrained.</summary>
    /// <param name="trials">The available study trial snapshots in study order.</param>
    /// <returns>The first completed trial's ordered constraint names, or an empty list if none exist.</returns>
    private static IReadOnlyList<string> FirstCompleteConstraintKeys(IReadOnlyList<FrozenTrial> trials)
    {
        foreach (FrozenTrial t in trials)
            if (t.State == TrialState.Complete)
                return new List<string>(t.Constraints.Keys);
        return Array.Empty<string>();
    }

    // ------------------------------------------------------------------------------------------------
    //  Builds the real pymoo Problem + Algorithm and drives its native ask/tell. Every member touches
    //  PyObjects and is called under the GIL (from SampleRelative's PythonRuntime.Run body). The
    //  optimizer object never escapes the Run scope (Dispose frees the problem + algorithm).
    // ------------------------------------------------------------------------------------------------
    private sealed class Optimizer : IDisposable
    {
        private static readonly TrialState[] CompleteOnly = { TrialState.Complete };

        private readonly PymooAlgorithm _algorithm;
        private readonly PymooAlgorithmOptions _options;
        private readonly int _populationSize;
        private readonly int _seed;
        private readonly SearchSpaceTransform _trans;
        private readonly OrderedDict<string, BaseDistribution> _searchSpace;
        private readonly IReadOnlyList<StudyDirection> _directions;
        private readonly IReadOnlyList<string> _constraintKeys;
        private readonly int _nBounds;
        private readonly int _nObj;

        private readonly PyObject _problem;
        private PyObject _algo;
        private readonly int _popsize;

        /// <summary>The effective population size reported by the initialized pymoo algorithm.</summary>
        internal int PopulationSize => _popsize;

        /// <summary>Creates the Python optimizer and the fixed coordinate mapping used to replay study history.</summary>
        /// <param name="algorithm">The pymoo algorithm selected by the caller.</param>
        /// <param name="options">The algorithm-specific genetic operator and reference-point settings.</param>
        /// <param name="populationSize">The requested number of individuals; reference-based algorithms may derive their effective size from references.</param>
        /// <param name="seed">The random seed; where nullable, null leaves seed selection to the documented runtime default.</param>
        /// <param name="trans">The transformation between Optuna parameter values and continuous optimizer coordinates.</param>
        /// <param name="searchSpace">The ordered distributions defining the relative parameter coordinates.</param>
        /// <param name="directions">One direction per objective, in objective-index order.</param>
        /// <param name="constraintKeys">The ordered constraint names fixed by the first completed trial.</param>
        internal Optimizer(
            PymooAlgorithm algorithm,
            PymooAlgorithmOptions options,
            int populationSize,
            int seed,
            SearchSpaceTransform trans,
            OrderedDict<string, BaseDistribution> searchSpace,
            IReadOnlyList<StudyDirection> directions,
            IReadOnlyList<string> constraintKeys)
        {
            _algorithm = algorithm;
            _options = options;
            _populationSize = populationSize;
            _seed = seed;
            _trans = trans;
            _searchSpace = searchSpace;
            _directions = directions;
            _constraintKeys = constraintKeys;
            _nObj = directions.Count;
            _nBounds = trans.RawBounds.GetLength(0);

            // Under transform01 the parameters live in the unit cube, so the pymoo box is [0,1]^n.
            // n_ieq_constr wires Optuna's constraints into pymoo's G ≤ 0 feasibility survival.
            using (PyObject xlPy = PymooInterop.ToNumpy(np.zeros(_nBounds)))
            using (PyObject xuPy = PymooInterop.ToNumpy(np.ones(_nBounds)))
                _problem = Python.pymoo.Problem(_nBounds, _nObj, _constraintKeys.Count, xlPy, xuPy);

            // Phase 1: build without an injected initial population, only to read pymoo's authoritative
            // population size (derived, for the reference-direction / reference-point algorithms — it is
            // NOT reliably a simple formula, so we read it rather than compute it).
            _algo = BuildAlgorithm(sampling: null);
            _popsize = (int)Python.pymoo.Algorithm.pop_size_t(_algo);
        }

        /// <summary>The completed, compatible trials, in trial-number (= doling) order.</summary>
        /// <param name="trials">The available study trial snapshots in study order.</param>
        /// <returns>Completed snapshots whose parameters match this optimizer.</returns>
        internal List<FrozenTrial> CollectComplete(IReadOnlyList<FrozenTrial> trials)
        {
            List<FrozenTrial> complete = CollectTargetTrials(trials, lastTold: -1, CompleteOnly);
            complete.Sort((a, b) => a.Number.CompareTo(b.Number));
            return complete;
        }

        /// <summary>Rebuild pymoo with the first <see cref="PopulationSize" /> completed trials injected as
        /// its initial population (their transformed parameters), so the tell-replay is coherent.</summary>
        /// <param name="complete">Compatible completed trials available for population replay.</param>
        internal void Reinitialize(IReadOnlyList<FrozenTrial> complete)
        {
            // Each trial's transformed parameters are already an NDArray (SearchSpaceTransform.Transform),
            // so they slot straight into the (pop_size, n) initial-population matrix — no element loop.
            NDArray gen0 = np.zeros(new Shape(_popsize, _nBounds));
            for (int k = 0; k < _popsize; k++)
                gen0[k] = _trans.Transform(complete[k].Params);

            _algo.Dispose();
            using PyObject sampling = PymooInterop.ToNumpy(gen0);
            _algo = BuildAlgorithm(sampling);
        }

        /// <summary>
        ///     Replay every full generation of completed trials into pymoo: for each generation
        ///     <c>ask()</c>, which advances pymoo's own state, and then <c>tell()</c> the points that the
        ///     trials evaluated (<see cref="PointsOfTheTrials" />) with their objective matrix <c>F</c> from the
        ///     stored values (with pymoo's minimization sign flip). Returns the number of the last trial told
        ///     (or -1 if none). The completed trials are grouped into generations by trial-number order.
        /// </summary>
        /// <param name="complete">Compatible completed trials available for population replay.</param>
        /// <returns>The study-local number of the last trial consumed by a completed generation, or the prior cursor when no generation is ready.</returns>
        /// <exception cref="NumSharp.RuntimeError">A completed trial omits a constraint fixed by the optimizer's initial constraint ordering.</exception>
        internal int Tell(IReadOnlyList<FrozenTrial> complete)
        {
            int generation = complete.Count / _popsize;
            int nConstraints = _constraintKeys.Count;
            int lastToldTrialNumber = -1;
            for (int g = 0; g < generation; g++)
            {
                var f = new double[_popsize, _nObj];
                var gMatrix = nConstraints > 0 ? new double[_popsize, nConstraints] : null;
                for (int k = 0; k < _popsize; k++)
                {
                    FrozenTrial t = complete[g * _popsize + k];
                    IReadOnlyList<double> values = t.Values!;
                    for (int j = 0; j < _nObj; j++)
                        // pymoo MINIMIZES every objective; a MAXIMIZE direction flips the sign.
                        f[k, j] = _directions[j] == StudyDirection.Maximize ? -values[j] : values[j];

                    if (gMatrix is not null)
                    {
                        OrderedDict<string, double> constraints = t.Constraints;
                        for (int c = 0; c < nConstraints; c++)
                            // Optuna's constraint sign (> 0 violated, ≤ 0 feasible) IS pymoo's G ≤ 0.
                            gMatrix[k, c] = constraints.TryGetValue(_constraintKeys[c], out double cv)
                                ? cv
                                : throw new RuntimeError(string.Create(CultureInfo.InvariantCulture,
                                    $"Trial#{t.Number} is missing constraint '{_constraintKeys[c]}'; every ") +
                                    "trial must carry the same constraints as the first completed trial.");
                    }
                    if (t.Number > lastToldTrialNumber)
                        lastToldTrialNumber = t.Number;
                }

                using PyObject asked = Python.pymoo.Algorithm.ask(_algo);
                using PyObject? own = PointsOfTheTrials(asked, complete, g * _popsize);
                PyObject pop = own ?? asked;
                // ToNumpy makes an INDEPENDENT copy (ToNumpyCopy), so each source NDArray is a
                // transient that never escapes — dispose it here. (These are 2-D, so copy: false
                // is a no-op — np.array flattens either way — but it documents the intent.)
                using NDArray fNd = np.array(f, copy: false);
                using PyObject fNumpy = PymooInterop.ToNumpy(fNd);   // (pop_size, n_obj) objectives
                Python.pymoo.Population.set(pop, "F", fNumpy);
                if (gMatrix is not null)
                {
                    using NDArray gNd = np.array(gMatrix, copy: false);
                    using PyObject gNumpy = PymooInterop.ToNumpy(gNd);   // (pop_size, n_constr)
                    Python.pymoo.Population.set(pop, "G", gNumpy);
                }
                Python.pymoo.Algorithm.tell(_algo, pop);
            }
            return lastToldTrialNumber;
        }

        /// <summary>
        ///     A population of the points that one generation's trials evaluated, to be told instead of the one that pymoo asks
        ///     for. Not needed where the trials ran with exactly pymoo's rows, the usual case in a sequential run, so nothing
        ///     changes there, down to the last bit.
        /// </summary>
        /// <param name="asked">What pymoo asks for in this generation, or Python's None when it finds no new points; borrowed.</param>
        /// <param name="complete">The completed trials in trial-number order.</param>
        /// <param name="first">The index of the generation's first trial in <paramref name="complete" />.</param>
        /// <returns>
        ///     A new owned population of <see cref="PopulationSize" /> individuals, to be disposed while holding the GIL; null when
        ///     <paramref name="asked" /> itself holds the trials' points.
        /// </returns>
        /// <remarks>
        ///     The rows cannot be taken for the trials' points. A failed trial shifts the later ones by a row, a parallel worker
        ///     finishes in another order, a restarted worker without a seed asks for other points, and pymoo drops equal points
        ///     from the first generation. Stamping the trials' values onto pymoo's rows then teaches it values of other points,
        ///     without any error, and with four workers the search was no better than random.
        /// </remarks>
        private PyObject? PointsOfTheTrials(PyObject asked, IReadOnlyList<FrozenTrial> complete, int first)
        {
            NDArray? rows = Rows(asked);
            int count = rows?.shape[0] is { } n ? (int)n : 0;
            bool same = count == _popsize;
            NDArray points = np.zeros(new Shape(_popsize, _nBounds));
            for (int k = 0; k < _popsize; k++)
            {
                FrozenTrial t = complete[first + k];
                if (k < count && IsPointOf(rows![k], t))
                {
                    // Before the rounding to integers, steps and categories: what pymoo's next generation starts from.
                    points[k] = rows[k];
                }
                else
                {
                    points[k] = _trans.Transform(t.Params);
                    same = false;
                }
            }
            if (same)
                return null;

            using PyObject pointsNumpy = PymooInterop.ToNumpy(points);
            return Python.pymoo.Population.create(pointsNumpy);
        }

        /// <summary>The design matrix of what <c>ask()</c> returned.</summary>
        /// <param name="asked">The population, or None when pymoo's operators found no point that is not there already.</param>
        /// <returns>One row per individual, at most <see cref="PopulationSize" />; null for None or an empty population.</returns>
        private static NDArray? Rows(PyObject asked)
        {
            if (asked.IsNone() || asked.Length() == 0)
                return null;
            using PyObject xNumpy = Python.pymoo.Population.get(asked, "X");
            return PymooInterop.ToNDArray(xNumpy);
        }

        /// <summary>Whether a trial ran with the parameters that a row of pymoo's stands for.</summary>
        /// <param name="row">One individual's position in the unit cube.</param>
        /// <param name="trial">The trial.</param>
        /// <returns>True when every parameter is equal, exactly: the storage keeps doubles as they are.</returns>
        private bool IsPointOf(NDArray row, FrozenTrial trial)
        {
            OrderedDict<string, object?> doled = _trans.Untransform(row);
            foreach (var (name, distribution) in _searchSpace)
                if (distribution.ToInternalRepr(doled[name]) != distribution.ToInternalRepr(trial.Params[name]))
                    return false;
            return true;
        }

        /// <summary>
        ///     The next individual's parameters. Each trial after the last told one uses up a row of the infill population, so the
        ///     row is the number of such trials that are older than this one: 0 for the first trial of a generation, 1 for the
        ///     second, … A running trial counts even when its parameters are not stored yet, which gives workers that ask at the
        ///     same time a row each.
        /// </summary>
        /// <param name="trials">The available study trial snapshots in study order.</param>
        /// <param name="lastToldTrialNumber">The last study-local trial number already consumed by the optimizer.</param>
        /// <param name="trialNumber">The number of the trial that asks.</param>
        /// <returns>
        ///     One suggested configuration mapped back into the original Optuna parameter distributions; empty, which leaves the
        ///     trial to the independent sampler, when pymoo finds no new point at all.
        /// </returns>
        /// <remarks>
        ///     A generation takes more trials than the population has rows when some of them fail, or when more workers than
        ///     individuals are at work. pymoo is then asked for another set of offspring of the same parents, instead of handing out
        ///     the first rows a second time.
        /// </remarks>
        internal OrderedDict<string, object?> Ask(IReadOnlyList<FrozenTrial> trials, int lastToldTrialNumber, int trialNumber)
        {
            int index = 0;
            foreach (FrozenTrial t in trials)
                if (t.Number > lastToldTrialNumber && t.Number < trialNumber
                    && (t.State == TrialState.Running || IsCompatible(t)))
                    index++;

            NDArray? x; // the infill population's (pop_size, n) design matrix
            while (true)
            {
                using (PyObject pop = Python.pymoo.Algorithm.ask(_algo))
                    x = Rows(pop);
                if (x is null)
                    return new OrderedDict<string, object?>();
                int rows = (int)x.shape[0];
                if (index < rows)
                    break;
                index -= rows;
            }

            // The doled individual's row is a 1-D NDArray — SearchSpaceTransform.Untransform consumes it
            // directly (no double[] round-trip, no element loop).
            return _trans.Untransform(x[index]);
        }

        /// <summary>Build the pymoo algorithm (with an optional injected initial population) and
        /// <c>setup</c> it against the problem + seed. Under the GIL.</summary>
        /// <param name="sampling">An optional borrowed NumPy matrix used to seed the initial population.</param>
        /// <returns>A new owned Python reference; dispose it while holding the GIL. Input handles remain owned by their callers.</returns>
        private PyObject BuildAlgorithm(PyObject? sampling)
        {
            (string module, string className) = PymooAlgorithmMap.Resolve(_algorithm);
            using PyDict kwargs = BuildAlgorithmKwargs(_algorithm, _options, _populationSize, _nObj, _seed, _directions);
            if (sampling is not null)
                kwargs["sampling"] = sampling;
            PyObject algo = Python.pymoo.CreateAlgorithm(module, className, kwargs);
            Python.pymoo.Algorithm.setup(algo, _problem, _seed);
            return algo;
        }

        /// <summary>
        ///     Build the keyword arguments for the pymoo algorithm constructor: the shared genetic
        ///     operators (SBX crossover / PM mutation / duplicate elimination, accepted by every family),
        ///     then the family-specific arguments — a <c>pop_size</c> for the population-size algorithms;
        ///     <c>ref_dirs</c> (Das–Dennis or Riesz energy) + RVEA's <c>alpha</c>/<c>adapt_freq</c> for the
        ///     reference-direction algorithms; <c>ref_points</c> (+ <c>epsilon</c>/<c>weights</c>/
        ///     <c>extreme_points_as_reference_points</c>, or <c>pop_per_ref_point</c>/<c>mu</c>) for the
        ///     reference-point algorithms. The caller disposes the returned dict. Under the GIL.
        /// </summary>
        /// <param name="algorithm">The pymoo algorithm selected by the caller.</param>
        /// <param name="options">The algorithm-specific genetic operator and reference-point settings.</param>
        /// <param name="populationSize">The requested number of individuals; reference-based algorithms may derive their effective size from references.</param>
        /// <param name="nObj">The number of objective columns.</param>
        /// <param name="seed">The random seed; where nullable, null leaves seed selection to the documented runtime default.</param>
        /// <param name="directions">One direction per objective, in objective-index order.</param>
        /// <returns>A new owned Python reference; dispose it while holding the GIL. Input handles remain owned by their callers.</returns>
        /// <exception cref="NumSharp.ValueError">The selected reference-point algorithm has no configured reference points.</exception>
        private static PyDict BuildAlgorithmKwargs(
            PymooAlgorithm algorithm, PymooAlgorithmOptions options, int populationSize, int nObj, int seed,
            IReadOnlyList<StudyDirection> directions)
        {
            var kwargs = new PyDict();
            try
            {
                // Genetic operators — every algorithm accepts these. A null eta/prob keeps pymoo's own
                // default operator; eliminate_duplicates is sent ONLY when turned off (True is pymoo's
                // default across these algorithms), so the default path stays byte-identical to a stock
                // pymoo run. (PyFloat is ambiguous with OptunaSharp.Distributions.PyFloat and the root
                // `Python` class shadows the Python.Runtime namespace here — scalars cross via ToPython.)
                if (options.CrossoverEta is not null || options.CrossoverProbability is not null)
                {
                    using PyObject sbx = Python.pymoo.SBX(options.CrossoverEta, options.CrossoverProbability);
                    kwargs["crossover"] = sbx;
                }
                if (options.MutationEta is not null || options.MutationProbability is not null)
                {
                    using PyObject pm = Python.pymoo.PM(options.MutationEta, options.MutationProbability);
                    kwargs["mutation"] = pm;
                }
                if (!options.EliminateDuplicates)
                    using (PyObject elim = false.ToPython())
                        kwargs["eliminate_duplicates"] = elim;

                if (algorithm == PymooAlgorithm.Spea2)
                    using (PyObject survival = Python.pymoo.SPEA2Survival())
                        kwargs["survival"] = survival;

                if (PymooAlgorithmMap.UsesReferenceDirections(algorithm))
                {
                    using PyObject refDirs = BuildReferenceDirections(options, nObj, populationSize, seed);
                    kwargs["ref_dirs"] = refDirs;
                    if (algorithm == PymooAlgorithm.Rvea)
                    {
                        using (PyObject alpha = options.RveaAlpha.ToPython())
                            kwargs["alpha"] = alpha;
                        using (PyObject adaptFreq = options.RveaAdaptFrequency.ToPython())
                            kwargs["adapt_freq"] = adaptFreq;
                    }
                }
                else if (PymooAlgorithmMap.UsesReferencePoints(algorithm))
                {
                    if (options.ReferencePoints is null || options.ReferencePoints.Length == 0)
                        throw new NumSharp.ValueError(
                            $"{algorithm} requires reference points; set PymooAlgorithmOptions.ReferencePoints.");
                    using PyObject refPoints = BuildReferencePoints(options.ReferencePoints, nObj, directions);
                    kwargs["ref_points"] = refPoints;
                    if (algorithm == PymooAlgorithm.RNsga3)
                    {
                        using (PyObject popPerRef = new PyInt(options.PopulationPerReferencePoint))
                            kwargs["pop_per_ref_point"] = popPerRef;
                        using (PyObject mu = options.Mu.ToPython())
                            kwargs["mu"] = mu;
                    }
                    else // RNsga2
                    {
                        using (PyObject popSize = new PyInt(populationSize))
                            kwargs["pop_size"] = popSize;
                        using (PyObject epsilon = options.Epsilon.ToPython())
                            kwargs["epsilon"] = epsilon;
                        if (options.ExtremePointsAsReferencePoints)
                            using (PyObject extreme = true.ToPython())
                                kwargs["extreme_points_as_reference_points"] = extreme;
                        if (options.Weights is not null)
                        {
                            // ToNumpy copies, so the NDArray is a disposable transient.
                            using NDArray weightsNd = np.array(options.Weights, copy: false);
                            using PyObject weights = PymooInterop.ToNumpy(weightsNd);
                            kwargs["weights"] = weights;
                        }
                    }
                }
                else // population-size family
                {
                    using PyObject popSize = new PyInt(populationSize);
                    kwargs["pop_size"] = popSize;
                }
                return kwargs;
            }
            catch
            {
                kwargs.Dispose();
                throw;
            }
        }

        /// <summary><c>get_reference_directions("das-dennis", n_obj, n_partitions=…)</c> or
        /// <c>("energy", n_obj, n_points, seed=…)</c>. Dispose the result. Under the GIL.</summary>
        /// <param name="options">The algorithm-specific genetic operator and reference-point settings.</param>
        /// <param name="nObj">The number of objective columns.</param>
        /// <param name="populationSize">The requested number of individuals; reference-based algorithms may derive their effective size from references.</param>
        /// <param name="seed">The random seed; where nullable, null leaves seed selection to the documented runtime default.</param>
        /// <returns>A new owned Python reference; dispose it while holding the GIL. Input handles remain owned by their callers.</returns>
        private static PyObject BuildReferenceDirections(
            PymooAlgorithmOptions options, int nObj, int populationSize, int seed)
        {
            using var kwargs = new PyDict();
            if (options.ReferenceDirectionsMethod == PymooReferenceDirections.Energy)
            {
                int nPoints = options.NumberOfReferenceDirections ?? populationSize;
                using PyObject nPointsPy = new PyInt(nPoints);
                using (PyObject seedPy = new PyInt(seed))
                    kwargs["seed"] = seedPy;
                return Python.pymoo.get_reference_directions("energy", nObj, kwargs, nPointsPy);
            }

            int nPartitions = options.NumberOfPartitions ?? 12;
            using (PyObject nPartitionsPy = new PyInt(nPartitions))
                kwargs["n_partitions"] = nPartitionsPy;
            return Python.pymoo.get_reference_directions("das-dennis", nObj, kwargs);
        }

        /// <summary>A <c>double[][]</c> of reference points → an independent numpy <c>(k, n_obj)</c> array
        /// in pymoo's (minimized) objective space, applying the maximize sign flip. Dispose the result.
        /// Under the GIL.</summary>
        /// <param name="refPoints">Reference-point rows in the study's original objective orientation.</param>
        /// <param name="nObj">The number of objective columns.</param>
        /// <param name="directions">One direction per objective, in objective-index order.</param>
        /// <returns>A new owned Python reference; dispose it while holding the GIL. Input handles remain owned by their callers.</returns>
        /// <exception cref="NumSharp.ValueError">A reference point does not have one coordinate per objective.</exception>
        private static PyObject BuildReferencePoints(
            double[][] refPoints, int nObj, IReadOnlyList<StudyDirection> directions)
        {
            var matrix = new double[refPoints.Length, nObj];
            for (int i = 0; i < refPoints.Length; i++)
            {
                if (refPoints[i].Length != nObj)
                    throw new NumSharp.ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"Each reference point must have {nObj} objectives; point {i} has {refPoints[i].Length}."));
                for (int j = 0; j < nObj; j++)
                    matrix[i, j] = directions[j] == StudyDirection.Maximize ? -refPoints[i][j] : refPoints[i][j];
            }
            // ToNumpy copies, so the matrix NDArray is a disposable transient.
            using NDArray matrixNd = np.array(matrix, copy: false);
            return PymooInterop.ToNumpy(matrixNd);
        }

        /// <summary>Every search-space parameter is present in the trial, its distribution is compatible,
        /// and its value lies inside the distribution (Optuna's <c>_is_compatible</c>). The current
        /// running trial — whose parameters are not yet set — fails the presence check, so it is excluded
        /// from the generation bookkeeping.</summary>
        /// <param name="trial">The trial being mirrored, sampled, or checked for optimizer compatibility.</param>
        /// <returns>Whether every required parameter exists with a compatible distribution.</returns>
        private bool IsCompatible(FrozenTrial trial)
        {
            foreach (var (name, distribution) in _searchSpace)
            {
                if (!trial.Params.ContainsKey(name))
                    return false;
                Distribution.CheckDistributionCompatibility(distribution, trial.Distributions[name]);
                double internalRepr = distribution.ToInternalRepr(trial.Params[name]);
                if (!distribution.Contains(internalRepr))
                    return false;
            }
            return true;
        }

        /// <summary>Selects compatible trials after the replay cursor and in the requested lifecycle states.</summary>
        /// <param name="trials">The available study trial snapshots in study order.</param>
        /// <param name="lastTold">The last study-local trial number already consumed by the optimizer.</param>
        /// <param name="targetStates">The lifecycle states eligible for replay, or null for all states.</param>
        /// <returns>The compatible trial snapshots eligible for replay after the cursor.</returns>
        private List<FrozenTrial> CollectTargetTrials(
            IReadOnlyList<FrozenTrial> trials, int lastTold, TrialState[]? targetStates)
        {
            var result = new List<FrozenTrial>();
            foreach (FrozenTrial t in trials)
            {
                if (t.Number <= lastTold)
                    continue;
                if (!IsCompatible(t))
                    continue;
                if (targetStates is not null && Array.IndexOf(targetStates, t.State) < 0)
                    continue;
                result.Add(t);
            }
            return result;
        }

        /// <summary>Releases owned Python references while holding the GIL.</summary>
        public void Dispose()
        {
            _algo.Dispose();
            _problem.Dispose();
        }
    }
}
