using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Logging;

namespace OptunaSharp.Samplers;

/// <summary>
///     A Quasi Monte Carlo sampler that generates low-discrepancy sequences. Port of
///     <c>optuna/samplers/_qmc.py: QMCSampler</c> (experimental since Optuna 3.0.0).
///
///     <para>Optuna's sampler wraps <c>scipy.stats.qmc</c>. OptunaSharp reproduces the non-scrambled
///     Sobol' and Halton sequences bit-for-bit through <see cref="QuasiMonteCarlo" />. The search
///     space is fixed by the first trial of the study; the first trial (and any parameter outside the
///     relative search space) is drawn by the <c>independent_sampler</c> (a <see cref="RandomSampler" />
///     by default, so those draws stay on MT19937).</para>
///
///     <para><b>Scrambling (PORTING_PLAN Phase 2.12 — complete).</b> Both randomizations are ported
///     bit-exact vs scipy, seeded by <c>numpy.random.default_rng(seed)</c>: scrambled Sobol' through
///     <see cref="Internal.ScrambledSobol" /> (the linear-matrix-scramble + digital shift) and scrambled
///     Halton through <see cref="Internal.ScrambledHalton" /> (Owen's digit permutations — scipy's
///     <c>_van_der_corput_permutations</c> over NumSharp's <c>Generator.shuffle</c>). Every
///     <c>(qmc_type, scramble)</c> combination is supported.</para>
/// </summary>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.QMCSampler.html">Official Optuna QMCSampler reference.</seealso>
public class QMCSampler : BaseSampler
{
    private static readonly TrialState[] SuggestedStates = { TrialState.Complete, TrialState.Pruned };
    private static readonly Logger _logger = OptunaLogging.GetLogger("optuna.samplers._qmc");

    private readonly bool _scramble;
    private readonly long _seed;

    /// <summary>The names of the search space <see cref="_lastKeyQmcId" /> was computed for, in order (plan 14).</summary>
    private string[]? _lastKeyNames;

    /// <summary>The distribution objects of that search space, compared by reference.</summary>
    private BaseDistribution[]? _lastKeyDistributions;

    /// <summary>The last sample-id attribute key computed; <see langword="null" /> before the first relative sample.</summary>
    private string? _lastKeyQmcId;

    /// <summary>
    ///     The scrambled Sobol' sequence of this sampler's seed for the last dimension asked for (plan 15), or
    ///     <see langword="null" /> before the first scrambled Sobol' sample.
    /// </summary>
    /// <remarks>
    ///     Optuna rebuilds <c>qmc.Sobol(d, seed)</c> and fast-forwards it on every trial; the port used to do the same,
    ///     re-drawing the scramble and generating every point up to <c>sample_id</c>, which made a study O(n²). The
    ///     sequence is a pure function of <c>(d, seed)</c> and the seed never changes, so the engine is built once per
    ///     dimension and each point is computed directly. Read and written with <see cref="Volatile" />: the engine is
    ///     immutable, so concurrent trials may share it, and a race only builds an equal engine twice.
    /// </remarks>
    private ScrambledSobol.Engine? _scrambledSobol;

    /// <summary>
    ///     The scrambled Halton sequence of this sampler's seed for the last dimension asked for (plan 15), or
    ///     <see langword="null" /> before the first scrambled Halton sample. Kept for the same reason as
    ///     <see cref="_scrambledSobol" />: its digit permutations were re-drawn on every trial.
    /// </summary>
    private ScrambledHalton.Engine? _scrambledHalton;
    private readonly BaseSampler _independentSampler;
    private readonly bool _warnIndependentSampling;
    private readonly string _qmcType;

    /// <param name="qmcType">The QMC sequence: <c>"sobol"</c> (default) or <c>"halton"</c>.</param>
    /// <param name="scramble">Apply scrambling (randomization) to the QMC sequence; seeded by <paramref name="seed" />.</param>
    /// <param name="seed">Seed for the independent sampler and, when <paramref name="scramble" /> is set, the QMC scrambling.</param>
    /// <param name="independentSampler">Sampler for the first trial / non-relative params. Defaults to <see cref="RandomSampler" />.</param>
    /// <param name="warnAsynchronousSeeding">Warn when scrambling is on without a manual seed.</param>
    /// <param name="warnIndependentSampling">Warn when a parameter falls back to independent sampling.</param>
    /// <summary>Configures a Sobol or Halton sequence and its independent fallback sampler.</summary>
    /// <exception cref="NumSharp.ValueError">The requested sequence type is neither sobol nor halton.</exception>
    public QMCSampler(
        string qmcType = "sobol",
        bool scramble = false,
        int? seed = null,
        BaseSampler? independentSampler = null,
        bool warnAsynchronousSeeding = true,
        bool warnIndependentSampling = true)
    {
        // Optuna decorates QMCSampler with @experimental_class("3.0.0"), which raises an
        // ExperimentalWarning on construction. OptunaSharp targets the Optuna 5.x surface and treats
        // this sampler as stable, so that warning is intentionally omitted (deliberate divergence).

        if (qmcType is "halton" or "sobol")
            _qmcType = qmcType;
        else
            throw new ValueError($"The `qmc_type='{qmcType}'` is invalid. Choose either `halton` or `sobol`.");

        _scramble = scramble;
        // Optuna sets `_seed = np.random.PCG64().random_raw() if seed is None else seed` — a value
        // fixed for this sampler instance (so its scrambling is stable across trials) but random across
        // processes when unseeded. Non-scrambled sequences never consult the seed.
        if (seed is not null)
            _seed = seed.Value;
        else if (scramble)
            // Non-reproducible by design (Optuna warns via _log_asynchronous_seeding below). Drawn from
            // OS entropy through NumSharp's PCG64 (`default_rng()`) — never System.Random.
            _seed = (int)np.random.default_rng().integers(int.MaxValue);
        else
            _seed = 0;  // unused when scramble=False (both the hash and the engine ignore it).
        _independentSampler = independentSampler ?? new RandomSampler(seed);
        _warnIndependentSampling = warnIndependentSampling;

        if (seed is null && scramble && warnAsynchronousSeeding)
            LogAsynchronousSeeding();
    }

    /// <inheritdoc />
    public override void ReseedRng() => _independentSampler.ReseedRng();

    /// <summary>
    ///     The study's lowest-numbered COMPLETE or PRUNED trial, or null when there is none: what Optuna reads as
    ///     <c>sorted(past_trials, key=lambda t: t.number)[0]</c> after
    ///     <c>study._get_trials(deepcopy=False, states=(COMPLETE, PRUNED), use_cache=True)</c>.
    /// </summary>
    /// <param name="study">The study being sampled.</param>
    /// <returns>The first finished-and-suggested trial in number order, or null.</returns>
    /// <exception cref="NumSharp.KeyError">The study no longer exists in storage.</exception>
    /// <remarks>
    ///     <para>Reads through <see cref="Study.GetTrialsForSampler" /> and stops at the first match (Rustuna plan 13,
    ///     item S3): the history is in number order, so the first match is the minimum. On an in-memory storage that
    ///     read is the zero-copy view and the first trial is usually the answer, so an ask costs O(1) instead of a copy
    ///     and a sort of the whole history; elsewhere it is Optuna's read, cache included.</para>
    ///     <para>Optuna's read also takes the per-ask trial snapshot (<c>cached_all_trials</c>) when there is none, and
    ///     the zero-copy view does not. While no trial is COMPLETE or PRUNED, that snapshot's timing is observable:
    ///     <see cref="InferRelativeSearchSpace" /> unions the RUNNING trials' distributions from it, and a snapshot
    ///     taken later shows parameters Optuna's does not (QA-106). So a read that finds no such trial takes the
    ///     snapshot as Optuna's would. Once one exists, the union is never read again and the finished records the
    ///     other readers see do not change, so the snapshot is not taken and the O(1) read stays.</para>
    /// </remarks>
    private static FrozenTrial? FirstSuggestedTrial(Study study)
    {
        var trials = study.GetTrialsForSampler(useCache: true);
        for (int i = 0; i < trials.Count; i++)
        {
            var past = trials[i];
            if (Array.IndexOf(SuggestedStates, past.State) >= 0)
                return past;
        }

        // Still in the warm-up: take the snapshot now, where Optuna's _get_trials(use_cache=True) takes it (QA-106).
        // A no-op when it exists already, as it always does for a storage without the zero-copy view.
        study.GetTrialsInternal(deepcopy: false, states: null, useCache: true);
        return null;
    }

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
    {
        // Optuna takes past_trials = every COMPLETE or PRUNED trial, then the first of them by number. The history is
        // in number order, so that is the first such trial met, and the scan stops there (plan 13, item S3): the copied
        // and sorted history made each ask of a long QMC study O(n log n) for one record.
        FrozenTrial? firstTrial = FirstSuggestedTrial(study);
        // The initial trial is sampled by the independent sampler.
        if (firstTrial is null)
        {
            var pendingTrials = study.GetTrialsInternal(
                deepcopy: false, states: new[] { TrialState.Running }, useCache: true);
            if (pendingTrials.Count == 0)
                return new OrderedDict<string, BaseDistribution>();

            var unionSearchSpace = new OrderedDict<string, BaseDistribution>();
            HashSet<string>? intersectionKeys = null;
            foreach (var t in pendingTrials)
            {
                var space = t.Distributions;
                foreach (var (name, dist) in space)
                    unionSearchSpace[name] = dist;
                if (intersectionKeys is null)
                    intersectionKeys = new HashSet<string>(space.Keys);
                else if (space.Count > 0)
                    intersectionKeys.IntersectWith(space.Keys);
            }

            if (intersectionKeys is not null && !intersectionKeys.SetEquals(unionSearchSpace.Keys))
                _logger.Warning(
                    "`QMCSampler` assumes that the search space does not include any conditions. " +
                    "Please make sure the provided search space is non-conditional.");
            return unionSearchSpace;
        }

        // If an initial trial was already made, construct the search space from the first trial.
        var firstDistributions = firstTrial.Distributions;
        if (firstDistributions is OrderedDict<string, BaseDistribution> ordered)
            return ordered.ShallowClone();
        var result = new OrderedDict<string, BaseDistribution>(firstDistributions.Count);
        foreach (var (name, dist) in firstDistributions)
            result[name] = dist;
        return result;
    }

    /// <inheritdoc />
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        // Optuna asks whether any trial is COMPLETE or PRUNED; the first one found answers it (plan 13, item S3).
        if (FirstSuggestedTrial(study) is not null)
        {
            if (_warnIndependentSampling)
                LogIndependentSampling(trial, paramName);
        }

        return _independentSampler.SampleIndependent(study, trial, paramName, paramDistribution);
    }

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
    {
        if (searchSpace.Count == 0)
            return new OrderedDict<string, object?>();

        // Map each categorical parameter to FloatDistribution(0, C): it takes one QMC coordinate in
        // [0, C), and int(value) (a floor, since the engines emit values in [0, 1)) gives a uniform
        // choice index in [0, C - 1]. IntDistribution would round to nearest and bias the boundaries.
        OrderedDict<string, BaseDistribution>? combined = null;
        foreach (var (name, dist) in searchSpace)
        {
            if (dist is CategoricalDistribution cat)
            {
                combined ??= searchSpace.ShallowClone();
                combined[name] = new FloatDistribution(0, cat.Choices.Count);
            }
        }

        int dim = searchSpace.Count;
        Span<double> qmcPoint = dim <= 128 ? stackalloc double[dim] : new double[dim];
        SampleQmc(study, searchSpace, qmcPoint);
        if (combined is null)
        {
            // Each numerical parameter has exactly one column. Decode the unit point
            // in place in the loop, keeping Unscale's multiply and add in that order.
            var parameters = new OrderedDict<string, object?>(searchSpace.Count);
            int i = 0;
            foreach (var (name, distribution) in searchSpace)
            {
                var (low, high) = SearchSpaceTransform.NumericalBounds(distribution, transformLog: true, transformStep: true);
                double value = low + qmcPoint[i++] * (high - low);
                parameters[name] = SearchSpaceTransform.UntransformNumericalParam(value, distribution, transformLog: true);
            }
            return parameters;
        }

        var trans = new SearchSpaceTransform(combined, transform01: true);
        var sample = trans.UntransformValues(qmcPoint);

        // Untransform owns this dictionary. Replacing existing values preserves column order.
        foreach (var (name, dist) in searchSpace)
            if (dist is CategoricalDistribution cat)
                sample[name] = cat.ToExternalRepr((long)(double)sample[name]!);
        return sample;
    }

    /// <inheritdoc />
    public override void BeforeTrial(Study study, FrozenTrial trial)
        => _independentSampler.BeforeTrial(study, trial);

    /// <inheritdoc />
    public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
        => _independentSampler.AfterTrial(study, trial, state, values);

    /// <summary>Python <c>_sample_qmc</c>: the QMC point at this trial's <c>sample_id</c>.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <param name="point">The next low-discrepancy point in the unit cube.</param>
    private void SampleQmc(Study study, OrderedDict<string, BaseDistribution> searchSpace, Span<double> point)
    {
        int sampleId = FindSampleId(study, searchSpace);  // `sample_id` starts from 0.
        int d = searchSpace.Count;
        // Optuna does `fast_forward(sample_id)` then `random(1)`, i.e. the point at index sample_id.
        if (_qmcType == "sobol")
        {
            if (!_scramble)
            {
                QuasiMonteCarlo.FillSobolPoint(point, (ulong)sampleId);
                return;
            }
            // Scrambled Sobol': `Sobol(d, seed, scramble=True).fast_forward(sample_id).random(1)` is the
            // point at index sample_id of the scrambled sequence (verified bit-exact vs scipy). The engine is
            // a pure function of (d, seed), so it is built once and kept (plan 15); it is immutable, so
            // parallel trials need no lock (the sample_id counter itself is already serialized through the
            // storage attr).
            ScrambledSobol.Engine? sobol = Volatile.Read(ref _scrambledSobol);
            if (sobol is null || sobol.Dim != d)
            {
                sobol = ScrambledSobol.Create(d, (int)_seed);
                Volatile.Write(ref _scrambledSobol, sobol);
            }
            sobol.FillPoint((ulong)sampleId, point);
            return;
        }
        // Halton.
        if (!_scramble)
        {
            QuasiMonteCarlo.FillHaltonPoint(point, (ulong)sampleId);
            return;
        }
        // Scrambled Halton: `Halton(d, seed, scramble=True).fast_forward(sample_id).random(1)` is the
        // Owen-permuted point at index sample_id (verified bit-exact vs scipy). Like scrambled Sobol' the
        // engine is a pure function of (d, seed) — permutation init is its only rng draw — so it is kept.
        ScrambledHalton.Engine? halton = Volatile.Read(ref _scrambledHalton);
        if (halton is null || halton.Dim != d)
        {
            halton = ScrambledHalton.Create(d, (int)_seed);
            Volatile.Write(ref _scrambledHalton, halton);
        }
        halton.FillPoint((ulong)sampleId, point);
    }

    /// <summary>Python <c>_find_sample_id</c>: a per-(engine, search space[, seed]) counter in the study attrs.</summary>
    /// <param name="study">Study supplying trial history, objective directions, and storage.</param>
    /// <param name="searchSpace">Ordered parameter distributions defining the coordinates used by this operation.</param>
    /// <returns>The sequence index allocated to this trial.</returns>
    private int FindSampleId(Study study, OrderedDict<string, BaseDistribution> searchSpace)
    {
        string keyQmcId = QmcIdKey(searchSpace);

        object? value = study.Storage.GetType() == typeof(Storages.InMemoryStorage)
            ? ((Storages.InMemoryStorage)study.Storage).ReadStudySystemAttr(study.StudyId, keyQmcId)
            : study.Storage.GetStudySystemAttrs(study.StudyId).GetValueOrDefault(keyQmcId);
        int sampleId = (value is null ? -1 : Convert.ToInt32(value)) + 1;
        study.Storage.SetStudySystemAttr(study.StudyId, keyQmcId, sampleId);
        return sampleId;
    }

    /// <summary>
    ///     The study system attribute holding this engine's last sample id for <paramref name="searchSpace" />: Optuna's
    ///     <c>"qmc:" + sha256(json.dumps(qmc_vars))</c>, where <c>qmc_vars</c> holds the engine kind, the search space as
    ///     <c>str(distribution)</c> by sorted name, and the scramble flag and seed.
    /// </summary>
    /// <param name="searchSpace">The relative search space being sampled.</param>
    /// <returns>The attribute key, <c>qmc:</c> followed by 64 lowercase hex digits.</returns>
    /// <remarks>
    ///     The key is a pure function of the search space and this sampler's fixed settings, and it was about a quarter of a
    ///     40-parameter QMC trial (each distribution's repr, a JSON document and a hash, per trial). It is kept for the last
    ///     search space and reused while the next call passes the same names with the very same distribution objects (plan
    ///     14), which a study's relative search space does from its first trial on. Reference identity, not value equality,
    ///     decides: two categoricals can be equal by Python's rules (<c>True == 1</c>) and still print differently, so
    ///     only the same objects are known to print the same. Runs under the sampler's lock, like all of sampling.
    /// </remarks>
    internal string QmcIdKey(OrderedDict<string, BaseDistribution> searchSpace)
    {
        if (_lastKeyQmcId is not null && _lastKeyNames!.Length == searchSpace.Count)
        {
            bool same = true;
            int i = 0;
            foreach (var (name, distribution) in searchSpace)
            {
                if (!ReferenceEquals(_lastKeyDistributions![i], distribution) || !string.Equals(_lastKeyNames[i], name, StringComparison.Ordinal))
                {
                    same = false;
                    break;
                }
                i++;
            }
            if (same)
                return _lastKeyQmcId;
        }

        // Sort by keys to make the order static.
        var searchSpaceStr = new OrderedDict<string, object?>(searchSpace.Count);
        foreach (var name in searchSpace.Keys.OrderBy(k => k, StringComparer.Ordinal))
            searchSpaceStr[name] = searchSpace[name].ToString();

        var qmcVars = new OrderedDict<string, object?>
        {
            ["qmc_type"] = _qmcType,
            ["search_space"] = searchSpaceStr,
        };
        // Sobol/Halton sequences without scrambling do not use the seed.
        if (_scramble)
        {
            qmcVars["scramble"] = true;
            qmcVars["seed"] = _seed;
        }
        else
        {
            qmcVars["scramble"] = false;
        }

        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(PyJson.Dumps(qmcVars)));
        string keyQmcId = "qmc:" + Convert.ToHexString(hash).ToLowerInvariant();

        // Remember the space this key belongs to, by its names and the distribution objects themselves.
        var names = new string[searchSpace.Count];
        var distributions = new BaseDistribution[searchSpace.Count];
        int position = 0;
        foreach (var (name, distribution) in searchSpace)
        {
            names[position] = name;
            distributions[position] = distribution;
            position++;
        }
        _lastKeyNames = names;
        _lastKeyDistributions = distributions;
        _lastKeyQmcId = keyQmcId;
        return keyQmcId;
    }

    /// <summary>Warns that independently seeded scrambled sequences lose their shared low-discrepancy structure.</summary>
    private static void LogAsynchronousSeeding()
        => _logger.Warning(
            "No seed is provided for `QMCSampler` and the seed is set randomly. " +
            "If you are running multiple `QMCSampler`s in parallel and/or distributed " +
            " environment, the same seed must be used in all samplers to ensure that resulting " +
            "samples are taken from the same QMC sequence. ");

    /// <summary>Explains why the current parameter is delegated to the independent sampler.</summary>
    /// <param name="trial">Trial snapshot being examined; copy its contents before modifying them.</param>
    /// <param name="paramName">Name of the parameter being suggested or looked up.</param>
    private void LogIndependentSampling(FrozenTrial trial, string paramName)
        => _logger.Warning(string.Format(
            CultureInfo.InvariantCulture,
            IndependentSamplingWarningTemplate,
            paramName,
            trial.Number,
            _independentSampler.GetType().Name,
            GetType().Name,
            "dynamic search space is not supported by `QMCSampler`"));
}
