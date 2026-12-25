using System;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers;

/// <summary>
///     Sampler using random sampling. Port of <c>optuna/samplers/_random.py: RandomSampler</c>.
///
///     This sampler is based on <i>independent sampling</i>.
///     See also <see cref="BaseSampler" /> for more details of 'independent sampling'.
/// </summary>
/// <example>
///     <code>
///     var study = Optuna.CreateStudy(sampler: new RandomSampler());
///     study.Optimize(trial => Math.Pow(trial.SuggestFloat("x", -5, 5), 2), nTrials: 10);
///     </code>
/// </example>
/// <seealso href="https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.RandomSampler.html">Official Optuna RandomSampler reference.</seealso>
public class RandomSampler : BaseSampler
{
    private readonly LazyRandomState _rng;

    /// <param name="seed">Seed for random number generator.</param>
    /// <summary>Creates an independent sampler with a lazily initialized NumPy-compatible random stream.</summary>
    public RandomSampler(int? seed = null)
    {
        _rng = new LazyRandomState(seed);
    }

    /// <summary>Shared lazy NumPy-compatible random-state holder.</summary>
    internal LazyRandomState Rng => _rng;

    /// <inheritdoc />
    public override void ReseedRng()
    {
        // Python: self._rng.rng.seed(), fresh OS entropy: 128 bits through numpy's own key construction,
        // so concurrent workers never share a stream (THREADING.md §6.3).
        OsEntropySeed.Reseed(_rng.Rng);
    }

    /// <summary>
    ///     A new <see cref="RandomSampler" /> with a generator of its own, for a <see cref="SamplerConcurrency.PerWorker" />
    ///     worker. Independent draws need no shared state, so separate instances never correlate (0 duplicate samples in
    ///     the measured eight-instance runs).
    /// </summary>
    /// <returns>A fresh instance, or <see langword="null" /> for a subclass, which keeps shared access.</returns>
    internal override BaseSampler? CreateWorkerInstance()
        // The executor reseeds it from OS entropy before each trial, so the seed given here does not matter.
        => GetType() == typeof(RandomSampler) ? new RandomSampler() : null;

    /// <inheritdoc />
    public override OrderedDict<string, BaseDistribution> InferRelativeSearchSpace(Study study, FrozenTrial trial)
        => new();

    /// <inheritdoc />
    public override OrderedDict<string, object?> SampleRelative(
        Study study, FrozenTrial trial, OrderedDict<string, BaseDistribution> searchSpace)
        => new();

    /// <inheritdoc />
    /// <remarks>
    ///     Optuna draws <c>rng.uniform(trans.bounds[:, 0], trans.bounds[:, 1])</c> over the transform's bound rows (one row
    ///     for a numerical parameter, one per choice for a categorical one) and untransforms the result. This draws the
    ///     same rows one at a time through <see cref="NumPyDraws.Uniform" />: each row is NumPy's <c>low + (high - low) * U</c>
    ///     from the same uniform in the same order, so the value and the generator's next state are Optuna's bit for bit
    ///     (pinned live by <c>RandomSamplerParityTests</c>). The array form's only other difference, raising before any draw
    ///     when some range is infinite, cannot arise here: a numerical parameter has one row and every categorical row is
    ///     [0, 1].
    ///     <para>Why not the array form (plan 14): it built five NumSharp arrays per suggestion (the bounds, two column
    ///     views, the draws and the untransform's float64 copy) and left them to the finalizer, which made GC pauses 47 %
    ///     of a 40-parameter random search.</para>
    ///     <para>
    ///         <b>No transform object (2026-12-07 perf pass).</b> A one-parameter <see cref="SearchSpaceTransform" /> was still
    ///         built per suggestion: the search-space dictionary, the bounds matrix, the column maps, the draws array and
    ///         the untransform's result dictionary (about 1 KB and a sixth of a 6-parameter random trial). The draw now reads
    ///         the same pieces directly: a numerical parameter's one row from <see cref="SearchSpaceTransform.NumericalBounds" />
    ///         (the helper the transform's own layout calls) and its value from
    ///         <see cref="SearchSpaceTransform.UntransformNumericalParam" />; a categorical parameter's rows are [0, 1], drawn
    ///         in choice order, and the first maximum wins, as the transform's <c>np.argmax</c>. Same draws in the same
    ///         order, same arithmetic, so the values and the generator's state are unchanged bit for bit.
    ///     </para>
    /// </remarks>
    public override object? SampleIndependent(
        Study study, FrozenTrial trial, string paramName, BaseDistribution paramDistribution)
    {
        if (paramDistribution is FloatDistribution { Log: false, Step: null } continuous)
        {
            // This transform is the identity apart from the open upper endpoint.
            // Direct callers can pass a singleton, which still consumes a draw.
            double value = NumPyDraws.Uniform(_rng.Rng, continuous.Low, continuous.High);
            // A representable value below high is already at most its predecessor.
            return continuous.Single() || value < continuous.High ? value
                : Math.Min(value, MathUtil.NextAfter(continuous.High, continuous.High - 1));
        }

        if (paramDistribution is CategoricalDistribution categorical)
        {
            // One [0, 1] row per choice, drawn in order (Uniform(0, 1) is NumPy's 0 + (1 - 0) * U), then np.argmax: a later
            // row replaces the best only when strictly greater, so the first maximum wins.
            int nChoices = categorical.Choices.Count;
            int argmax = 0;
            var generator = _rng.Rng.get_bit_generator();
            lock (generator.@lock)
            {
                double best = generator.NextDouble();
                for (int i = 1; i < nChoices; i++)
                {
                    double v = generator.NextDouble();
                    if (v > best)
                    {
                        best = v;
                        argmax = i;
                    }
                }
            }
            return categorical.ToExternalRepr(argmax);
        }

        // A numerical parameter is one row; the transform's defaults are log-transformed and step-widened bounds.
        var (low, high) = SearchSpaceTransform.NumericalBounds(paramDistribution, transformLog: true, transformStep: true);
        return SearchSpaceTransform.UntransformNumericalParam(
            NumPyDraws.Uniform(_rng.Rng, low, high), paramDistribution, transformLog: true);
    }
}
