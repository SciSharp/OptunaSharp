using System;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.Nsgaii;

/// <summary>
///     Uniform Crossover operation used by <see cref="NSGAIISampler" />. Port of
///     <c>optuna/samplers/nsgaii/_crossovers/_uniform.py: UniformCrossover</c>.
///
///     Select each parameter with equal probability from the two parent individuals.
/// </summary>
public class UniformCrossover : BaseCrossover
{
    private readonly double _swappingProb;

    /// <param name="swappingProb">Probability of swapping each parameter of the parents during crossover.</param>
    /// <summary>Configures the probability that an offspring coordinate comes from the second parent.</summary>
    /// <exception cref="NumSharp.ValueError">The swapping probability is outside [0, 1].</exception>
    public UniformCrossover(double swappingProb = 0.5)
    {
        if (!(0.0 <= swappingProb && swappingProb <= 1.0))
            throw new ValueError("`swapping_prob` must be a float value within the range [0.0, 1.0].");
        _swappingProb = swappingProb;
    }

    /// <inheritdoc />
    public override int NParents => 2;

    /// <inheritdoc />
    public override double[] Crossover(
        double[][] parentsParams, NumPyRandom rng, Study study, double[,] searchSpaceBounds)
    {
        int nParams = searchSpaceBounds.GetLength(0);
        var child = NumPyDraws.Rand(rng, nParams);
        if (parentsParams is { Length: >= 2 } && parentsParams[0]?.Length >= nParams && parentsParams[1]?.Length >= nParams)
        {
            SelectParents(parentsParams[0], parentsParams[1], child, _swappingProb, child);
            return child;
        }

        // For ragged inputs access only the parent selected by each draw.
        for (int j = 0; j < nParams; j++)
        {
            int mask = child[j] >= _swappingProb ? 1 : 0;
            child[j] = parentsParams[mask][j];
        }
        return child;
    }

    /// <summary>Uniform crossover into a caller-owned row, using that row for the mask first.</summary>
    internal void Combine(ReadOnlySpan<double> first, ReadOnlySpan<double> second,
        NumPyRandom rng, Span<double> child)
    {
        NumPyDraws.RandomSample(rng, child);
        SelectParents(first, second, child, _swappingProb, child);
    }

    internal static void SelectParents(ReadOnlySpan<double> first, ReadOnlySpan<double> second,
        ReadOnlySpan<double> draws, double probability, Span<double> child)
    {
        if (Vector.IsHardwareAccelerated && child.Length >= Vector<double>.Count)
        {
            // Check all input lengths once. Every vector starts at or before
            // last, so the loads and stores stay within these spans.
            int n = child.Length;
            ref double firstStart = ref MemoryMarshal.GetReference(first[..n]);
            ref double secondStart = ref MemoryMarshal.GetReference(second[..n]);
            ref double drawsStart = ref MemoryMarshal.GetReference(draws[..n]);
            ref double output = ref MemoryMarshal.GetReference(child);
            nuint last = (nuint)(n - Vector<double>.Count);
            var threshold = new Vector<double>(probability);

            // The child initially holds the draws. Save the last block before
            // any overlapping store can overwrite its inputs.
            var tailMask = Vector.GreaterThanOrEqual(Vector.LoadUnsafe(ref drawsStart, last), threshold);
            var tail = Vector.ConditionalSelect(tailMask,
                Vector.LoadUnsafe(ref secondStart, last), Vector.LoadUnsafe(ref firstStart, last));
            for (nuint i = 0; i < last; i += (nuint)Vector<double>.Count)
            {
                var mask = Vector.GreaterThanOrEqual(Vector.LoadUnsafe(ref drawsStart, i), threshold);
                Vector.ConditionalSelect(mask, Vector.LoadUnsafe(ref secondStart, i), Vector.LoadUnsafe(ref firstStart, i))
                    .StoreUnsafe(ref output, i);
            }
            tail.StoreUnsafe(ref output, last);
            return;
        }
        for (int i = 0; i < child.Length; i++)
            child[i] = draws[i] >= probability ? second[i] : first[i];
    }
}
