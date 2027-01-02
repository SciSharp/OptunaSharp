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
///     Selects a parent independently for each coordinate. By default, both parents are equally likely.
/// </summary>
public class UniformCrossover : BaseCrossover
{
    private readonly double _swappingProb;

    /// <summary>Configures how each coordinate is inherited from the two parents.</summary>
    /// <param name="swappingProb">
    ///     Probability of choosing the first parent for each coordinate. A draw equal to or above
    ///     this threshold selects the second parent. The default gives each parent an equal chance.
    /// </param>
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

    /// <summary>Fills the child with uniform draws, then replaces each draw with the selected coordinate.</summary>
    /// <param name="first">First parent's coordinates, one per child coordinate.</param>
    /// <param name="second">Second parent's coordinates, one per child coordinate.</param>
    /// <param name="rng">Generator advanced by one uniform draw per child coordinate, in order.</param>
    /// <param name="child">Destination buffer, separate from both parents.</param>
    internal void Combine(ReadOnlySpan<double> first, ReadOnlySpan<double> second,
        NumPyRandom rng, Span<double> child)
    {
        NumPyDraws.RandomSample(rng, child);
        SelectParents(first, second, child, _swappingProb, child);
    }

    /// <summary>Selects the second parent when <c>draw &gt;= probability</c> and the first otherwise.</summary>
    /// <param name="first">Coordinates used for draws below the threshold and for NaN draws.</param>
    /// <param name="second">Coordinates used for draws at or above the threshold.</param>
    /// <param name="draws">One draw per child coordinate, in coordinate order.</param>
    /// <param name="probability">Threshold in [0, 1] for choosing between the parents.</param>
    /// <param name="child">Destination span. It may be the same span as <paramref name="draws" />.</param>
    /// <exception cref="ArgumentOutOfRangeException">A vectorized input span is shorter than the child.</exception>
    /// <exception cref="IndexOutOfRangeException">A scalar read exceeds the draw span or the selected parent.</exception>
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
