using System;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.Nsgaii;

/// <summary>
///     Simulated Binary Crossover operation used by <see cref="NSGAIISampler" />. Port of
///     <c>optuna/samplers/nsgaii/_crossovers/_sbx.py: SBXCrossover</c> (experimental v3.0.0).
///
///     Generates a child from two parent individuals according to the polynomial probability
///     distribution. Optuna returns only one child, so it uses <c>uniform_crossover_prob</c> and
///     <c>use_child_gene_prob</c> to collapse the two SBX children into one.
/// </summary>
public class SBXCrossover : BaseCrossover
{
    private readonly double? _eta;
    private readonly double _uniformCrossoverProb;
    private readonly double _useChildGeneProb;

    /// <param name="eta">Distribution index. Defaults to 2 for single-objective, 20 for multi-objective.</param>
    /// <param name="uniformCrossoverProb">Probability of uniform crossover between the two candidate children.</param>
    /// <param name="useChildGeneProb">Per-variable probability of using the generated child value over the parent value.</param>
    /// <summary>Configures simulated-binary crossover spread and the policy for choosing each child coordinate.</summary>
    /// <exception cref="NumSharp.ValueError">The distribution index is negative, uniform crossover probability is outside [0, 1], or child-gene probability is outside (0, 1].</exception>
    public SBXCrossover(double? eta = null, double uniformCrossoverProb = 0.5, double useChildGeneProb = 0.5)
    {
        if (eta is not null && eta < 0.0)
            throw new ValueError("The value of `eta` must be greater than or equal to 0.0.");
        _eta = eta;

        if (uniformCrossoverProb < 0.0 || uniformCrossoverProb > 1.0)
            throw new ValueError("The value of `uniform_crossover_prob` must be in the range [0.0, 1.0].");
        if (useChildGeneProb <= 0.0 || useChildGeneProb > 1.0)
            throw new ValueError("The value of `use_child_gene_prob` must be in the range (0.0, 1.0].");
        _uniformCrossoverProb = uniformCrossoverProb;
        _useChildGeneProb = useChildGeneProb;
    }

    /// <inheritdoc />
    public override int NParents => 2;

    /// <inheritdoc />
    public override double[] Crossover(
        double[][] parentsParams, NumPyRandom rng, Study study, double[,] searchSpaceBounds)
    {
        int n = searchSpaceBounds.GetLength(0);
        double eta = _eta ?? (study.IsMultiObjective() ? 20.0 : 2.0);

        Span<double> us = n <= 256 ? stackalloc double[n] : new double[n];
        NumPyDraws.RandomSample(rng, us);

        // The original two-child calculation reads every coordinate before
        // drawing the collapse masks. Reject incomplete rows at that same point.
        if (n > 0 && searchSpaceBounds.GetLength(1) < 2) throw new IndexOutOfRangeException();
        var first = parentsParams[0];
        if (n > 0 && first.Length < n) throw new IndexOutOfRangeException();
        var second = parentsParams[1];
        if (n > 0 && second.Length < n) throw new IndexOutOfRangeException();

        // Keep the exact sequence of use-child, swap and final child draws.
        // Only one side of each selected gene can reach the returned child.
        Span<double> use = n <= 256 ? stackalloc double[n] : new double[n];
        Span<double> order = n <= 256 ? stackalloc double[n] : new double[n];
        bool takeFirst;
        var generator = rng.get_bit_generator();
        lock (generator.@lock)
        {
            for (int j = 0; j < n; j++)
            {
                use[j] = generator.NextDouble();
                order[j] = generator.NextDouble();
            }
            takeFirst = generator.NextDouble() < 0.5;
        }

        var child = new double[n];
        if (_useChildGeneProb != 1.0)
        {
            // A draw at or above the threshold keeps the original order.
            UniformCrossover.SelectParents(takeFirst ? second : first, takeFirst ? first : second,
                order, _uniformCrossoverProb, child);
        }
        for (int j = 0; j < n; j++)
        {
            if (!(use[j] < _useChildGeneProb)) continue;
            bool left = (order[j] >= _uniformCrossoverProb) == takeFirst;
            double xsMin = Math.Min(first[j], second[j]);
            double xsMax = Math.Max(first[j], second[j]);
            double xsDiff = Math.Max(xsMax - xsMin, 1e-10);
            double gap = left ? xsMin - searchSpaceBounds[j, 0] : searchSpaceBounds[j, 1] - xsMax;
            double beta = 1 + 2 * gap / xsDiff;
            double alpha = 2 - Math.Pow(beta, -(eta + 1));
            double u = us[j];
            double betaq = u > 1 / alpha
                ? Math.Pow(1 / (2 - u * alpha), 1 / (eta + 1))
                : Math.Pow(u * alpha, 1 / (eta + 1));
            child[j] = left
                ? 0.5 * ((xsMin + xsMax) - betaq * xsDiff)
                : 0.5 * ((xsMin + xsMax) + betaq * xsDiff);
        }
        return child;
    }
}
