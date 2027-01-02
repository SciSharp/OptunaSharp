using System;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Samplers.Nsgaii;

/// <summary>
///     Simplex Crossover operation used by <see cref="NSGAIISampler" />. Port of
///     <c>optuna/samplers/nsgaii/_crossovers/_spx.py: SPXCrossover</c> (experimental v3.0.0).
///
///     Uniformly samples child individuals from within a single simplex similar to the simplex
///     produced by the (three) parent individuals.
/// </summary>
public class SPXCrossover : BaseCrossover
{
    private readonly double? _epsilon;

    /// <param name="epsilon">Expansion rate. If unset, defaults to <c>sqrt(len(search_space) + 2)</c>.</param>
    /// <summary>Configures expansion of the simplex formed by three numerical parent vectors.</summary>
    public SPXCrossover(double? epsilon = null)
    {
        _epsilon = epsilon;
    }

    /// <inheritdoc />
    public override int NParents => 3;

    /// <inheritdoc />
    public override double[] Crossover(
        double[][] parentsParams, NumPyRandom rng, Study study, double[,] searchSpaceBounds)
    {
        int nParents = NParents;
        int nParams = searchSpaceBounds.GetLength(0);
        int n = nParents - 1;

        // G = np.mean(parents_params, axis=0)  (Equation (1)).
        Span<double> g = nParams <= 128 ? stackalloc double[nParams] : new double[nParams];
        for (int c = 0; c < nParams; c++)
        {
            double sum = parentsParams[0][c];
            for (int k = 1; k < nParents; k++)
                sum += parentsParams[k][c];
            g[c] = sum / nParents;
        }

        // rs = np.power(rng.rand(n), 1 / (np.arange(n) + 1))  (Equation (2)).
        Span<double> rs = n <= 128 ? stackalloc double[n] : new double[n];
        NumPyDraws.RandomSample(rng, rs);
        for (int i = 0; i < n; i++)
            rs[i] = Math.Pow(rs[i], 1.0 / (i + 1));

        double epsilon = _epsilon ?? Math.Sqrt(nParams + 2);
        // Equations 3–5 use only consecutive vertices of a single
        // coordinate. Keep the original recurrence and its initial +0.
        var child = new double[nParams];
        for (int c = 0; c < nParams; c++)
        {
            double previous = g[c] + epsilon * (parentsParams[0][c] - g[c]);
            double correction = 0.0;
            for (int k = 1; k < nParents; k++)
            {
                double next = g[c] + epsilon * (parentsParams[k][c] - g[c]);
                correction = rs[k - 1] * (previous - next + correction);
                previous = next;
            }
            child[c] = previous + correction;
        }
        return child;
    }
}
