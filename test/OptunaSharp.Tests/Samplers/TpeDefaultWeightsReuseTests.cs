using System;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.Tpe;

namespace OptunaSharp.Tests.Samplers;

/// <summary>
///     The Parzen estimator reuses the default observation weights (<see cref="TpeTrialSplit.DefaultWeights" />) of the
///     two most recent sizes instead of computing and validating them for every estimator (2026-12-07 perf pass). These
///     tests build estimators with the default weights for sizes that hit and miss the reuse, alternate, repeat and run
///     on several threads at once, and compare every mixture's weights bit for bit with the normalization of a fresh
///     <see cref="TpeTrialSplit.DefaultWeights" /> result (a size built again right after itself would show a reused array
///     that an earlier estimator wrote); and they check that a weights function that is not the default is still called
///     and validated every time.
/// </summary>
[TestClass]
public class TpeDefaultWeightsReuseTests
{
    [TestMethod]
    [DataRow(128, 256, 128)]
    [DataRow(129, 257, 129)]
    public void RepeatedChoiceLogPdf_MatchesScalarColumnsAtBufferBoundaries(int kernels, int choices, int count)
    {
        var weights = new double[kernels, choices];
        var mixture = new double[kernels];
        for (int k = 0; k < kernels; k++)
        {
            mixture[k] = 1.0 / kernels;
            weights[k, 0] = (double)(k + 1) / (kernels + 2);
            weights[k, choices - 1] = 1.0 - weights[k, 0];
        }
        var distribution = new BatchedCategoricalDistributions(weights);
        var product = new MixtureOfProductDistribution(mixture,
            new BatchedDistributions[] { distribution, distribution });
        var x = new double[count, 2];
        for (int s = 0; s < count; s++)
        {
            x[s, 0] = s % 3 == 0 ? choices - 1 : 0;
            x[s, 1] = s % 5 == 0 ? 1 : choices - 1;
        }
        var values = product.LogPdf(x);
        var row = new double[kernels];
        var terms = new double[kernels];
        for (int s = 0; s < count; s++)
        {
            for (int k = 0; k < kernels; k++)
                row[k] = Math.Log(weights[k, (int)x[s, 0]]) + Math.Log(weights[k, (int)x[s, 1]])
                    + Math.Log(mixture[k]);
            double max = MathUtil.MaxFromNegativeInfinity(row);
            if (double.IsNegativeInfinity(max)) max = 0.0;
            if (FastMath.Enabled)
                VectorMath.ExpShifted(row, max, terms);
            else
                for (int k = 0; k < kernels; k++)
                    terms[k] = Math.Exp(row[k] - max);
            double expected = Math.Log(MathUtil.PairwiseSum(terms)) + max;
            BitConverter.DoubleToInt64Bits(values[s]).Should().Be(BitConverter.DoubleToInt64Bits(expected));
        }
    }

    [TestMethod]
    [DataRow(3, 0.0)]
    [DataRow(11, 1.3)]
    [DataRow(257, 0.01)]
    public void RepeatedCategoryRows_KeepThePairwiseDenominatorOfTheirOwnChoice(int size, double prior)
    {
        var choices = new CategoricalChoice[size];
        for (int i = 0; i < size; i++) choices[i] = (long)i;
        double[] indices = { 0, 1, size - 1, 1, 0, size - 1, 1, 0 };
        var parameters = new ParzenEstimatorParameters(prior, true, false, TpeTrialSplit.DefaultWeights, false);
        var estimator = new ParzenEstimator(new[] { indices },
            new BaseDistribution[] { new CategoricalDistribution(choices) }, parameters);
        var weights = ((BatchedCategoricalDistributions)estimator.MixtureDistribution.Distributions[0]).Weights;
        for (int k = 0; k < indices.Length; k++)
        {
            var row = new double[size];
            Array.Fill(row, prior / indices.Length);
            if (k < indices.Length - 1) row[(int)indices[k]] += 1.0;
            double sum = MathUtil.PairwiseSum(row);
            for (int c = 0; c < size; c++)
                BitConverter.DoubleToInt64Bits(weights[k, c]).Should().Be(
                    BitConverter.DoubleToInt64Bits(row[c] / (sum == 0.0 ? 1.0 : sum)));
        }
    }
    /// <summary>A one-parameter search space on [0, 1].</summary>
    /// <returns>The space, a new instance per call.</returns>
    private static BaseDistribution[] Space() => new BaseDistribution[] { new FloatDistribution(0.0, 1.0) };

    /// <summary>The mixture weights an estimator over <paramref name="n" /> observations must hold.</summary>
    /// <param name="n">The number of observations.</param>
    /// <param name="priorWeight">The prior kernel's weight.</param>
    /// <returns>The fresh default weights, extended with the prior weight and normalized as the constructor does.</returns>
    private static double[] ExpectedWeights(int n, double priorWeight)
    {
        if (n == 0)
            return new[] { 1.0 };
        double[] fresh = TpeTrialSplit.DefaultWeights(n);
        var extended = new double[fresh.Length + 1];
        Array.Copy(fresh, extended, fresh.Length);
        extended[^1] = priorWeight;
        double sum = MathUtil.PairwiseSum(extended);
        for (int i = 0; i < extended.Length; i++)
            extended[i] /= sum;
        return extended;
    }

    /// <summary>Builds an estimator over <paramref name="n" /> observations with the default weights.</summary>
    /// <param name="n">The number of observations.</param>
    /// <returns>The estimator's mixture weights.</returns>
    private static double[] BuiltWeights(int n)
    {
        var values = new double[n + 1]; // The estimator fills the final slot with the prior.
        for (int i = 0; i < n; i++)
            values[i] = (i * 0.618033988749895) % 1.0;
        var parameters = new ParzenEstimatorParameters(1.0, true, false, TpeTrialSplit.DefaultWeights, false);
        var estimator = new ParzenEstimator(new[] { values }, Space(), parameters);
        return estimator.MixtureDistribution.Weights;
    }

    /// <summary>Sizes that hit and miss the two-entry reuse, below and above the 25-observation ramp, in any order.</summary>
    [TestMethod]
    public void DefaultWeights_ReusedAcrossSizes_EqualAFreshComputation_BitForBit()
    {
        int[] sizes = { 30, 30, 31, 3, 31, 3, 0, 900, 24, 25, 26, 900, 26, 900, 1, 1, 100, 99, 100, 99, 7 };
        foreach (int n in sizes)
        {
            double[] actual = BuiltWeights(n);
            double[] expected = ExpectedWeights(n, 1.0);
            actual.Length.Should().Be(expected.Length, $"n={n}");
            for (int i = 0; i < expected.Length; i++)
                BitConverter.DoubleToInt64Bits(actual[i]).Should().Be(BitConverter.DoubleToInt64Bits(expected[i]), $"n={n} weight {i}");
        }
    }

    /// <summary>Estimators built on several threads at once, with interleaved sizes, all get the right weights.</summary>
    [TestMethod]
    public void DefaultWeights_ReusedOnManyThreads_EqualAFreshComputation()
    {
        Parallel.For(0, 64, new ParallelOptions { MaxDegreeOfParallelism = 8 }, worker =>
        {
            for (int k = 0; k < 40; k++)
            {
                int n = 20 + (worker * 7 + k * 3) % 50;
                double[] actual = BuiltWeights(n);
                double[] expected = ExpectedWeights(n, 1.0);
                actual.Should().Equal(expected, $"worker {worker}, n={n}");
            }
        });
    }

    /// <summary>A weights function other than the default is called for every estimator and still validated.</summary>
    [TestMethod]
    public void CustomWeights_AreCalledAndValidatedEveryTime()
    {
        int calls = 0;
        double[] Custom(int n)
        {
            calls++;
            var w = new double[n];
            for (int i = 0; i < n; i++)
                w[i] = i + 1.0;
            return w;
        }

        var parameters = new ParzenEstimatorParameters(1.0, true, false, Custom, false);
        static double[][] Values() => new[] { new[] { 0.1, 0.5, 0.9, 0.0 } };
        _ = new ParzenEstimator(Values(), Space(), parameters);
        _ = new ParzenEstimator(Values(), Space(), parameters);
        calls.Should().Be(2);

        // A negative weight still reaches the guard: the reuse covers the default function alone.
        double[] Negative(int n)
        {
            var w = new double[n];
            for (int i = 0; i < n; i++)
                w[i] = 1.0;
            w[0] = -1.0;
            return w;
        }

        var negative = new ParzenEstimatorParameters(1.0, true, false, Negative, false);
        ((Action)(() => _ = new ParzenEstimator(Values(), Space(), negative))).Should().Throw<NumSharp.ValueError>();
    }
}
