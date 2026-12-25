using System;
using System.Linq;
using System.Numerics;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>Check batched normal calculations against scalar and uncompressed inputs.</summary>
[TestClass]
public class TruncNormExactTests
{
    private static void AssertQuantileBits(double[] y)
    {
        var expected = new double[y.Length];
        TruncNorm.NdtriExpScalar(y, expected);
        AssertSameBits(expected, TruncNorm.NdtriExp(y));
    }

    private static void AssertSameBits(double[] expected, double[] actual)
    {
        Assert.AreEqual(expected.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]),
                $"element {i} of {actual.Length}");
    }

    [TestMethod]
    public void SmallErf_UsesScalarPolynomialBitsAcrossAllLanes()
    {
        var rng = new Random(13);
        double[] block = new double[Vector<double>.Count];
        for (int i = 0; i < 200_000; i += block.Length)
        {
            for (int j = 0; j < block.Length; j++)
                block[j] = (rng.Next(2) == 0 ? -1 : 1) * (Erf.TinyBound + rng.NextDouble() * 0.84374);
            if (i == 0)
            {
                block[0] = -Erf.TinyBound;
                block[1] = Math.BitDecrement(0.84375);
            }
            var result = Erf.ComputeSmallVector(new Vector<double>(block));
            for (int j = 0; j < block.Length; j++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(Erf.Compute(block[j])), BitConverter.DoubleToInt64Bits(result[j]));
        }
    }

    [TestMethod]
    public void ErfcNearOne_PreservesBothEndsOfThePolynomialRange()
    {
        var rng = new Random(23);
        var input = new double[Vector<double>.Count];
        for (int block = 0; block < 4096; block++)
        {
            for (int i = 0; i < input.Length; i++)
                input[i] = Math.Min(Math.BitDecrement(1.25), 0.84375 + rng.NextDouble() * (1.25 - 0.84375));
            if (block == 0)
            {
                input[0] = 0.84375;
                input[1] = Math.BitDecrement(1.25);
            }
            var actual = Erf.ErfcNearOne(new Vector<double>(input));
            for (int i = 0; i < input.Length; i++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(Erf.Erfc(input[i])), BitConverter.DoubleToInt64Bits(actual[i]));
        }
    }

    [TestMethod]
    public void Quantiles_KeepBatchConvergenceIncludingTailAndFlipBoundaries()
    {
        var rng = new Random(19);
        double[] boundaries = { -1.8, -0.18, -1e-2, -5.0, -690.0, -1000.0, Math.Log(0.5), -double.Epsilon,
            -3.2, -2.22, -2.1, -0.13, -0.115, -0.04, TruncNorm.LogNdtrSingle(-1), TruncNorm.LogNdtrSingle(1) };
        foreach (int n in new[] { 0, 1, 15, 16, 17, 23, 24, 63, 144, 961 })
        {
            for (int trial = 0; trial < 40; trial++)
            {
                var y = new double[n];
                for (int i = 0; i < n; i++)
                    y[i] = i % 5 == 0 ? -rng.NextDouble() * 1200 : Math.Log(rng.NextDouble());
                if (n >= 3)
                {
                    double p = boundaries[trial % boundaries.Length];
                    y[0] = p;
                    y[1] = Math.BitDecrement(p);
                    y[^1] = Math.BitIncrement(p);
                }
                AssertQuantileBits(y);
            }
        }
    }

    [TestMethod]
    public void Quantiles_MixedVectorsKeepTheLogCdfTailFormula()
    {
        // Include both sides of the log-CDF switch at -20. Vary the lane
        // where the ordinary CDF pass must hand off to the scalar loop.
        double edge = TruncNorm.LogNdtrSingle(-20.0);
        double[] tails =
        {
            TruncNorm.LogNdtrSingle(-19.9), Math.BitDecrement(edge), edge,
            Math.BitIncrement(edge), TruncNorm.LogNdtrSingle(-20.1), -1000.0
        };
        foreach (double tail in tails)
        for (int lane = 0; lane < Vector<double>.Count; lane++)
        {
            var y = Enumerable.Range(1, 65).Select(i => -0.05 * i).ToArray();
            for (int i = 32; i < y.Length; i++)
                y[i] = -4.0 - 0.01 * i;
            y[48 + lane] = tail;
            AssertQuantileBits(y);
        }
    }

    [TestMethod]
    public void Quantiles_NonfiniteInputDoesNotStopOtherElementsEarly()
    {
        var y = Enumerable.Range(1, 33).Select(i => -0.03 * i).ToArray();
        y[4] = double.NaN;
        y[12] = double.NegativeInfinity;
        y[14] = -0.0;
        y[16] = double.PositiveInfinity;
        AssertQuantileBits(y);
    }

    [TestMethod]
    [DataRow(1999)]
    [DataRow(2000)]
    [DataRow(2001)]
    public void Ppf_DeduplicatedKernelsKeepTheFullCentralCount(int central)
    {
        // Each dimension has one singleton followed by 24 identical bounds. The
        // compressed batch has only 200 entries even when 2,000 are central.
        int[] kernels = new int[25];
        kernels[0] = 1;
        var q = new double[2500];
        var a = new double[q.Length];
        var b = new double[q.Length];
        for (int i = 0; i < q.Length; i++)
        {
            q[i] = (i + 0.5) / q.Length;
            bool isCentral = i < 2000;
            if (i == 0 && central == 1999) isCentral = false;
            if (i == 2000 && central == 2001) isCentral = true;
            a[i] = isCentral ? -0.23 : 0.07;
            b[i] = 0.12 + i / 25 * 0.01;
        }
        var output = new double[q.Length];
        TruncNorm.Ppf(q, a, b, output, kernels);
        AssertSameBits(TruncNorm.Ppf(q, a, b), output);
    }

    [TestMethod]
    public void Ppf_DuplicateKernelsReuseOnlyTheirOwnBoundsInEachDimension()
    {
        var rng = new Random(123);
        foreach (int batch in new[] { 1, 17, 24, 128, 129 })
        foreach (int dimensions in new[] { 1, 5, 20, 100 })
        {
            var kernels = Enumerable.Range(0, batch).Select(_ => rng.Next(6)).ToArray();
            int n = batch * dimensions;
            var q = new double[n];
            var a = new double[n];
            var b = new double[n];
            for (int i = 0; i < n; i++)
            {
                int k = kernels[i % batch];
                a[i] = k - 2.5 - i / batch * 0.01;
                b[i] = a[i] + (k == 2 ? 0.0 : 3.2);
                q[i] = i % 61 == 0 ? 0.0 : i % 47 == 0 ? 1.0 : rng.NextDouble();
            }
            var output = new double[q.Length];
            TruncNorm.Ppf(q, a, b, output, kernels);
            AssertSameBits(TruncNorm.Ppf(q, a, b), output);
        }
    }
}
