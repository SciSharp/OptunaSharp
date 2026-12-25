using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

[TestClass]
public class RepeatedPpfTests
{
    private static void Check(int[] kernels, double[] q, double[] a, double[] b)
    {
        // Leave extra space inside the supplied span as well as a guard before it.
        var actual = Enumerable.Repeat(-1234.5, q.Length + 4).ToArray();
        var expected = (double[])actual.Clone();
        TruncNorm.Ppf(q, a, b).CopyTo(expected, 1);
        TruncNorm.Ppf(q, a, b, actual.AsSpan(1), kernels);
        for (int i = 0; i < actual.Length; i++)
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]),
                $"buffer index {i}, batch {kernels.Length}, elements {q.Length}");
    }

    [TestMethod]
    [DataRow(0)]
    [DataRow(1)]
    [DataRow(2)]
    [DataRow(24)]
    [DataRow(127)]
    [DataRow(128)]
    [DataRow(129)]
    public void Ppf_SparseUniqueAndRepeatedIdsKeepTheirDimensionAndDrawOrder(int batch)
    {
        int[] kernels = Enumerable.Range(0, batch).Select(i => 4096 - 17 * i).ToArray();
        int n = batch <= 1 ? batch : 3 * batch;
        var q = Enumerable.Range(0, n).Select(i => (i + 0.5) / n).ToArray();
        var a = new double[n];
        var b = new double[n];
        void CheckCurrentBatch()
        {
            for (int i = 0; i < n; i++)
            {
                int k = kernels[i % batch], d = i / batch;
                a[i] = k % 7 - 3.5 + d * 0.75;
                b[i] = a[i] + k / 2048.0;
            }
            Check(kernels, q, a, b);
        }

        CheckCurrentBatch();
        if (batch < 3) return;
        kernels[2] = kernels[^2] = kernels[1];
        kernels[batch / 2] = kernels[^1] = kernels[0];
        CheckCurrentBatch();
        Array.Fill(kernels, kernels[0]); // All lower bounds are negative.
        CheckCurrentBatch();
    }

    [TestMethod]
    public void Ppf_EmptyDrawsAndSignedZeroEndpointsKeepTheirBits()
    {
        int[] kernels = { 13, 0, 13, 5, 0, 5, 13 };
        Check(kernels, [], [], []);
        Check(kernels, [-0.0, 1, 0.25, 0, 0.75, 1, 1],
            [-0.0, -2, -0.0, +0.0, -2, +0.0, -0.0],
            [2, -0.0, 2, 3, -0.0, 3, 2]);
    }

    [TestMethod]
    [DataRow(-1, false)]
    [DataRow(0, false)]
    [DataRow(1, false)]
    [DataRow(-1, true)]
    [DataRow(0, true)]
    [DataRow(1, true)]
    public void Ppf_SignedZeroLowerBoundsCountAsCentral(int delta, bool repeat)
    {
        // Four central draws per dimension. Adjust a singleton in the first dimension.
        int[] kernels = repeat ? [31, 2, 31, 0, 31] : [31, 2, 19, 0, 7];
        int n = kernels.Length * (Erf.VectorizedThreshold / 4);
        var q = new double[n];
        var a = new double[n];
        var b = new double[n];
        for (int i = 0; i < n; i++)
        {
            int k = kernels[i % kernels.Length], d = i / kernels.Length;
            q[i] = (i + 0.5) / n;
            a[i] = k == 31 ? -0.0 : k == 2 ? 0.07 : -0.23;
            b[i] = 0.12 + d * 0.002;
        }
        if (delta < 0) a[3] = 0.07;
        if (delta > 0) a[1] = -0.23;
        Check(kernels, q, a, b);
    }
}
