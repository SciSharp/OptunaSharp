using System;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

[TestClass]
public class VectorMathTests
{
    [TestMethod]
    public void ScreeningBound_SumsInScalarOrderForEveryVectorWidth()
    {
        var rng = new Random(136);
        for (int n = 32; n <= 512; n++)
        {
            var row = new double[n];
            double max = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                row[i] = rng.NextDouble() - 0.5;
                max = Math.Max(max, row[i]);
            }
            double sum = 0;
            foreach (double value in row)
            {
                double term = Math.Max(0, 1 + (value - max) / 64);
                for (int power = 0; power < 6; power++) term *= term;
                sum += term;
            }
            double expected = max + Math.Log(Math.Max(1, sum * (1 - 1.0 / 65536)));
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected),
                BitConverter.DoubleToInt64Bits(VectorMath.LowerLogDensity(row, max)), $"length {n}");
        }
    }

    [TestMethod]
    public void ScreeningBound_NeverExceedsDefaultLogDensity()
    {
        var rng = new Random(7721);
        foreach (int n in new[] { 1, 3, 7, 8, 31, 32, 33, 127, 128, 129, 1001, 99991 })
        {
            var row = new double[n];
            var terms = new double[n];
            var scratch = new double[2 * n];
            for (int trial = 0; trial < 60; trial++)
            {
                double max = trial % 3 == 0 ? 0 : rng.NextDouble() * 2000 - 1000;
                double scale = Math.Pow(10, trial % 20 - 15);
                for (int i = 0; i < n; i++)
                    row[i] = i % 13 == 0 ? double.NegativeInfinity : max - rng.NextDouble() * scale;
                row[rng.Next(n)] = max;
                for (int i = 0; i < n; i++)
                    terms[i] = Math.Exp(row[i] - max);
                double expected = Math.Log(MathUtil.PairwiseSum(terms)) + max;
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected),
                    BitConverter.DoubleToInt64Bits(VectorMath.LogSumExp(row, max, scratch)));
                Assert.IsTrue(VectorMath.LowerLogDensity(row, max) <= expected, $"n={n}, trial={trial}");
            }
        }
    }

    [TestMethod]
    public void LogSumExp_UsesMathExpBitsIncludingSubnormalsAndVectorRemainders()
    {
        var rng = new Random(812);
        var inputs = new[] { -0.0, 0.0, -double.Epsilon, -64, -745.0, -745.1332191019411,
            Math.BitDecrement(-746.0), -746.0, double.NegativeInfinity };
        for (int n = 1; n <= 256; n++)
        {
            var row = new double[n];
            var scratch = new double[2 * n];
            for (int i = 0; i < n; i++)
                row[i] = i % 3 == 0 ? inputs[rng.Next(inputs.Length)] : -rng.NextDouble() * 800;
            row[n - 1] = 0.0;
            VectorMath.LogSumExp(row, 0, scratch);
            for (int i = 0; i < n; i++)
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(Math.Exp(row[i])),
                    BitConverter.DoubleToInt64Bits(scratch[n + i]));
        }
    }

    [TestMethod]
    public void LogSumExp_InfiniteAndNaNMaximaFollowDefaultSemantics()
    {
        var scratch = new double[8];
        foreach (double max in new[] { double.NegativeInfinity, double.PositiveInfinity, double.NaN })
        {
            var row = new[] { max, max, max, max };
            double value = VectorMath.LogSumExp(row, max, scratch);
            if (double.IsNegativeInfinity(max))
                Assert.AreEqual(double.NegativeInfinity, value);
            else
                Assert.IsTrue(double.IsNaN(value));
        }
    }

    [TestMethod]
    public void LogSumExp_ShortScratchFailsBeforeVectorStores()
    {
        var row = new double[99];
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => VectorMath.LogSumExp(row, 0.0, new double[197]));
    }
}
