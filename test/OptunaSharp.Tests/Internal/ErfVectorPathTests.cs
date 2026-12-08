using System;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     <see cref="Erf.ComputeArray(ReadOnlySpan{double}, Span{double})" />'s 2000+ element path runs whole vectors through a
///     vector form of Optuna's low-accuracy erf since the 2026-12-08 perf pass, and the elements after the last whole vector
///     through the scalar loop. These tests put the same argument in both places, a vector lane and the scalar tail, and
///     require the same bits: every branch, every branch boundary and its neighbours, both zeros, infinities and NaN.
/// </summary>
[TestClass]
public class ErfVectorPathTests
{
    /// <summary>
    ///     The low-accuracy erf of <paramref name="v" /> through a vector lane (element 0) and through the scalar loop (the
    ///     last element of a 2001-element array: 2001 is one past a multiple of every vector width).
    /// </summary>
    /// <param name="v">The argument.</param>
    /// <returns>The lane's result and the scalar loop's result.</returns>
    private static (double Lane, double Scalar) BothPaths(double v)
    {
        var x = new double[2001];
        Array.Fill(x, v);
        var result = new double[x.Length];
        Erf.ComputeArray(x, result);
        return (result[0], result[^1]);
    }

    /// <summary>Random arguments over every branch's range, both signs: the lane equals the scalar loop bit for bit.</summary>
    [TestMethod]
    public void RandomArguments_LaneMatchesScalarLoop_BitForBit()
    {
        var rng = new Random(20261208);
        var x = new double[2001 * 4 + 1];
        for (int i = 0; i < x.Length; i++)
            x[i] = (rng.NextDouble() * 2 - 1) * (i % 3 == 0 ? 8.0 : i % 3 == 1 ? 1.5 : 0.9);
        var vectorResult = new double[x.Length];
        Erf.ComputeArray(x, vectorResult);
        // The same arguments again, each alone in a scalar tail position, one by one (a sample of them, for speed).
        for (int i = 0; i < x.Length; i += 7)
        {
            (_, double scalar) = BothPaths(x[i]);
            BitConverter.DoubleToInt64Bits(vectorResult[i]).Should().Be(BitConverter.DoubleToInt64Bits(scalar), $"x = {x[i]:R}");
        }
    }

    /// <summary>Every branch boundary, its two neighbours, and the special values: the lane equals the scalar loop.</summary>
    [TestMethod]
    public void BoundariesAndSpecials_LaneMatchesScalarLoop_BitForBit()
    {
        double[] bounds = { 3.7252902984619140625E-09, 0.84375, 1.25, 1 / 0.35, 6.0, 1e-300, 1.0, 2.0, 5.999 };
        var values = new System.Collections.Generic.List<double>
        {
            0.0, -0.0, double.Epsilon, -double.Epsilon, double.PositiveInfinity, double.NegativeInfinity, double.NaN,
            BitConverter.Int64BitsToDouble(0x7FF8000000000ABC), double.MaxValue, double.MinValue,
        };
        foreach (double b in bounds)
            foreach (double sign in new[] { 1.0, -1.0 })
            {
                values.Add(sign * b);
                values.Add(sign * Math.BitIncrement(b));
                values.Add(sign * Math.BitDecrement(b));
            }
        foreach (double v in values)
        {
            (double lane, double scalar) = BothPaths(v);
            BitConverter.DoubleToInt64Bits(lane).Should().Be(BitConverter.DoubleToInt64Bits(scalar), $"x = {v:R}");
        }
    }

    /// <summary>A vector of mixed branches (each lane a different branch) matches the scalar loop lane by lane.</summary>
    [TestMethod]
    public void MixedBranchesInOneVector_EachLaneMatchesTheScalarLoop()
    {
        double[] mixed = { 1e-10, 0.5, 1.0, 2.0, 4.0, 7.0, -0.3, double.NaN };
        var x = new double[2001];
        for (int i = 0; i < 2000; i++)
            x[i] = mixed[i % mixed.Length];
        var result = new double[x.Length];
        Erf.ComputeArray(x, result);
        for (int i = 0; i < mixed.Length; i++)
        {
            (_, double scalar) = BothPaths(mixed[i]);
            BitConverter.DoubleToInt64Bits(result[i]).Should().Be(BitConverter.DoubleToInt64Bits(scalar), $"x = {mixed[i]:R}");
        }
    }
}
