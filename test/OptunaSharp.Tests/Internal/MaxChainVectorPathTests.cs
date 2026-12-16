using System;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     <see cref="MathUtil.MaxFromNegativeInfinity" /> takes the TPE mixture's per-candidate maximum a vector at a time
///     (2026-12-08 perf pass); it must return the bits of the sequential <c>Math.Max</c> chain from <c>-∞</c> it replaces,
///     for every length, NaN (a NaN among ordinary values comes back with its payload) and signed zeros (the chain ranks
///     +0.0 above -0.0) included. Two NaNs meeting are the one case whose payload the chain itself does not fix (see
///     <see cref="TwoNaNs_GiveOneOfTheirPayloads" />).
/// </summary>
[TestClass]
public class MaxChainVectorPathTests
{
    /// <summary>The chain as the TPE mixture wrote it.</summary>
    /// <param name="values">The values.</param>
    /// <returns>The chain's result.</returns>
    private static double Chain(ReadOnlySpan<double> values)
    {
        double max = double.NegativeInfinity;
        foreach (double v in values)
            max = Math.Max(max, v);
        return max;
    }

    /// <summary>Random values at every length up to 70 and several offsets: the chain's bits.</summary>
    [TestMethod]
    public void RandomValues_EveryLength_MatchTheChain_BitForBit()
    {
        var rng = new Random(20261208);
        var pool = new double[200];
        for (int i = 0; i < pool.Length; i++)
            pool[i] = (rng.NextDouble() - 0.7) * Math.Pow(10, rng.Next(-5, 6));
        for (int offset = 0; offset < 8; offset++)
            for (int n = 0; n <= 70; n++)
            {
                ReadOnlySpan<double> values = pool.AsSpan(offset * 13, n);
                BitConverter.DoubleToInt64Bits(MathUtil.MaxFromNegativeInfinity(values)).Should().Be(
                    BitConverter.DoubleToInt64Bits(Chain(values)), $"n {n}, offset {offset}");
            }
    }

    /// <summary>
    ///     Special values dropped into every position of vectors full of ordinary ones: NaN with payloads, both zeros as
    ///     the maximum, infinities, and all-negative-infinity rows.
    /// </summary>
    [TestMethod]
    public void SpecialValues_InEveryPosition_MatchTheChain_BitForBit()
    {
        double[] specials =
        {
            double.NaN, BitConverter.Int64BitsToDouble(0x7FF8000000000ABC), BitConverter.Int64BitsToDouble(unchecked((long)0xFFF8000000000DEF)),
            0.0, -0.0, double.PositiveInfinity, double.NegativeInfinity, double.MaxValue, double.Epsilon, -double.Epsilon,
        };
        double[] fills = { -3.5, -0.0, 0.0, double.NegativeInfinity, 2.0 };
        foreach (double fill in fills)
            foreach (double special in specials)
                foreach (int n in new[] { 8, 9, 16, 21, 33 })
                    for (int position = 0; position < n; position++)
                    {
                        var values = new double[n];
                        Array.Fill(values, fill);
                        values[position] = special;
                        BitConverter.DoubleToInt64Bits(MathUtil.MaxFromNegativeInfinity(values)).Should().Be(
                            BitConverter.DoubleToInt64Bits(Chain(values)),
                            $"fill {fill:R}, special {special:R}, n {n}, position {position}");
                    }
    }

    /// <summary>
    ///     Two NaNs with different payloads in a row long enough for the vector path: the answer is a NaN carrying one of
    ///     the two payloads, never an ordinary value or a NaN made up along the way.
    /// </summary>
    /// <remarks>
    ///     The test used to require the first payload. Which of two NaNs <see cref="Math.Max(double, double)" /> keeps
    ///     depends on how the JIT compiled it for the CPU: the owner's i9 kept the first, GitHub's Windows and Ubuntu runners
    ///     kept the second (PR #7's CI, 2026-12-08, net10.0), so the old assertion was red on CI only. The method runs the
    ///     chain itself on any NaN, so it inherits the process's choice; payloads are not part of "bit-identical" here.
    /// </remarks>
    [TestMethod]
    public void TwoNaNs_GiveOneOfTheirPayloads()
    {
        const long first = 0x7FF8000000000002;
        const long second = 0x7FF8000000000001;
        var values = new double[40];
        Array.Fill(values, 1.0);
        values[5] = BitConverter.Int64BitsToDouble(first);
        values[30] = BitConverter.Int64BitsToDouble(second);
        BitConverter.DoubleToInt64Bits(MathUtil.MaxFromNegativeInfinity(values)).Should().BeOneOf(first, second);
    }
}
