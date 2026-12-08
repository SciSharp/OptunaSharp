using System;
using System.Collections.Generic;
using System.Numerics;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     The fast-math functions behind TPE's truncated-normal quantiles (2026-12-08 perf pass, opt-in through
///     <see cref="OptunaSharp.FastMath" />): AS241's quantiles in <see cref="TruncNorm.NdtriExp(ReadOnlySpan{double}, Span{double})" />,
///     <see cref="VectorMath.Log(Vector{double})" /> (their upper tail), and <see cref="Erf.FastErfcNonNegative(Vector{double})" />,
///     <see cref="Erf.FastErfSmall(Vector{double})" /> and <see cref="TruncNorm.FastLogNdtr(Vector{double})" /> (the Newton
///     solve below AS241's fitted range). Each must be accurate against the default function it stands in for, and
///     deterministic: every vector lane equal, bit for bit, to its scalar twin, so a fast-math study does not depend on the
///     vector width. The vector checks run where the hardware has vectors; the twins are checked everywhere.
/// </summary>
[TestClass]
public class FastNormalTests
{
    /// <summary>Distance between two finite doubles of the same sign, in units in the last place.</summary>
    /// <param name="a">The first value.</param>
    /// <param name="b">The second value.</param>
    /// <returns>How many representable doubles lie between them (0 when equal, including +0.0 and -0.0).</returns>
    private static long Ulps(double a, double b)
    {
        if (a == b)
            return 0;
        long ia = BitConverter.DoubleToInt64Bits(a), ib = BitConverter.DoubleToInt64Bits(b);
        return (ia < 0) != (ib < 0) ? long.MaxValue : Math.Abs(ia - ib);
    }

    /// <summary>
    ///     Runs <paramref name="vector" /> over <paramref name="inputs" /> a vector at a time (the last vector padded with the
    ///     first input) and requires every lane to equal <paramref name="scalar" /> of the same input, bit for bit.
    /// </summary>
    /// <param name="inputs">The arguments.</param>
    /// <param name="vector">The vector form.</param>
    /// <param name="scalar">Its scalar twin.</param>
    /// <param name="name">The function's name, for failure messages.</param>
    private static void LanesEqualTwin(
        IReadOnlyList<double> inputs, Func<Vector<double>, Vector<double>> vector, Func<double, double> scalar, string name)
    {
        if (!Vector.IsHardwareAccelerated)
            return;
        int width = Vector<double>.Count;
        var lanes = new double[width];
        for (int start = 0; start < inputs.Count; start += width)
        {
            for (int lane = 0; lane < width; lane++)
                lanes[lane] = inputs[start + lane < inputs.Count ? start + lane : 0];
            Vector<double> result = vector(new Vector<double>(lanes));
            for (int lane = 0; lane < width; lane++)
            {
                BitConverter.DoubleToInt64Bits(result[lane]).Should().Be(
                    BitConverter.DoubleToInt64Bits(scalar(lanes[lane])), $"{name}({lanes[lane]:R}) lane {lane}");
            }
        }
    }

    /// <summary>
    ///     A million positive arguments over every binade, subnormals included: the logarithm's scalar twin is never more
    ///     than one ulp from <see cref="Math.Log" />, fdlibm's bound; and vector lanes equal the twin.
    /// </summary>
    [TestMethod]
    public void Log_RandomPositiveArguments_AreWithinOneUlpOfMathLog_AndLanesEqualTwin()
    {
        var rng = new Random(20261208);
        var xs = new double[1_000_000];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (i % 3) switch
            {
                // Any binade, subnormals included.
                0 => BitConverter.Int64BitsToDouble(rng.NextInt64(1, 0x7FF0000000000000L)),
                // Near 1, where log is small and the two forms meet.
                1 => 1.0 + (rng.NextDouble() * 2 - 1) * Math.Pow(2, -rng.Next(1, 52)),
                // The probabilities TPE's normal CDF produces.
                _ => Math.Exp(-rng.NextDouble() * 200),
            };
        }
        for (int i = 0; i < xs.Length; i++)
            Ulps(VectorMath.Log(xs[i]), Math.Log(xs[i])).Should().BeLessThanOrEqualTo(1, $"x = {xs[i]:R}");
        LanesEqualTwin(xs, VectorMath.Log, VectorMath.Log, "Log");
    }

    /// <summary>
    ///     The special arguments follow fdlibm (-∞ at both zeros, NaN below zero, +∞ at +∞, the NaN itself, exactly 0 at 1),
    ///     and a vector holding one (which goes lane by lane through the twin) still equals the twin in every lane.
    /// </summary>
    [TestMethod]
    public void Log_SpecialArguments_FollowFdlibm()
    {
        double payloadNaN = BitConverter.Int64BitsToDouble(0x7FF8000000000ABC);
        VectorMath.Log(0.0).Should().Be(double.NegativeInfinity);
        VectorMath.Log(-0.0).Should().Be(double.NegativeInfinity);
        double.IsNaN(VectorMath.Log(-1.0)).Should().BeTrue();
        double.IsNaN(VectorMath.Log(double.NegativeInfinity)).Should().BeTrue();
        VectorMath.Log(double.PositiveInfinity).Should().Be(double.PositiveInfinity);
        BitConverter.DoubleToInt64Bits(VectorMath.Log(payloadNaN)).Should().Be(BitConverter.DoubleToInt64Bits(payloadNaN));
        BitConverter.DoubleToInt64Bits(VectorMath.Log(1.0)).Should().Be(0L, "log 1 is +0.0");
        Ulps(VectorMath.Log(double.Epsilon), Math.Log(double.Epsilon)).Should().BeLessThanOrEqualTo(1);
        Ulps(VectorMath.Log(double.MaxValue), Math.Log(double.MaxValue)).Should().BeLessThanOrEqualTo(1);
        double[] specials = { 0.0, -0.0, -1.0, double.NegativeInfinity, double.PositiveInfinity, payloadNaN, 1.0,
            double.Epsilon, 2.2250738585072014E-308, double.MaxValue, 0.5, 2.0, Math.E };
        LanesEqualTwin(specials, VectorMath.Log, VectorMath.Log, "Log");
    }

    /// <summary>
    ///     <see cref="Erf.FastErfcNonNegative(double)" /> over [0, 26] (every branch, every branch boundary and its two
    ///     neighbours): within a few ulps of <see cref="Erf.Erfc" />, and lanes equal the twin, for mixed-branch vectors too.
    /// </summary>
    [TestMethod]
    public void FastErfc_EveryBranch_IsAccurate_AndLanesEqualTwin()
    {
        var ts = new List<double> { 0.0, double.PositiveInfinity, 28.0, 30.0, 1e300 };
        foreach (double bound in new[] { 0.25, 0.84375, 1.25, 1.0 / 0.35, 6.0, 26.0 })
        {
            ts.Add(bound);
            ts.Add(Math.BitIncrement(bound));
            ts.Add(Math.BitDecrement(bound));
        }
        var rng = new Random(11);
        for (int i = 0; i < 200_000; i++)
            ts.Add(rng.NextDouble() * (i % 2 == 0 ? 3.0 : 26.0));
        foreach (double t in ts)
        {
            double fast = Erf.FastErfcNonNegative(t);
            if (t >= 28.0)
            {
                fast.Should().Be(0.0, $"erfc({t:R}) underflows");
                continue;
            }
            Ulps(fast, Erf.Erfc(t)).Should().BeLessThanOrEqualTo(4, $"erfc({t:R})");
        }
        LanesEqualTwin(ts, Erf.FastErfcNonNegative, Erf.FastErfcNonNegative, "FastErfcNonNegative");
    }

    /// <summary><see cref="Erf.FastErfSmall(double)" /> over (-0.84375, 0.84375): within two ulps of <see cref="Erf.Compute" />, lanes equal the twin.</summary>
    [TestMethod]
    public void FastErfSmall_IsAccurate_AndLanesEqualTwin()
    {
        var xs = new List<double> { 0.0, -0.0, 1e-300, -1e-300, 1e-10, Math.BitDecrement(0.84375), -Math.BitDecrement(0.84375) };
        var rng = new Random(13);
        for (int i = 0; i < 200_000; i++)
            xs.Add((rng.NextDouble() * 2 - 1) * 0.84374);
        foreach (double x in xs)
            Ulps(Math.Abs(Erf.FastErfSmall(x)), Math.Abs(Erf.Compute(x))).Should().BeLessThanOrEqualTo(2, $"erf({x:R})");
        LanesEqualTwin(xs, Erf.FastErfSmall, Erf.FastErfSmall, "FastErfSmall");
    }

    /// <summary>
    ///     <see cref="TruncNorm.FastLogNdtr(double)" /> over [-40, 40] (both tails, the middle, the series below -20, the
    ///     branch points): within 1e-14 relative plus two ulps of 1.0 of the default <see cref="TruncNorm.LogNdtrSingle" />,
    ///     and lanes equal the twin, vectors with a series lane or NaN included.
    /// </summary>
    [TestMethod]
    public void FastLogNdtr_IsAccurate_AndLanesEqualTwin()
    {
        var a = new List<double> { -20.0, Math.BitIncrement(-20.0), Math.BitDecrement(-20.0), 6.0, Math.BitIncrement(6.0),
            -1.0, 1.0, 0.0, -0.0, 40.0, -40.0, double.NaN, double.NegativeInfinity, double.PositiveInfinity };
        var rng = new Random(17);
        for (int i = 0; i < 200_000; i++)
            a.Add((i % 3) switch { 0 => (rng.NextDouble() * 2 - 1) * 8.0, 1 => -rng.NextDouble() * 40.0, _ => rng.NextDouble() * 40.0 });
        foreach (double v in a)
        {
            double fast = TruncNorm.FastLogNdtr(v);
            double exact = TruncNorm.LogNdtrSingle(v);
            if (double.IsNaN(exact))
            {
                double.IsNaN(fast).Should().BeTrue($"a = {v:R}");
                continue;
            }
            if (double.IsInfinity(exact))
            {
                fast.Should().Be(exact, $"a = {v:R}");
                continue;
            }
            // Relative 1e-14, plus two ulps of 1.0: between 3 and 6 both compute log(1 - 0.5·erfc), and a last-bit difference
            // in erfc can round 1 - 0.5·erfc to the neighbouring double, the same cancellation the default path has.
            Math.Abs(fast - exact).Should().BeLessThanOrEqualTo(1e-14 * Math.Abs(exact) + 2.3e-16, $"a = {v:R}");
        }
        LanesEqualTwin(a, TruncNorm.FastLogNdtr, TruncNorm.FastLogNdtr, "FastLogNdtr");
    }

    /// <summary>
    ///     With fast math on, TPE's quantile solve (<see cref="TruncNorm.NdtriExp(ReadOnlySpan{double}, Span{double})" />,
    ///     then AS241's closed forms, and Newton's method below their fitted range) lands within 1e-12 relative of the
    ///     default Newton solve, over every branch, the branch points and the deep tail; and an element in a vector and the
    ///     same element in the scalar tail of the same call get the same bits.
    /// </summary>
    [TestMethod]
    [DoNotParallelize]
    public void NdtriExp_FastMath_MatchesTheDefaultClosely_AndAVectorLaneEqualsTheTail()
    {
        bool before = OptunaSharp.FastMath.Enabled;
        try
        {
            var rng = new Random(19);
            // 17 elements: 16 in whole vectors of every width up to 16, the 17th in the scalar tail; it repeats element 0.
            for (int trial = 0; trial < 300; trial++)
            {
                var y = new double[17];
                for (int i = 0; i < 16; i++)
                {
                    y[i] = (i % 4) switch
                    {
                        0 => -rng.NextDouble() * 30.0,
                        1 => -rng.NextDouble() * 1.0,
                        2 => -rng.NextDouble() * 1e-3,
                        _ => Math.Log(rng.NextDouble()),
                    };
                }
                // Every few trials, the branch points and the deep tail below AS241's fitted range (solved by Newton's method).
                if (trial % 5 == 0)
                {
                    y[1] = -2.5902671654458267;
                    y[2] = -0.0779615414697118;
                    y[3] = -700.0 - rng.NextDouble() * 500.0;
                    y[5] = -690.0;
                    y[6] = Math.BitDecrement(-690.0);
                }
                y[16] = y[0];
                OptunaSharp.FastMath.Enabled = false;
                var exact = new double[17];
                TruncNorm.NdtriExp(y, exact);
                OptunaSharp.FastMath.Enabled = true;
                var fast = new double[17];
                TruncNorm.NdtriExp(y, fast);
                for (int i = 0; i < 17; i++)
                    Math.Abs(fast[i] - exact[i]).Should().BeLessThanOrEqualTo(1e-12 * Math.Max(1.0, Math.Abs(exact[i])), $"y = {y[i]:R}");
                BitConverter.DoubleToInt64Bits(fast[16]).Should().Be(BitConverter.DoubleToInt64Bits(fast[0]), $"y = {y[0]:R}");
            }
        }
        finally
        {
            OptunaSharp.FastMath.Enabled = before;
        }
    }
}
