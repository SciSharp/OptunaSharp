using System;
using System.Numerics;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     <see cref="VectorMath" />'s exponential, the engine of the opt-in <see cref="OptunaSharp.FastMath" /> (2026-12-08
///     perf pass): within one ulp of <see cref="Math.Exp" />, and deterministic, a vector lane, a span's tail element and the
///     scalar twin giving the same bits for the same input, so a fast-math study does not depend on the vector width.
/// </summary>
[TestClass]
public class VectorMathTests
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
    ///     A million inputs over the whole finite range (small, moderate, deep subnormal results, near overflow): never
    ///     more than one ulp from <see cref="Math.Exp" />, fdlibm's bound.
    /// </summary>
    [TestMethod]
    public void Exp_RandomInputs_AreWithinOneUlpOfMathExp()
    {
        var rng = new Random(20261208);
        var xs = new double[1_000_000];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (i % 4) switch
            {
                0 => (rng.NextDouble() * 2 - 1) * 1.0,
                1 => (rng.NextDouble() * 2 - 1) * 40.0,
                2 => -rng.NextDouble() * 745.1,
                _ => rng.NextDouble() * 709.7,
            };
        }
        var fast = new double[xs.Length];
        VectorMath.Exp(xs, fast);
        for (int i = 0; i < xs.Length; i++)
            Ulps(fast[i], Math.Exp(xs[i])).Should().BeLessThanOrEqualTo(1, $"x = {xs[i]:R}");
    }

    /// <summary>
    ///     Every lane of the vector form, every element of a span (whole vectors and the tail after them, at every length
    ///     up to 37 and several offsets) and the scalar twin agree bit for bit, special values included.
    /// </summary>
    [TestMethod]
    public void Exp_VectorLanesSpanTailsAndScalarTwin_AgreeBitForBit()
    {
        double[] specials =
        {
            0.0, -0.0, 1e-320, -1e-320, 1.0, -1.0, 0.34657359027997264, -0.34657359027997264, 709.782712893384,
            709.79, -708.4, -720.0, -745.13, -745.14, double.PositiveInfinity, double.NegativeInfinity, double.NaN,
            BitConverter.Int64BitsToDouble(unchecked((long)0xFFF4000000000001)), double.MaxValue, double.MinValue,
        };
        var rng = new Random(7);
        var pool = new double[200];
        for (int i = 0; i < pool.Length; i++)
            pool[i] = i < specials.Length ? specials[i] : (rng.NextDouble() * 2 - 1) * Math.Pow(10, rng.Next(-6, 4));

        for (int offset = 0; offset < 6; offset++)
            for (int n = 0; n <= 37; n++)
            {
                ReadOnlySpan<double> x = pool.AsSpan(offset * 17, n);
                var viaSpan = new double[n];
                VectorMath.Exp(x, viaSpan);
                for (int i = 0; i < n; i++)
                    BitConverter.DoubleToInt64Bits(viaSpan[i]).Should().Be(
                        BitConverter.DoubleToInt64Bits(VectorMath.Exp(x[i])), $"x = {x[i]:R}, n {n}, offset {offset}");
            }

        int lanes = Vector<double>.Count;
        var buffer = new double[lanes];
        foreach (double special in specials)
            for (int position = 0; position < lanes; position++)
            {
                for (int lane = 0; lane < lanes; lane++)
                    buffer[lane] = 0.5 - lane;
                buffer[position] = special;
                Vector<double> result = VectorMath.Exp(new Vector<double>(buffer));
                for (int lane = 0; lane < lanes; lane++)
                    BitConverter.DoubleToInt64Bits(result[lane]).Should().Be(
                        BitConverter.DoubleToInt64Bits(VectorMath.Exp(buffer[lane])), $"x = {buffer[lane]:R}, lane {lane}");
            }
    }

    /// <summary>The edges: exact 1 at zero, infinity above the overflow threshold, zero below the underflow threshold, NaN kept.</summary>
    [TestMethod]
    public void Exp_EdgeValues_FollowFdlibm()
    {
        VectorMath.Exp(0.0).Should().Be(1.0);
        VectorMath.Exp(-0.0).Should().Be(1.0);
        VectorMath.Exp(double.PositiveInfinity).Should().Be(double.PositiveInfinity);
        VectorMath.Exp(709.79).Should().Be(double.PositiveInfinity);
        VectorMath.Exp(double.NegativeInfinity).Should().Be(0.0);
        VectorMath.Exp(-745.14).Should().Be(0.0);
        VectorMath.Exp(-745.13).Should().Be(double.Epsilon);
        double.IsFinite(VectorMath.Exp(709.78)).Should().BeTrue();
        var nan = BitConverter.Int64BitsToDouble(0x7FF8000000000123);
        BitConverter.DoubleToInt64Bits(VectorMath.Exp(nan)).Should().Be(0x7FF8000000000123, "NaN returns the input itself");
    }

    /// <summary>A span shorter than its input is refused before anything is written.</summary>
    [TestMethod]
    public void Exp_ShortResult_Throws()
    {
        var act = () => VectorMath.Exp(new double[4], new double[3]);
        act.Should().Throw<ArgumentException>();
    }
}
