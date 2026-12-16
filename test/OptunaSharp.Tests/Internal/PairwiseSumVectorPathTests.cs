using System;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     <see cref="MathUtil.PairwiseSum(double[], int, int)" /> runs NumPy's eight accumulators as two four-lane vectors when
///     the hardware has them (2026-12-07 perf pass). These tests compare it with NumPy's scalar statements written out here,
///     bit for bit, for every length up to well past the 128-element recursion threshold, several offsets, and values that
///     make the order visible (mixed magnitudes, both zeros, infinities and NaN). A NaN sum is compared as NaN: which NaN
///     an addition returns is the hardware's choice, not part of the order (see
///     <see cref="SpecialValues_MatchTheScalarStatements_BitForBit" />).
/// </summary>
[TestClass]
public class PairwiseSumVectorPathTests
{
    /// <summary>Every length from 0 to 520 at offsets 0 to 9, on mixed-magnitude values: the scalar statements' bits.</summary>
    [TestMethod]
    public void EveryLengthAndOffset_MatchesTheScalarStatements_BitForBit()
    {
        var rng = new Random(20261207);
        var values = new double[540];
        for (int i = 0; i < values.Length; i++)
            values[i] = (rng.NextDouble() - 0.5) * Math.Pow(10, rng.Next(-8, 9));

        for (int offset = 0; offset < 10; offset++)
            for (int n = 0; n + offset <= 530; n++)
                BitConverter.DoubleToInt64Bits(MathUtil.PairwiseSum(values, offset, n)).Should().Be(
                    BitConverter.DoubleToInt64Bits(ScalarPairwise(values, offset, n)), $"offset {offset}, n {n}");
    }

    /// <summary>
    ///     Special values travel through each lane exactly as through its scalar accumulator: the same bits, both zeros'
    ///     signs and overflow to an infinity included; a NaN sum is NaN on both sides.
    /// </summary>
    /// <remarks>
    ///     A NaN sum's bits are not compared. IEEE 754 leaves the payload (sign included) of an operation on NaNs to the
    ///     hardware, and the payload depends on operand order, which C# does not fix for a commutative addition: arm64 makes
    ///     <c>∞ + -∞</c> the positive default NaN <c>0x7FF8000000000000</c> while <see cref="double.NaN" /> is
    ///     <c>0xFFF8000000000000</c>, and its addition keeps the NaN of its first operand, so the sum's NaN followed the order
    ///     in which the JIT emitted each addition (the macOS arm64 runner, .NET 8, 2026-12-16: the vector path returned
    ///     <see cref="double.NaN" />'s bits, the statements here the default NaN). x64 gives every NaN here the bits
    ///     <c>0xFFF8000000000000</c>, so it never shows. NumPy's own sum makes no payload promise either.
    /// </remarks>
    [TestMethod]
    public void SpecialValues_MatchTheScalarStatements_BitForBit()
    {
        double[] pool = { -0.0, 0.0, double.PositiveInfinity, double.NegativeInfinity, double.NaN, 1e308, -1e308, 5e-324, 1.0 };
        var rng = new Random(7);
        for (int trial = 0; trial < 400; trial++)
        {
            int n = rng.Next(0, 300);
            var values = new double[n];
            for (int i = 0; i < n; i++)
                values[i] = pool[rng.Next(pool.Length)];
            double expected = ScalarPairwise(values, 0, n);
            double actual = MathUtil.PairwiseSum(values);
            if (double.IsNaN(expected))
                double.IsNaN(actual).Should().BeTrue($"trial {trial}, n {n}: the statements' sum is NaN");
            else
                BitConverter.DoubleToInt64Bits(actual).Should().Be(
                    BitConverter.DoubleToInt64Bits(expected), $"trial {trial}, n {n}");
        }
    }

    /// <summary>A slice that does not fit in the array throws the index error the scalar indexing throws, from any path.</summary>
    [TestMethod]
    public void SliceOutsideTheArray_Throws()
    {
        var values = new double[20];
        ((Action)(() => MathUtil.PairwiseSum(values, 15, 10))).Should().Throw<IndexOutOfRangeException>();
        ((Action)(() => MathUtil.PairwiseSum(values, -1, 9))).Should().Throw<IndexOutOfRangeException>();
        ((Action)(() => MathUtil.PairwiseSum(values, 18, 4))).Should().Throw<IndexOutOfRangeException>();
    }

    /// <summary>NumPy's <c>DOUBLE_pairwise_sum</c>, the scalar statements, written out as the reference.</summary>
    /// <param name="a">The values.</param>
    /// <param name="offset">The first element summed.</param>
    /// <param name="n">How many elements are summed.</param>
    /// <returns>The pairwise sum.</returns>
    private static double ScalarPairwise(double[] a, int offset, int n)
    {
        if (n < 8)
        {
            double res = 0.0;
            for (int i = 0; i < n; i++)
                res += a[offset + i];
            return res;
        }
        if (n <= 128)
        {
            double r0 = a[offset], r1 = a[offset + 1], r2 = a[offset + 2], r3 = a[offset + 3];
            double r4 = a[offset + 4], r5 = a[offset + 5], r6 = a[offset + 6], r7 = a[offset + 7];
            int i;
            for (i = 8; i < n - n % 8; i += 8)
            {
                r0 += a[offset + i];
                r1 += a[offset + i + 1];
                r2 += a[offset + i + 2];
                r3 += a[offset + i + 3];
                r4 += a[offset + i + 4];
                r5 += a[offset + i + 5];
                r6 += a[offset + i + 6];
                r7 += a[offset + i + 7];
            }
            double res = (r0 + r1 + (r2 + r3)) + (r4 + r5 + (r6 + r7));
            for (; i < n; i++)
                res += a[offset + i];
            return res;
        }
        int n2 = n / 2;
        n2 -= n2 % 8;
        return ScalarPairwise(a, offset, n2) + ScalarPairwise(a, offset + n2, n - n2);
    }
}
