using System;
using System.Numerics;
using AwesomeAssertions;
using OptunaSharp.Gp;

namespace OptunaSharp.Tests.Gp;

/// <summary>
///     The GP regressors' vector Matérn 5/2 (2026-12-08 perf pass: square root, polynomial and products lane-wise, only
///     <c>Math.Exp</c> per lane) must give every lane the bits the scalar function gives that lane's distance, or seeded
///     GP studies would change. These tests compare the two forms bit for bit on random distances across the whole range
///     the kernel sees, on the special values (both zeros, the smallest subnormal, infinity, NaN), and with every lane
///     position holding each special value, for both copies of the regressor (the Optuna-parity stack and the model-based
///     samplers' fork). A NaN result must be NaN in both forms, whatever its sign and payload: when two NaN operands meet
///     in a product the processor returns one of them, and the JIT may order the operands differently in the two forms
///     (.NET 8 did, 2026-12-08), which IEEE 754 allows and no result depends on.
/// </summary>
[TestClass]
public class MaternVectorPathTests
{
    /// <summary>Random distances from 1e-12 to 1e3 (log-uniform), plus exact zeros: lane bits equal the scalar bits.</summary>
    [TestMethod]
    public void RandomDistances_VectorLanes_MatchTheScalarFunction_BitForBit()
    {
        var rng = new Random(20261208);
        int lanes = Vector<double>.Count;
        var buffer = new double[lanes];
        for (int trial = 0; trial < 20000; trial++)
        {
            for (int lane = 0; lane < lanes; lane++)
                buffer[lane] = rng.Next(16) == 0 ? 0.0 : Math.Pow(10, rng.NextDouble() * 15 - 12);
            AssertLanesMatch(buffer);
        }
    }

    /// <summary>
    ///     Each special value in each lane position, beside ordinary distances: the scalar bits, or NaN where the scalar
    ///     function gives NaN.
    /// </summary>
    [TestMethod]
    public void SpecialValues_InEveryLane_MatchTheScalarFunction_BitForBit()
    {
        double[] specials =
        {
            0.0, -0.0, double.Epsilon, 1e-300, 1e-17, 0.2, 1.0, 709.0, 1e300, double.MaxValue,
            double.PositiveInfinity, double.NaN, BitConverter.Int64BitsToDouble(0x7FF4000000000001), -1.0,
        };
        int lanes = Vector<double>.Count;
        var buffer = new double[lanes];
        foreach (double special in specials)
            for (int position = 0; position < lanes; position++)
            {
                for (int lane = 0; lane < lanes; lane++)
                    buffer[lane] = 0.25 * (lane + 1);
                buffer[position] = special;
                AssertLanesMatch(buffer);
            }
    }

    /// <summary>
    ///     Compares one vector of distances through the vector and scalar forms of both regressor copies, value and
    ///     derivative, by their IEEE bits; a NaN only by being NaN (see the class summary).
    /// </summary>
    /// <param name="distances">One distance per lane; exactly <see cref="Vector{T}.Count" /> values.</param>
    private static void AssertLanesMatch(double[] distances)
    {
        var t = new Vector<double>(distances);
        (Vector<double> value, Vector<double> deriv) = GPRegressor.Matern52(t);
        (Vector<double> forkValue, Vector<double> forkDeriv) =
            OptunaSharp.Samplers.ModelBased.Gp.GPRegressor.Matern52(t);
        for (int lane = 0; lane < distances.Length; lane++)
        {
            (double scalarValue, double scalarDeriv) = GPRegressor.Matern52(distances[lane]);
            string because = $"t = {distances[lane]:R} (bits {BitConverter.DoubleToInt64Bits(distances[lane]):X16}), lane {lane}";
            AssertSameBits(value[lane], scalarValue, because);
            AssertSameBits(deriv[lane], scalarDeriv, because);
            AssertSameBits(forkValue[lane], scalarValue, because);
            AssertSameBits(forkDeriv[lane], scalarDeriv, because);
        }
    }

    /// <summary>Asserts that a lane holds the scalar result's IEEE bits, or any NaN where the scalar result is NaN.</summary>
    /// <param name="lane">The vector form's result for one lane.</param>
    /// <param name="scalar">The scalar function's result for that lane's distance.</param>
    /// <param name="because">The distance and lane, for the failure message.</param>
    private static void AssertSameBits(double lane, double scalar, string because)
    {
        if (double.IsNaN(scalar))
        {
            // Which NaN a product of two NaNs returns depends on the operand order the JIT chose (class summary).
            double.IsNaN(lane).Should().BeTrue(because);
            return;
        }
        BitConverter.DoubleToInt64Bits(lane).Should().Be(BitConverter.DoubleToInt64Bits(scalar), because);
    }
}
