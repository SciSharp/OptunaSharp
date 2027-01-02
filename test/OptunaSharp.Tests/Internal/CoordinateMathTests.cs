using System;
using OptunaSharp.Internal;
using OptunaSharp.Samplers.Janus;

namespace OptunaSharp.Tests.Internal;

[TestClass]
public class CoordinateMathTests
{
    private static void SameBits(double expected, double actual) =>
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    [TestMethod]
    public void CoordinateUpdates_PreserveRoundingAndRowBoundaries()
    {
        var rng = new Random(710);
        foreach (int n in new[] { 0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 127, 129 })
        {
            var rows = new double[3, n];
            var x = new double[n];
            var mean = new double[n];
            var sigma = new double[n];
            for (int j = 0; j < n; j++)
            {
                x[j] = j == 0 ? -0.0 : rng.NextDouble() - 0.5;
                mean[j] = j == 0 ? 0.0 : rng.NextDouble();
                sigma[j] = 0.01 + rng.NextDouble();
            }
            var row = VectorMath.Row(rows, 1);
            VectorMath.Standardize(x, mean, 0.31, row);
            for (int j = 0; j < n; j++) SameBits((x[j] - mean[j]) / 0.31, row[j]);
            VectorMath.Standardize(x, mean, sigma, row);
            for (int j = 0; j < n; j++) SameBits((x[j] - mean[j]) / sigma[j], row[j]);
            VectorMath.AddScaled(row, -1.7, x);
            VectorMath.Divide(row, 1.3, row);
            for (int j = 0; j < n; j++)
            {
                SameBits(((x[j] - mean[j]) / sigma[j] + -1.7 * x[j]) / 1.3, row[j]);
                SameBits(0, rows[0, j]);
                SameBits(0, rows[2, j]);
            }
        }
    }

    [TestMethod]
    public void BoundRepair_PreservesSignedZerosAndNaNPayloads()
    {
        double nan = BitConverter.Int64BitsToDouble(0x7ff8000000001234L);
        var row = new[] { -0.0, nan, -1.0, 2.0, double.NegativeInfinity, 0.5, 0.0, double.PositiveInfinity, -0.0, nan };
        var lower = new double[row.Length];
        var upper = new double[row.Length];
        Array.Fill(upper, 1.0);
        var original = (double[])row.Clone();
        VectorMath.ClampRows(new[] { row }, lower, upper);
        for (int j = 0; j < row.Length; j++)
        {
            double v = original[j];
            if (v < lower[j]) v = lower[j];
            if (v > upper[j]) v = upper[j];
            SameBits(v, row[j]);
        }
    }

    [TestMethod]
    public void JanusStandardization_PreservesRowOrderAndBothScaleRules()
    {
        const int n = 17, dim = 19;
        var x = new double[n, dim];
        var rng = new Random(248);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++)
                x[i, j] = (j % 5) switch { 0 => 2.0, 1 => i * 1e-14, _ => rng.NextDouble() - 0.5 };

        foreach (bool multi in new[] { false, true })
        {
            var (z, sd) = multi ? JanusMooMetric.Standardize(x) : JanusMetric.Standardize(x);
            for (int j = 0; j < dim; j++)
            {
                double mean = 0;
                for (int i = 0; i < n; i++) mean += x[i, j];
                mean /= n;
                double sum = 0;
                for (int i = 0; i < n; i++)
                {
                    double diff = x[i, j] - mean;
                    sum += diff * diff;
                }
                double scale = Math.Sqrt(sum / n);
                scale = multi ? (scale < 1e-12 ? 1.0 : scale) : scale + 1e-9;
                SameBits(scale, sd[j]);
                for (int i = 0; i < n; i++) SameBits((x[i, j] - mean) / scale, z[i, j]);
            }
        }
    }
}
