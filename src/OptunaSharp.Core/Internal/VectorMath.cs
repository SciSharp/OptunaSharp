using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace OptunaSharp.Internal;

/// <summary>Numerical operations that preserve the scalar order of floating-point arithmetic.</summary>
internal static class VectorMath
{
    // Rectangular CLR arrays are contiguous in their last dimension. Limit the
    // view to a single checked row, including the zero-column case.
    internal static Span<double> Row(double[,] matrix, int row)
    {
        int columns = matrix.GetLength(1);
        return columns == 0 ? Span<double>.Empty : MemoryMarshal.CreateSpan(ref matrix[row, 0], columns);
    }

    internal static void Divide(ReadOnlySpan<double> x, double divisor, Span<double> result)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= 8)
        {
            var scale = new Vector<double>(divisor);
            var inputs = MemoryMarshal.Cast<double, Vector<double>>(x);
            var outputs = MemoryMarshal.Cast<double, Vector<double>>(result);
            for (int v = 0; v < inputs.Length; v++)
                outputs[v] = inputs[v] / scale;
            i = inputs.Length * Vector<double>.Count;
        }
        for (; i < x.Length; i++) result[i] = x[i] / divisor;
    }

    // Match two successive strict comparisons. Min/Max can replace a signed
    // zero or a NaN even when neither bound should change the coordinate.
    internal static void ClampRows(double[][] rows, double[] lower, double[] upper)
    {
        foreach (var row in rows)
        {
            int j = 0;
            if (Vector.IsHardwareAccelerated)
            {
                for (; j <= lower.Length - Vector<double>.Count; j += Vector<double>.Count)
                {
                    var value = new Vector<double>(row, j);
                    var lo = new Vector<double>(lower, j);
                    var hi = new Vector<double>(upper, j);
                    value = Vector.ConditionalSelect(Vector.LessThan(value, lo), lo, value);
                    Vector.ConditionalSelect(Vector.GreaterThan(value, hi), hi, value).CopyTo(row, j);
                }
            }
            for (; j < lower.Length; j++)
            {
                if (row[j] < lower[j]) row[j] = lower[j];
                if (row[j] > upper[j]) row[j] = upper[j];
            }
        }
    }

    // Keep the division in the same position as in the scalar sampling code.
    // A precomputed reciprocal changes the rounding of some coordinates.
    internal static void Standardize(ReadOnlySpan<double> x, ReadOnlySpan<double> mean,
        double sigma, Span<double> result)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && result.Length >= 8)
        {
            var scale = new Vector<double>(sigma);
            var inputs = MemoryMarshal.Cast<double, Vector<double>>(x);
            var means = MemoryMarshal.Cast<double, Vector<double>>(mean);
            var outputs = MemoryMarshal.Cast<double, Vector<double>>(result);
            for (int v = 0; v < outputs.Length; v++)
                outputs[v] = (inputs[v] - means[v]) / scale;
            i = outputs.Length * Vector<double>.Count;
        }
        for (; i < result.Length; i++) result[i] = (x[i] - mean[i]) / sigma;
    }

    internal static void Standardize(ReadOnlySpan<double> x, ReadOnlySpan<double> mean,
        ReadOnlySpan<double> sigma, Span<double> result)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && result.Length >= 12)
        {
            var inputs = MemoryMarshal.Cast<double, Vector<double>>(x);
            var means = MemoryMarshal.Cast<double, Vector<double>>(mean);
            var outputs = MemoryMarshal.Cast<double, Vector<double>>(result);
            var scales = MemoryMarshal.Cast<double, Vector<double>>(sigma);
            for (int v = 0; v < outputs.Length; v++)
                outputs[v] = (inputs[v] - means[v]) / scales[v];
            i = outputs.Length * Vector<double>.Count;
        }
        for (; i < result.Length; i++) result[i] = (x[i] - mean[i]) / sigma[i];
    }

    // A lane always belongs to one coordinate. Callers visit the population in
    // the original order and each product rounds before the addition.
    internal static void AddScaled(Span<double> result, double weight, ReadOnlySpan<double> x)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && result.Length >= 12)
        {
            var scale = new Vector<double>(weight);
            var target = MemoryMarshal.Cast<double, Vector<double>>(result);
            var values = MemoryMarshal.Cast<double, Vector<double>>(x);
            for (int v = 0; v < target.Length; v++)
                target[v] += scale * values[v];
            i = target.Length * Vector<double>.Count;
        }
        for (; i < result.Length; i++) result[i] += weight * x[i];
    }

    // The .NET 8 x64 JIT needs a call boundary to extract all four lanes
    // before the native Math.Exp calls. Inlining is faster on .NET 10.
#if NET10_0_OR_GREATER
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
#else
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
#endif
    internal static Vector<double> ExpFour(double a, double b, double c, double d)
        => Vector256.Create(Math.Exp(a), Math.Exp(b), Math.Exp(c), Math.Exp(d)).AsVector();

    // Preserve scalar negation and Math.Exp, including signed zero and NaNs.
    // Fixed lane indices avoid repeated spills when extracting each value.
    internal static Vector<double> ExpOfNegatedLanes(Vector<double> u)
    {
        if (Vector256.IsHardwareAccelerated && Vector<double>.Count == 4)
            return ExpFour(-u[0], -u[1], -u[2], -u[3]);
        if (Vector128.IsHardwareAccelerated && Vector<double>.Count == 2)
            return Vector128.Create(Math.Exp(-u[0]), Math.Exp(-u[1])).AsVector();
        Span<double> result = stackalloc double[Vector<double>.Count];
        for (int i = 0; i < result.Length; i++) result[i] = Math.Exp(-u[i]);
        return new Vector<double>(result);
    }

    // Below -746, Math.Exp is +0 even when subnormals are supported.
    internal const double ExpIsZeroBelow = -746.0;

    /// <summary>
    ///     A lower bound on the log density for a nonempty row with a finite maximum.
    ///     Used only to rule out candidates. Every potential winner gets the full
    ///     <see cref="LogSumExp"/> in the default summation order.
    /// </summary>
    /// <remarks>
    ///     For z = value - max ≤ 0, max(0, 1 + z/64)^64 ≤ exp(z) by 1 + t ≤ exp(t).
    ///     Six squarings give a cheap lower bound. The maximum contributes exactly 1.
    ///     Subtract 2^-16 of the sum before the log for rounding slack. Even adding
    ///     int.MaxValue nonnegative terms sequentially has relative error below 2^-21
    ///     in binary64. The 64 factors, the reference pairwise sum and libm rounding
    ///     are small by comparison. Underflowed terms are negligible next to 1.
    /// </remarks>
    internal static double LowerLogDensity(ReadOnlySpan<double> row, double max)
    {
        int k = 0;
        double sum = 0.0;
        if (Vector.IsHardwareAccelerated)
        {
            var shift = new Vector<double>(max);
            for (; k <= row.Length - Vector<double>.Count; k += Vector<double>.Count)
            {
                var x = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(row), (nuint)k) - shift;
                x = Vector.Max(Vector<double>.Zero, Vector<double>.One + x * (1.0 / 64));
                x *= x;
                x *= x;
                x *= x;
                x *= x;
                x *= x;
                // A horizontal vector sum groups terms by lane, so the bound
                // can depend on vector width. Fold the powers in input order.
                var terms = x * x;
                if (Vector<double>.Count == 4)
                    sum = (((sum + terms[0]) + terms[1]) + terms[2]) + terms[3];
                else
                    for (int lane = 0; lane < Vector<double>.Count; lane++)
                        sum += terms[lane];
            }
        }
        for (; k < row.Length; k++)
        {
            double x = Math.Max(0.0, 1 + (row[k] - max) * (1.0 / 64));
            x *= x;
            x *= x;
            x *= x;
            x *= x;
            x *= x;
            sum += x * x;
        }
        return max + Math.Log(Math.Max(1, sum * (1.0 - 1.0 / 65536)));
    }

    /// <summary>
    ///     The reference log-sum-exp. Subtract the maximum before calling Math.Exp.
    ///     Underflowed terms still occupy their original positions in the sum.
    ///     Scratch holds at least two rows. The first held the log weights.
    /// </summary>
    internal static double LogSumExp(ReadOnlySpan<double> row, double max, double[] scratch)
    {
        if (double.IsNegativeInfinity(max))
            max = 0.0;
        int n = row.Length;
        var terms = scratch.AsSpan(n, n);
        for (int k = 0; k < n; k++)
        {
            double z = row[k] - max;
            terms[k] = z < ExpIsZeroBelow ? 0.0 : Math.Exp(z);
        }
        return Math.Log(MathUtil.PairwiseSum(scratch, n, n)) + max;
    }
}
