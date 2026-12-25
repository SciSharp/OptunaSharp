using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Utilities;

namespace OptunaSharp.Internal;

/// <summary>Floating-point and reduction helpers preserving the numerical conventions expected by the Optuna port.</summary>
internal static class MathUtil
{
    /// <summary>Rank a population by score, breaking ties in original trial order.</summary>
    /// <param name="solutions">Candidate vectors and scores in original trial order.</param>
    /// <param name="order">
    ///     Destination for sorted score and index pairs. Its length selects the population prefix to rank.
    /// </param>
    /// <param name="nanLast">
    ///     True to treat NaN as positive infinity before sorting. Otherwise the original scores are compared.
    /// </param>
    internal static void OrderByFitness(IReadOnlyList<(double[] X, double Value)> solutions,
        Span<(double Value, int Index)> order, bool nanLast = false)
    {
        // Tuple comparison uses Double.CompareTo, as OrderBy did. NES maps NaN
        // to +infinity before ranking. CMA retains the original score bits.
        for (int i = 0; i < order.Length; i++)
        {
            double value = solutions[i].Value;
            order[i] = (nanLast && double.IsNaN(value) ? double.PositiveInfinity : value, i);
        }
        order.Sort();
    }
    /// <summary>
    ///     Python <c>f"{x:.3g}"</c> — 3 significant figures, C-style <c>%g</c>. .NET's <c>"G3"</c>
    ///     reproduces C <c>%g</c> exactly (same fixed/scientific threshold, same rounding, same
    ///     trailing-zero stripping, min-2-digit exponent) except for the uppercase <c>E</c>, so
    ///     lowercasing it makes the two byte-identical (verified against CPython's <c>format</c>).
    /// </summary>
    /// <param name="x">The scalar argument.</param>
    /// <returns>The invariant three-significant-figure representation with a lowercase exponent marker.</returns>
    internal static string FormatG3(double x)
        => x.ToString("G3", CultureInfo.InvariantCulture).Replace("E", "e");

    /// <summary>C99 / NumPy <c>nextafter(x, y)</c>: the next representable double after <paramref name="x" /> toward <paramref name="y" />.</summary>
    /// <param name="x">The starting floating-point value.</param>
    /// <param name="y">The value defining the direction in which to take one representable step.</param>
    /// <returns>The adjacent representable double toward the second value, or that value when equal.</returns>
    internal static double NextAfter(double x, double y)
    {
        if (double.IsNaN(x) || double.IsNaN(y))
            return x + y;
        if (x == y)
            return y;
        return y > x ? Math.BitIncrement(x) : Math.BitDecrement(x);
    }

    /// <summary>
    ///     NumPy's <c>np.isclose(a, b, rtol, atol, equal_nan)</c> for two Python floats, in NumPy's own statements:
    ///     <c>(|a - b| &lt;= atol + rtol * |b|) &amp; isfinite(b) | (a == b)</c>, plus "both NaN" when
    ///     <paramref name="equalNan" /> is set. Use it wherever Optuna calls <c>np.isclose</c> on scalars in a loop.
    /// </summary>
    /// <param name="a">The value tested (NumPy's <c>a</c>).</param>
    /// <param name="b">The reference value the relative tolerance scales with (NumPy's <c>b</c>; the test is not symmetric).</param>
    /// <param name="rtol">The relative tolerance; NumPy's default is <c>1e-5</c>.</param>
    /// <param name="atol">The absolute tolerance; NumPy's default is <c>1e-8</c>.</param>
    /// <param name="equalNan">Whether two NaNs compare as close.</param>
    /// <returns>
    ///     Whether <paramref name="a" /> is within tolerance of <paramref name="b" />. Two equal infinities are close
    ///     (<c>a == b</c>); a finite value is never close to an infinity, and two different infinities are not close.
    /// </returns>
    /// <remarks>
    ///     The <c>isfinite(b)</c> and <c>a == b</c> terms are what a bare <c>|a - b| &lt;= atol + rtol * |b|</c> misses:
    ///     with <c>b = inf</c> that inequality holds for every finite <c>a</c> (<c>inf &lt;= inf</c>), and with
    ///     <c>a = b = inf</c> it fails (<c>inf - inf</c> is NaN). NumSharp's <c>np.isclose</c> computes the same answers
    ///     (the unit tests compare the two on the edge cases), but a scalar call through it costs about 9 µs (two 0-d
    ///     arrays and a result) against a few nanoseconds here, and callers such as <c>Study.ShouldSkipEnqueue</c> compare
    ///     every parameter of every trial.
    /// </remarks>
    internal static bool IsClose(double a, double b, double rtol = 1e-5, double atol = 1e-8, bool equalNan = false)
    {
        // numpy.isclose: less_equal(abs(x - y), atol + rtol * abs(y)) & isfinite(y) | (x == y); the comparisons are false
        // for a NaN operand, as NumPy's are under errstate(invalid='ignore').
        bool close = Math.Abs(a - b) <= atol + rtol * Math.Abs(b) && double.IsFinite(b) || a == b;
        // if equal_nan: result |= isnan(x) & isnan(y)
        if (equalNan && double.IsNaN(a) && double.IsNaN(b))
            close = true;
        return close;
    }

    /// <summary>
    ///     NumPy <c>np.clip(value, low, high)</c> where the bounds are scalars — NumPy's CONST loop
    ///     (<c>_npy_clip_const_minmax_</c>): <c>value</c> is kept unless it lies strictly outside, so a tie keeps the
    ///     value's own zero sign. Use it where Optuna clips a scalar, a 0-d value, or an array against scalar bounds.
    /// </summary>
    /// <param name="value">The value to clip; a NaN stays NaN.</param>
    /// <param name="low">The lower bound; a NaN lower bound is the result.</param>
    /// <param name="high">The upper bound; a NaN upper bound is the result when <paramref name="low" /> is not NaN.</param>
    /// <returns>
    ///     <paramref name="low" /> when the value is below it, <paramref name="high" /> when above it, else the value
    ///     itself (<c>np.clip(-0.0, 0.0, 1.0)</c> is <c>-0.0</c>); the NaN bound when a bound is NaN.
    /// </returns>
    /// <remarks>
    ///     <para>
    ///         NumPy picks the loop per inner-loop call: with both bound strides 0 (scalar or 0-d bounds, a scalar value,
    ///         or a column against one-element bounds) it runs <c>x &lt; lo ? lo : x; x &gt; hi ? hi : x</c>, after
    ///         filling the call with a NaN bound when there is one; otherwise <see cref="ClipGeneral" />. The former
    ///         <c>Math.Min(Math.Max(x, low), high)</c> orders <c>-0.0</c> below <c>+0.0</c>, so a tie at a zero bound
    ///         took the other zero (QA-30: a stepped float with upper bound <c>-0.0</c> stored <c>-0.0</c> for its top
    ///         grid point where Optuna stores <c>0.0</c>).
    ///     </para>
    ///     <para>
    ///         NumSharp's <c>np.clip</c> makes the same decision (its port of NumPy's const-loop test) and gives the same
    ///         answers (the unit tests compare them); this scalar form avoids a NumSharp call per sampled value.
    ///     </para>
    /// </remarks>
    internal static double Clip(double value, double low, double high)
    {
        // "min_val and/or max_val are nans": the call is filled with the NaN bound, the lower one first.
        if (double.IsNaN(low))
            return low;
        if (double.IsNaN(high))
            return high;
        // The comparisons are false for a NaN value, which therefore passes through.
        if (value < low)
            value = low;
        if (value > high)
            value = high;
        return value;
    }

    /// <summary>
    ///     NumPy <c>np.clip</c>'s GENERAL loop for one element, <c>_NPY_MIN(_NPY_MAX(x, lo), hi)</c>: what an
    ///     inner-loop call with array bounds (a nonzero bound stride) computes. A tie takes the bound.
    /// </summary>
    /// <param name="value">The value to clip; a NaN stays NaN.</param>
    /// <param name="low">The lower bound for this element.</param>
    /// <param name="high">The upper bound for this element.</param>
    /// <returns>
    ///     <c>max = isnan(x) ? x : (x &gt; lo ? x : lo)</c>, then <c>isnan(max) ? max : (max &lt; hi ? max : hi)</c>: a value
    ///     equal to a bound comes back as the bound (<c>-0.0</c> against a <c>+0.0</c> bound is <c>+0.0</c>), and a NaN
    ///     bound is the result unless the value is NaN.
    /// </returns>
    /// <remarks>
    ///     TPE's discrete rounding, <c>np.clip(..., low_d, high_d)</c> over an (n, k) block with per-column bounds, runs
    ///     this loop when k &gt;= 2 (the inner loop walks the k columns, so the bounds have a stride); with one discrete
    ///     column the bounds broadcast with stride 0 and NumPy runs <see cref="Clip" />'s const loop instead (measured on
    ///     NumPy 2.4.2, 2026-11-11). NumSharp's <c>np.clip</c> agrees on both layouts.
    /// </remarks>
    internal static double ClipGeneral(double value, double low, double high)
    {
        // clip.cpp: _NPY_MAX(a, b) = npy_isnan(a) ? a : PyArray_MAX(a, b), PyArray_MAX(a, b) = a > b ? a : b.
        double max = double.IsNaN(value) ? value : (value > low ? value : low);
        // _NPY_MIN(a, b) = npy_isnan(a) ? a : PyArray_MIN(a, b), PyArray_MIN(a, b) = a < b ? a : b.
        return double.IsNaN(max) ? max : (max < high ? max : high);
    }

    /// <summary>
    ///     NumPy's float64 <c>np.log1p(x)</c> for one value, bit for bit and without allocating: it runs NumSharp's public
    ///     model of the UCRT routine NumPy calls (<see cref="NDLog1pExpm1Math.Log1p(double)" />), so a scalar call costs a
    ///     few flops, never a 0-d <c>NDArray</c> left to the finalizer.
    /// </summary>
    /// <param name="x">The argument; any double, including NaN and the infinities.</param>
    /// <returns>
    ///     <c>log(1 + x)</c>, accurate near zero: <c>x</c> itself when <c>1 + x</c> rounds to 1, <c>-inf</c> at
    ///     <c>x == -1</c>, the positive quiet NaN below <c>-1</c> (as the UCRT returns it), <c>+inf</c> at <c>+inf</c>,
    ///     and a NaN argument passed through with its payload.
    /// </returns>
    /// <remarks>
    ///     <para>
    ///         The model is Goldberg's correction over the UCRT's own <c>log</c>,
    ///         <c>u = 1 + x; log(u) - ((u - 1) - x) / u</c>, the form this helper used to inline. Measured against NumPy
    ///         2.4.2 on Windows (2026-11-11, 600,000 seeded inputs over (-1, 1), tiny magnitudes and [1, 1e6]): 100%
    ///         bit-identical, as was the former inline copy, so the switch to NumSharp changed no finite result.
    ///     </para>
    ///     <para>
    ///         The only observable difference from the former copy is a NaN's bits: a NaN argument now keeps its payload
    ///         instead of becoming <see cref="double.NaN" />, and <c>x &lt; -1</c> yields the positive quiet NaN where
    ///         <see cref="Math.Log(double)" /> of a negative number returned the negative one. Both are NaN to every
    ///         comparison; only code hashing raw bits could tell them apart.
    ///     </para>
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Log1p(double x) => NDLog1pExpm1Math.Log1p(x);

    /// <summary>
    ///     NumPy's float64 <c>np.expm1(x)</c> for one value, without allocating, through NumSharp's public model of the
    ///     UCRT routine NumPy calls (<see cref="NDLog1pExpm1Math.Expm1(double)" />): NumPy's exact bits outside
    ///     <c>[-ln 2, ln 1.5]</c>, within 2 ulp of them inside that band. Prefer it over any hand-written formula; none
    ///     reproduces the UCRT inside the band.
    /// </summary>
    /// <param name="x">The argument; any double, including NaN and the infinities.</param>
    /// <returns>
    ///     <c>exp(x) - 1</c>, accurate near zero: <c>-1</c> once <c>exp(x)</c> underflows (and for <c>-inf</c>),
    ///     <c>+inf</c> on overflow, a zero's sign kept, and a NaN argument passed through with its payload.
    /// </returns>
    /// <remarks>
    ///     <para>
    ///         <b>Why NumSharp's model and not Kahan's formula.</b> Outside the band the UCRT returns exactly
    ///         <c>exp(x) - 1</c>, which the model reproduces. Inside it the UCRT evaluates an undocumented polynomial
    ///         that is not correctly rounded and that no public formula reproduces, so the model runs Sun's
    ///         <c>s_expm1.c</c>, the closest known. This helper used to compute Kahan's <c>(u - 1) * x / log(u)</c>
    ///         with <c>u = exp(x)</c>, documented as bit-identical to NumPy; measured on 2026-11-11 against NumPy 2.4.2
    ///         on Windows (200,000 seeded inputs per range), it was not:
    ///     </para>
    ///     <list type="bullet">
    ///         <item><description>outside the band: Kahan 82.0% equal (worst 2 ulp); the model 100%;</description></item>
    ///         <item><description><c>(-0.01, 0]</c>, <see cref="TruncNorm.NdtriExp(double[])" />'s flip branch: Kahan 62.4% (worst 3 ulp); the model 69.6% (worst 2);</description></item>
    ///         <item><description><c>[0.01, 5]</c>, its initial-guess branch: Kahan 84.3% (worst 3 ulp); the model 96.7% (worst 2);</description></item>
    ///         <item><description>the whole band: Kahan 50.9% (worst 4 ulp); the model 58.2% (worst 3).</description></item>
    ///     </list>
    ///     <para>
    ///         <b>Consequence.</b> The switch moves TPE's truncated-normal quantiles (<see cref="TruncNorm.NdtriExp(double[])" />
    ///         seeds its Newton iteration with this value) closer to NumPy's; it also changes their last bits relative
    ///         to OptunaSharp builds before the switch, so a seeded TPE study can differ from an earlier release in the
    ///         low bits. TPE's live parity was already erf-tolerance parity (the documented <see cref="Erf" /> class), and
    ///         the residual in-band difference stays within that class.
    ///     </para>
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Expm1(double x) => NDLog1pExpm1Math.Expm1(x);

    /// <summary>
    ///     NumPy's float64 <c>np.logaddexp(a, b) = log(exp(a) + exp(b))</c> for one pair, bit for bit and without
    ///     allocating: NumSharp's public port of NumPy's <c>npy_logaddexp</c> statements
    ///     (<see cref="NDLogAddExpMath.LogAddExp(double, double)" />) over the same UCRT <c>log1p</c> model as
    ///     <see cref="Log1p" />. Use it wherever Optuna combines log-probabilities, including the cancellation regime
    ///     (<c>a ≈ b</c>), where a <c>log1p</c> one ulp off is amplified into many result ulps.
    /// </summary>
    /// <param name="a">The logarithm of the first nonnegative addend.</param>
    /// <param name="b">The logarithm of the second nonnegative addend.</param>
    /// <returns>
    ///     The natural logarithm of <c>exp(a) + exp(b)</c>, computed without overflow: <c>a + log(2)</c> when
    ///     <c>a == b</c> (same-signed infinities included), and NaN when either argument is NaN.
    /// </returns>
    /// <remarks>
    ///     The statements are the ones this helper used to inline (the <c>a == b</c> shortcut, then the larger argument
    ///     plus <c>log1p(exp(-|a - b|))</c>). Measured against NumPy 2.4.2 on Windows (2026-11-11, 400,000 seeded pairs,
    ///     near-equal and wide): 100% bit-identical, as was the former copy. NumSharp's own <c>np.logaddexp</c> ran an
    ///     fdlibm <c>log1p</c> one ulp off until its commit <c>16b0817a</c> (2026-11-05, release 0.80.0), which is why the
    ///     copy existed.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double LogAddExp(double a, double b) => NDLogAddExpMath.LogAddExp(a, b);

    /// <summary>
    ///     <c>max = -∞; foreach (v) max = Math.Max(max, v);</c> with its exact result, a vector at a time where the hardware
    ///     has vectors.
    /// </summary>
    /// <param name="values">The values whose maximum is taken; empty gives <c>-∞</c>.</param>
    /// <returns>The bits the sequential <see cref="Math.Max(double, double)" /> chain from <c>-∞</c> returns.</returns>
    /// <remarks>
    ///     <para>
    ///         <b>Why it is exact (2026-12-08 perf pass).</b> The chain is one dependency per value (Math.Max is several
    ///         instructions), latency-bound: the TPE mixture takes it over every kernel for every candidate, a fifth of a large
    ///         MOTPE study's time. Without NaN, the largest value of a set is unique up to the sign of zero (no other two
    ///         distinct bit patterns compare equal), so any order of comparisons finds the same double; this keeps the
    ///         largest value seen per lane (<c>v &gt; m ? v : m</c>, two vector accumulators), then across lanes and the tail.
    ///         The two cases where the chain's answer depends on more than the largest value fall back to the chain itself:
    ///         a NaN anywhere (Math.Max returns a NaN operand with its payload) and a maximum of zero (Math.Max ranks +0.0
    ///         above -0.0, a comparison does not).
    ///     </para>
    ///     <para>
    ///         <b>Footgun: two NaNs.</b> When two NaNs with different payloads meet, which payload Math.Max keeps is not
    ///         part of its contract and depends on how the JIT compiled it for the CPU: the same chain kept the first NaN on
    ///         the owner's i9 and the second on GitHub's Windows and Ubuntu runners (2026-12-08, net10.0). Running the chain
    ///         itself, this method inherits whichever the process gives. Seeded results never depend on it, since every
    ///         operation on either NaN gives NaN; only a bit-for-bit comparison of payloads can see it.
    ///     </para>
    ///     <para>
    ///         Without vector hardware, or with fewer than two vectors of values, the chain runs as written.
    ///     </para>
    /// </remarks>
    internal static double MaxFromNegativeInfinity(ReadOnlySpan<double> values)
    {
        int n = values.Length;
        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= Math.Max(8, 2 * width))
        {
            // Vector path: per-lane maxima in two accumulators, and a lane mask of every NaN seen.
            ref double v0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values);
            var m0 = new System.Numerics.Vector<double>(double.NegativeInfinity);
            var m1 = m0;
            System.Numerics.Vector<long> unordered = System.Numerics.Vector<long>.Zero;
            int i = 0;
            for (; i <= n - 2 * width; i += 2 * width)
            {
                var a = System.Numerics.Vector.LoadUnsafe(ref v0, (nuint)i);
                var b = System.Numerics.Vector.LoadUnsafe(ref v0, (nuint)(i + width));
                // The scalar pass below resolves NaN payloads and signed zero
                // whenever they can affect the result.
                m0 = Vector.Max(a, m0);
                m1 = Vector.Max(b, m1);
                // Equals(x, x) is false exactly on NaN lanes; OnesComplement turns that into a mask of them.
                unordered |= System.Numerics.Vector.OnesComplement(System.Numerics.Vector.Equals(a, a))
                             | System.Numerics.Vector.OnesComplement(System.Numerics.Vector.Equals(b, b));
            }
            m0 = Vector.Max(m0, m1);
            double max = double.NegativeInfinity;
            bool nan = unordered != System.Numerics.Vector<long>.Zero;
            for (int lane = 0; lane < width; lane++)
            {
                double candidate = m0[lane];
                if (candidate > max)
                    max = candidate;
            }
            // Scalar tail: the values after the last pair of vectors, compared the same way.
            for (; i < n; i++)
            {
                double v = values[i];
                if (double.IsNaN(v))
                    nan = true;
                else if (v > max)
                    max = v;
            }
            if (!nan && max != 0.0)
                return max;
            // NaN or a zero maximum: the chain's own answer (see the remarks).
        }

        // Scalar path: the chain as written.
        double chain = double.NegativeInfinity;
        for (int k = 0; k < n; k++)
            chain = Math.Max(chain, values[k]);
        return chain;
    }

    /// <summary>
    ///     NumPy's <c>np.add.reduce</c> pairwise summation for a contiguous float64 array — the
    ///     exact accumulation order of <c>ndarray.sum()</c>, so reductions stay bit-identical.
    /// </summary>
    /// <param name="a">The contiguous float64 values to sum in NumPy's accumulation order.</param>
    /// <returns>The sum using NumPy's contiguous float64 pairwise accumulation order.</returns>
    internal static double PairwiseSum(double[] a) => PairwiseSum(a, 0, a.Length);

    /// <summary>Sums a span in the same pairwise reduction order as the array overload.</summary>
    /// <param name="values">Values to accumulate in input order.</param>
    /// <returns>The pairwise sum, or zero for an empty span.</returns>
    internal static double PairwiseSum(ReadOnlySpan<double> values)
        => PairwiseSum(values, 0, values.Length);

    /// <inheritdoc cref="PairwiseSum(double[])" />
    /// <param name="a">The contiguous values containing the slice to sum.</param>
    /// <param name="offset">The zero-based inclusive start of the slice.</param>
    /// <param name="n">The number of values to sum from the offset; the slice must fit in the array.</param>
    /// <returns>The slice sum using NumPy's pairwise accumulation order.</returns>
    /// <exception cref="IndexOutOfRangeException">The slice does not fit in <paramref name="a" />.</exception>
    /// <remarks>
    ///     Each block of at most 128 values is summed with NumPy's eight accumulators, which run as two four-lane vectors
    ///     when the hardware has them (2026-12-07 perf pass): lane-wise additions in the scalar order, so the same bits.
    /// </remarks>
    internal static double PairwiseSum(double[] a, int offset, int n)
        => PairwiseSum(a.AsSpan(), offset, n);

    /// <summary>Reduces a contiguous range using NumPy's block sizes and split points.</summary>
    /// <param name="a">Span containing the range.</param>
    /// <param name="offset">Index of the first term.</param>
    /// <param name="n">Number of terms to sum.</param>
    /// <returns>The sum with the same grouping of additions as the equivalent array range.</returns>
    /// <exception cref="IndexOutOfRangeException">The requested terms extend outside the input span.</exception>
    private static double PairwiseSum(ReadOnlySpan<double> a, int offset, int n)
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
            if (offset < 0 || n > a.Length - offset)
                throw new IndexOutOfRangeException("The pairwise-sum slice lies outside the array.");
            if (n < 16)
            {
                // There is only one complete block. Reduce the first eight
                // terms in NumPy order before adding the remaining values.
                var x = a.Slice(offset, n);
                double sum = (x[0] + x[1] + (x[2] + x[3])) + (x[4] + x[5] + (x[6] + x[7]));
                for (int i = 8; i < n; i++)
                    sum += x[i];
                return sum;
            }
            if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
            {
                // Vector path (2026-12-07 perf pass): NumPy's eight accumulators are two four-lane vectors, r0..r3 in the
                // first and r4..r7 in the second. Each lane adds exactly its accumulator's elements, a[k], a[k + 8], ...,
                // in the same order, with an IEEE lane-wise addition, so every accumulator has the scalar loop's bits; the
                // combination and the remainder below are the scalar statements. Every read is unchecked, so the slice is
                // checked first, with the exception the scalar indexing throws.
                ref double first = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(a[offset..]);
                var low = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref first);
                var high = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref first, 4);
                int i;
                for (i = 8; i < n - n % 8; i += 8)
                {
                    low += System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref first, (nuint)i);
                    high += System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref first, (nuint)(i + 4));
                }

                double r0 = low[0], r1 = low[1], r2 = low[2], r3 = low[3];
                double r4 = high[0], r5 = high[1], r6 = high[2], r7 = high[3];
                double res = (r0 + r1 + (r2 + r3)) + (r4 + r5 + (r6 + r7));
                for (; i < n; i++)
                    res += a[offset + i];
                return res;
            }
            else
            {
                // Scalar path: the reference statements the vector path reproduces lane by lane.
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
        }

        // Divide by two but avoid non-multiples of the unroll factor.
        int n2 = n / 2;
        n2 -= n2 % 8;
        return PairwiseSum(a, offset, n2) + PairwiseSum(a, offset + n2, n - n2);
    }

    /// <summary>
    ///     NumPy <c>np.linspace(start, stop, num)</c> (endpoint=True), computed by NumSharp's <c>np.linspace</c>, which ports
    ///     every branch NumPy takes, so the grid is NumPy's in every case, a step that underflows to zero included. Meant
    ///     for the visualization grids and ticks (a call or two per plot); hot loops keep their own copies.
    /// </summary>
    /// <param name="start">The inclusive start of the interval or slice.</param>
    /// <param name="stop">The final value of the generated numerical interval.</param>
    /// <param name="num">The number of values in the output grid; zero or less gives an empty grid.</param>
    /// <returns>
    ///     An evenly spaced grid: <c>i * step + start</c>, the last element exactly <paramref name="stop" /> when there are
    ///     two or more, <c>(i / (num - 1)) * (stop - start) + start</c> when the step underflows to zero, and for one
    ///     element <c>0 * (stop - start) + start</c> (NaN when an end is infinite).
    /// </returns>
    /// <remarks>
    ///     The former inline loop always took <c>i * step + start</c>. Over a subnormal range NumPy's step
    ///     <c>delta / (num - 1)</c> is zero and NumPy switches to scaling <c>i / div</c> by <c>delta</c> (gh-5437), so every
    ///     point but the last collapsed onto <paramref name="start" /> here: an EDF over values <c>0.0</c> and <c>5e-324</c>
    ///     stayed at 0.5 until its last point where Optuna's reaches 1.0 at point 50 (parity QA-54). A negative
    ///     <paramref name="num" /> keeps returning an empty grid instead of NumPy's <c>ValueError</c>, as before, because no
    ///     caller passes one.
    /// </remarks>
    internal static double[] Linspace(double start, double stop, int num)
    {
        if (num <= 0)
            return Array.Empty<double>();
        using NumSharp.NDArray grid = NumSharp.np.linspace(start, stop, num);
        return grid.ToArray<double>();
    }

    /// <summary>
    ///     NumPy <c>np.mean</c> over a float64 array — <c>PairwiseSum(a) / a.Length</c>, so the
    ///     accumulation order matches NumPy's <c>add.reduce</c> bit-for-bit. Empty → NaN (as NumPy).
    /// </summary>
    /// <param name="a">The observations whose arithmetic mean is computed.</param>
    /// <returns>The arithmetic mean of the input values.</returns>
    internal static double Mean(double[] a)
        => a.Length == 0 ? double.NaN : PairwiseSum(a) / a.Length;

    /// <summary>
    ///     NumPy <c>np.std</c> (population, <c>ddof=0</c>) over a float64 array. Reproduces NumPy's
    ///     algorithm exactly: <c>mean = sum/n</c>; residuals squared via <c>x*x</c> (NumPy array
    ///     <c>**2</c> is a multiply, not <see cref="Math.Pow(double,double)" />); variance is the
    ///     pairwise sum of those over <c>n</c>; then <see cref="Math.Sqrt(double)" />. Empty → NaN.
    /// </summary>
    /// <param name="a">The observations whose population standard deviation is computed.</param>
    /// <returns>The population standard deviation of the input values.</returns>
    internal static double Std(double[] a) => Math.Sqrt(Variance(a));

    /// <summary>NumPy's population variance, with the same pairwise order in both reductions.</summary>
    /// <param name="a">Population whose variance is required.</param>
    /// <returns>Mean squared deviation from the population mean, or NaN for an empty array.</returns>
    internal static double Variance(double[] a)
    {
        int n = a.Length;
        if (n == 0)
            return double.NaN;
        double mean = PairwiseSum(a) / n;
        var sq = new double[n];
        int i = 0;
        if (Vector.IsHardwareAccelerated && Vector<double>.Count >= 4 && n >= 8)
        {
            var center = new Vector<double>(mean);
            for (; i <= n - Vector<double>.Count; i += Vector<double>.Count)
            {
                var residual = new Vector<double>(a, i) - center;
                (residual * residual).CopyTo(sq, i);
            }
        }
        for (; i < n; i++)
        {
            double d = a[i] - mean;
            sq[i] = d * d;
        }
        return PairwiseSum(sq) / n;
    }
}
