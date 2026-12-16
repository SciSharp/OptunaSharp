using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace OptunaSharp.Internal;

/// <summary>
///     The fast-math exponential and logarithm behind <see cref="OptunaSharp.FastMath" />: FreeBSD's <c>e_exp.c</c> and
///     <c>e_log.c</c> algorithms (fdlibm, error under one ulp) evaluated a <see cref="Vector{T}" /> at a time, each with a
///     scalar twin that performs the same operations in the same order, so every input gives the same bits on every
///     vector width and on hardware without vectors. The class remarks describe the exponential;
///     <see cref="Log(Vector{double})" /> describes the logarithm.
/// </summary>
/// <remarks>
///     <para>
///         <b>Why not <see cref="Math.Exp" />.</b> <see cref="Math.Exp" /> is the platform C runtime's scalar function: one
///         call per value, about 6-13 ns on the machines the 2026-12 performance passes measured, and the TPE mixture's
///         log-sum-exp takes one per (candidate, kernel) pair. This form takes a whole vector per evaluation (four doubles
///         with AVX2), two vectors interleaved in the span forms: about 2.7 ns per value on the workstation's i9 against
///         Math.Exp's 5.9. It is not bit-identical to <see cref="Math.Exp" />, which is why only the opt-in
///         <see cref="OptunaSharp.FastMath.Enabled" /> uses it.
///     </para>
///     <para>
///         <b>Deterministic.</b> Only IEEE-754 double additions, subtractions, multiplications, one division, comparisons and
///         64-bit integer additions and shifts on the bit patterns are used, each rounded once in round-to-nearest-even,
///         none fused into a multiply-add (the JIT contracts nothing it is not asked to), and the integer part of the
///         reduction is taken with the <c>1.5·2^52</c> shifter instead of a conversion instruction. Every lane therefore
///         computes exactly what <see cref="Exp(double)" /> computes for it, whatever the vector width (128, 256 or 512
///         bits), the instruction set, the platform's C library or the number of elements in a span. (A whole study also
///         calls <see cref="Math" /> elsewhere, so across operating systems it reproduces as far as a default study does;
///         see <see cref="OptunaSharp.FastMath" />.)
///     </para>
///     <para>
///         <b>Algorithm (fdlibm <c>__ieee754_exp</c>).</b> <c>k = round(x / ln 2)</c>, <c>r = (x - k·ln2_hi) - k·ln2_lo</c>
///         with <c>ln2_hi</c>'s low 32 bits zero (so <c>k·ln2_hi</c> is exact), <c>c = r - r²·P(r²)</c> with fdlibm's
///         degree-5 coefficients, <c>e^r = 1 - ((lo - r·c/(2 - c)) - hi)</c>, then <c>e^x = e^r·2^k1·2^k2</c> with
///         <c>k1 + k2 = k</c> and both halves normal powers of two, so results in the subnormal range are rounded once and
///         <c>e^709.78</c> does not overflow early. Inputs above fdlibm's overflow threshold give <c>+∞</c>, inputs below its
///         underflow threshold <c>+0.0</c>, and NaN returns the input itself.
///     </para>
/// </remarks>
internal static class VectorMath
{
    /// <summary><c>log2(e)</c>, rounded to double (fdlibm's <c>invln2</c>).</summary>
    private const double InvLn2 = 1.44269504088896338700e+00;

    /// <summary>The high part of <c>ln 2</c> (fdlibm's <c>ln2HI</c>, low 32 bits zero: <c>k·Ln2Hi</c> is exact for |k| &lt; 2^21).</summary>
    private const double Ln2Hi = 6.93147180369123816490e-01;

    /// <summary>The low part of <c>ln 2</c> (fdlibm's <c>ln2LO</c>): <c>Ln2Hi + Ln2Lo</c> is <c>ln 2</c> to about 2^-85.</summary>
    private const double Ln2Lo = 1.90821492927058770002e-10;

    /// <summary>
    ///     <c>1.5·2^52</c>: adding it rounds a value below 2^51 in magnitude to the nearest integer (ties to even) and leaves
    ///     that integer in the low bits of the sum's bit pattern, which is how the exponent is built without a conversion.
    /// </summary>
    private const double Shifter = 6755399441055744.0;

    /// <summary>fdlibm's <c>o_threshold</c>: above it <c>e^x</c> overflows to <c>+∞</c>.</summary>
    private const double OverflowThreshold = 7.09782712893383973096e+02;

    /// <summary>fdlibm's <c>u_threshold</c>: below it <c>e^x</c> rounds to <c>+0.0</c>.</summary>
    private const double UnderflowThreshold = -7.45133219101941108420e+02;

    /// <summary>The reduction's input clamp: wide enough to reach both thresholds, small enough to keep <c>k</c> in range.</summary>
    private const double ClampHigh = 710.0;

    /// <summary>The reduction's lower clamp (see <see cref="ClampHigh" />).</summary>
    private const double ClampLow = -746.0;

    /// <summary>fdlibm's <c>P1</c> (the remez polynomial for <c>r·(e^r + 1)/(e^r - 1)</c>).</summary>
    private const double P1 = 1.66666666666666019037e-01;
    /// <summary>fdlibm's <c>P2</c>.</summary>
    private const double P2 = -2.77777777770155933842e-03;
    /// <summary>fdlibm's <c>P3</c>.</summary>
    private const double P3 = 6.61375632143793436117e-05;
    /// <summary>fdlibm's <c>P4</c>.</summary>
    private const double P4 = -1.65339022054652515390e-06;
    /// <summary>fdlibm's <c>P5</c>.</summary>
    private const double P5 = 4.13813679705723846039e-08;

    /// <summary><c>e^x</c> for every lane of <paramref name="x" /> (see the class remarks for the algorithm and its guarantees).</summary>
    /// <param name="x">The exponents, one per lane.</param>
    /// <returns>The exponentials, each lane bit for bit <see cref="Exp(double)" /> of that lane.</returns>
    /// <remarks>
    ///     Call it only where <see cref="Vector.IsHardwareAccelerated" /> holds: without vector hardware the JIT emulates
    ///     <see cref="Vector{T}" /> element by element, slower than <see cref="Exp(double)" />, which callers use instead.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<double> Exp(Vector<double> x)
    {
        // Clamp so the reduction's integer stays small; the thresholds below replace the clamped lanes' results.
        // ConditionalSelect with ordered comparisons leaves NaN lanes as they are (both comparisons are false).
        Vector<double> clampHigh = new Vector<double>(ClampHigh);
        Vector<double> clampLow = new Vector<double>(ClampLow);
        Vector<double> xc = Vector.ConditionalSelect(Vector.GreaterThan(x, clampHigh), clampHigh, x);
        xc = Vector.ConditionalSelect(Vector.LessThan(xc, clampLow), clampLow, xc);

        // k = round(x / ln 2) via the shifter; hi = x - k·ln2_hi (exact), lo = k·ln2_lo, r = hi - lo.
        Vector<double> shifter = new Vector<double>(Shifter);
        Vector<double> kd = (xc * new Vector<double>(InvLn2) + shifter) - shifter;
        Vector<double> hi = xc - kd * new Vector<double>(Ln2Hi);
        Vector<double> lo = kd * new Vector<double>(Ln2Lo);
        Vector<double> r = hi - lo;

        // fdlibm's rational form: c = r - r²·P(r²), e^r = 1 - ((lo - r·c/(2 - c)) - hi).
        Vector<double> t = r * r;
        Vector<double> c = r - t * (new Vector<double>(P1) + t * (new Vector<double>(P2) + t * (new Vector<double>(P3)
                                     + t * (new Vector<double>(P4) + t * new Vector<double>(P5)))));
        Vector<double> y = Vector<double>.One - ((lo - (r * c) / (new Vector<double>(2.0) - c)) - hi);

        // e^x = y·2^k1·2^k2 with k1 = round-half-even(k / 2) and k2 = k - k1: both are normal powers of two, built from
        // the shifter's bit pattern ((bits(k1 + shifter) + 1023) << 52 leaves (k1 + 1023) in the exponent field).
        Vector<double> k1d = (kd * new Vector<double>(0.5) + shifter) - shifter;
        Vector<double> k2d = kd - k1d;
        Vector<long> bias = new Vector<long>(1023);
        Vector<double> scale1 = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k1d + shifter) + bias, 52));
        Vector<double> scale2 = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k2d + shifter) + bias, 52));
        Vector<double> result = (y * scale1) * scale2;

        // Out of range and NaN, in the scalar twin's order.
        result = Vector.ConditionalSelect(Vector.GreaterThan(x, new Vector<double>(OverflowThreshold)),
            new Vector<double>(double.PositiveInfinity), result);
        result = Vector.ConditionalSelect(Vector.LessThan(x, new Vector<double>(UnderflowThreshold)),
            Vector<double>.Zero, result);
        return Vector.ConditionalSelect(Vector.Equals(x, x), result, x);
    }

    /// <summary>
    ///     <see cref="Exp(Vector{double})" /> of two vectors at once, statement by statement interleaved: each result has
    ///     exactly the bits <see cref="Exp(Vector{double})" /> gives its input.
    /// </summary>
    /// <param name="xa">The first vector of exponents.</param>
    /// <param name="xb">The second vector of exponents.</param>
    /// <param name="ra">Receives <c>e^xa</c>.</param>
    /// <param name="rb">Receives <c>e^xb</c>.</param>
    /// <remarks>
    ///     <b>Why two at a time.</b> One evaluation is a single dependency chain of about 120 cycles (the reduction, five
    ///     multiply-add steps, a division, the scaling); the JIT emits instructions in source order, so with one chain per
    ///     loop iteration the scheduler's window fills with operations waiting on that chain and the next iteration barely
    ///     starts (measured on worker2's Cascade Lake: about 80 cycles per vector). Writing the two chains' operations side by
    ///     side lets the core execute one while the other waits. Every operation is the one-vector form's, in its order, on
    ///     its own operands, so the results do not change.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ExpPair(Vector<double> xa, Vector<double> xb, out Vector<double> ra, out Vector<double> rb)
    {
        Vector<double> clampHigh = new Vector<double>(ClampHigh);
        Vector<double> clampLow = new Vector<double>(ClampLow);
        Vector<double> xca = Vector.ConditionalSelect(Vector.GreaterThan(xa, clampHigh), clampHigh, xa);
        Vector<double> xcb = Vector.ConditionalSelect(Vector.GreaterThan(xb, clampHigh), clampHigh, xb);
        xca = Vector.ConditionalSelect(Vector.LessThan(xca, clampLow), clampLow, xca);
        xcb = Vector.ConditionalSelect(Vector.LessThan(xcb, clampLow), clampLow, xcb);

        Vector<double> shifter = new Vector<double>(Shifter);
        Vector<double> invLn2 = new Vector<double>(InvLn2);
        Vector<double> kda = (xca * invLn2 + shifter) - shifter;
        Vector<double> kdb = (xcb * invLn2 + shifter) - shifter;
        Vector<double> ln2Hi = new Vector<double>(Ln2Hi);
        Vector<double> ln2Lo = new Vector<double>(Ln2Lo);
        Vector<double> hia = xca - kda * ln2Hi;
        Vector<double> hib = xcb - kdb * ln2Hi;
        Vector<double> loa = kda * ln2Lo;
        Vector<double> lob = kdb * ln2Lo;
        Vector<double> rra = hia - loa;
        Vector<double> rrb = hib - lob;

        Vector<double> ta = rra * rra;
        Vector<double> tb = rrb * rrb;
        Vector<double> p5 = new Vector<double>(P5);
        Vector<double> pa = new Vector<double>(P4) + ta * p5;
        Vector<double> pb = new Vector<double>(P4) + tb * p5;
        Vector<double> p3 = new Vector<double>(P3);
        pa = p3 + ta * pa;
        pb = p3 + tb * pb;
        Vector<double> p2 = new Vector<double>(P2);
        pa = p2 + ta * pa;
        pb = p2 + tb * pb;
        Vector<double> p1 = new Vector<double>(P1);
        pa = p1 + ta * pa;
        pb = p1 + tb * pb;
        Vector<double> ca = rra - ta * pa;
        Vector<double> cb = rrb - tb * pb;
        Vector<double> two = new Vector<double>(2.0);
        Vector<double> ya = Vector<double>.One - ((loa - (rra * ca) / (two - ca)) - hia);
        Vector<double> yb = Vector<double>.One - ((lob - (rrb * cb) / (two - cb)) - hib);

        Vector<double> half = new Vector<double>(0.5);
        Vector<double> k1a = (kda * half + shifter) - shifter;
        Vector<double> k1b = (kdb * half + shifter) - shifter;
        Vector<double> k2a = kda - k1a;
        Vector<double> k2b = kdb - k1b;
        Vector<long> bias = new Vector<long>(1023);
        Vector<double> s1a = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k1a + shifter) + bias, 52));
        Vector<double> s1b = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k1b + shifter) + bias, 52));
        Vector<double> s2a = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k2a + shifter) + bias, 52));
        Vector<double> s2b = Vector.AsVectorDouble(Vector.ShiftLeft(Vector.AsVectorInt64(k2b + shifter) + bias, 52));
        Vector<double> resa = (ya * s1a) * s2a;
        Vector<double> resb = (yb * s1b) * s2b;

        Vector<double> overflow = new Vector<double>(OverflowThreshold);
        Vector<double> infinity = new Vector<double>(double.PositiveInfinity);
        resa = Vector.ConditionalSelect(Vector.GreaterThan(xa, overflow), infinity, resa);
        resb = Vector.ConditionalSelect(Vector.GreaterThan(xb, overflow), infinity, resb);
        Vector<double> underflow = new Vector<double>(UnderflowThreshold);
        resa = Vector.ConditionalSelect(Vector.LessThan(xa, underflow), Vector<double>.Zero, resa);
        resb = Vector.ConditionalSelect(Vector.LessThan(xb, underflow), Vector<double>.Zero, resb);
        ra = Vector.ConditionalSelect(Vector.Equals(xa, xa), resa, xa);
        rb = Vector.ConditionalSelect(Vector.Equals(xb, xb), resb, xb);
    }

    /// <summary>
    ///     The scalar twin of <see cref="Exp(Vector{double})" />: the same operations in the same order on one value, so its
    ///     result has exactly the bits a vector lane gets for the same input.
    /// </summary>
    /// <param name="x">The exponent.</param>
    /// <returns><c>e^x</c> under one ulp from the true value; <c>+∞</c> above the overflow threshold, <c>+0.0</c> below the
    ///     underflow threshold, and <paramref name="x" /> itself when it is NaN.</returns>
    internal static double Exp(double x)
    {
        double xc = x > ClampHigh ? ClampHigh : x;
        xc = xc < ClampLow ? ClampLow : xc;

        double kd = (xc * InvLn2 + Shifter) - Shifter;
        double hi = xc - kd * Ln2Hi;
        double lo = kd * Ln2Lo;
        double r = hi - lo;

        double t = r * r;
        double c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
        double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);

        double k1d = (kd * 0.5 + Shifter) - Shifter;
        double k2d = kd - k1d;
        double scale1 = BitConverter.Int64BitsToDouble((BitConverter.DoubleToInt64Bits(k1d + Shifter) + 1023) << 52);
        double scale2 = BitConverter.Int64BitsToDouble((BitConverter.DoubleToInt64Bits(k2d + Shifter) + 1023) << 52);
        double result = (y * scale1) * scale2;

        result = x > OverflowThreshold ? double.PositiveInfinity : result;
        result = x < UnderflowThreshold ? 0.0 : result;
        return x == x ? result : x;
    }

    /// <summary>
    ///     <c>e^x</c> for every element of <paramref name="x" /> into <paramref name="result" />: whole vectors through
    ///     <see cref="Exp(Vector{double})" /> where the hardware has vectors, every other element through
    ///     <see cref="Exp(double)" />; the bits do not depend on which path an element takes.
    /// </summary>
    /// <param name="x">The exponents.</param>
    /// <param name="result">Receives one exponential per element; at least as long as <paramref name="x" />. It may be the same
    ///     memory as <paramref name="x" /> (each element is read before its slot is written), but must not partially overlap it.</param>
    /// <exception cref="ArgumentException"><paramref name="result" /> is shorter than <paramref name="x" />.</exception>
    internal static void Exp(ReadOnlySpan<double> x, Span<double> result)
    {
        int n = x.Length;
        if (result.Length < n)
            throw new ArgumentException("The result span is shorter than the input.", nameof(result));
        int i = 0;
        if (Vector.IsHardwareAccelerated && n >= Vector<double>.Count)
        {
            // Vector path: whole vectors; each is loaded before its slot is stored, so in-place use is safe.
            ref double source = ref MemoryMarshal.GetReference(x);
            ref double target = ref MemoryMarshal.GetReference(result);
            int width = Vector<double>.Count;
            // Two vectors per step (ExpPair: two dependency chains side by side), then a last single vector.
            for (; i <= n - 2 * width; i += 2 * width)
            {
                ExpPair(Vector.LoadUnsafe(ref source, (nuint)i), Vector.LoadUnsafe(ref source, (nuint)(i + width)),
                    out Vector<double> ea, out Vector<double> eb);
                Vector.StoreUnsafe(ea, ref target, (nuint)i);
                Vector.StoreUnsafe(eb, ref target, (nuint)(i + width));
            }
            for (; i <= n - width; i += width)
                Vector.StoreUnsafe(Exp(Vector.LoadUnsafe(ref source, (nuint)i)), ref target, (nuint)i);
        }
        // Scalar path: the elements after the last whole vector, or every element without vector hardware.
        for (; i < n; i++)
            result[i] = Exp(x[i]);
    }

    /// <summary>
    ///     <c>e^(x - shift)</c> for every element of <paramref name="x" /> into <paramref name="result" />: the log-sum-exp
    ///     step of the TPE mixture, with the subtraction folded into the same pass.
    /// </summary>
    /// <param name="x">The values to shift and exponentiate (a candidate's weighted log densities over the kernels).</param>
    /// <param name="shift">The value subtracted from every element first (the candidate's largest log density).</param>
    /// <param name="result">Receives one exponential per element; at least as long as <paramref name="x" />; it may be the
    ///     same memory as <paramref name="x" />, but must not partially overlap it.</param>
    /// <exception cref="ArgumentException"><paramref name="result" /> is shorter than <paramref name="x" />.</exception>
    /// <remarks>
    ///     <para>
    ///         Every element is <see cref="Exp(double)" /> of <c>x[i] - shift</c>, one IEEE subtraction, so the bits do not
    ///         depend on whether an element falls in a vector or in the tail.
    ///     </para>
    ///     <para>
    ///         <b>Far kernels cost a comparison.</b> In a long history most kernels lie far from a candidate: their shifted
    ///         log densities are far below the underflow threshold, where <see cref="Exp(Vector{double})" /> returns
    ///         <c>+0.0</c> anyway. A vector whose lanes are all below it stores zeros without evaluating the polynomial, the
    ///         same bits for less work (the exact path skips <see cref="Math.Exp" /> the same way); a NaN lane fails the test
    ///         and takes the full evaluation.
    ///     </para>
    /// </remarks>
    internal static void ExpShifted(ReadOnlySpan<double> x, double shift, Span<double> result)
    {
        int n = x.Length;
        if (result.Length < n)
            throw new ArgumentException("The result span is shorter than the input.", nameof(result));
        int i = 0;
        if (Vector.IsHardwareAccelerated && n >= Vector<double>.Count)
        {
            // Vector path: whole vectors, each loaded before its slot is stored.
            ref double source = ref MemoryMarshal.GetReference(x);
            ref double target = ref MemoryMarshal.GetReference(result);
            var shiftVector = new Vector<double>(shift);
            var underflow = new Vector<double>(UnderflowThreshold);
            int width = Vector<double>.Count;
            // Two vectors per step (ExpPair: two dependency chains side by side) unless both are wholly below the
            // underflow threshold, then a last single vector.
            for (; i <= n - 2 * width; i += 2 * width)
            {
                Vector<double> za = Vector.LoadUnsafe(ref source, (nuint)i) - shiftVector;
                Vector<double> zb = Vector.LoadUnsafe(ref source, (nuint)(i + width)) - shiftVector;
                Vector<double> ea, eb;
                if (Vector.LessThanAll(za, underflow) && Vector.LessThanAll(zb, underflow))
                {
                    ea = Vector<double>.Zero;
                    eb = Vector<double>.Zero;
                }
                else
                {
                    ExpPair(za, zb, out ea, out eb);
                }
                Vector.StoreUnsafe(ea, ref target, (nuint)i);
                Vector.StoreUnsafe(eb, ref target, (nuint)(i + width));
            }
            for (; i <= n - width; i += width)
            {
                Vector<double> z = Vector.LoadUnsafe(ref source, (nuint)i) - shiftVector;
                Vector<double> e = Vector.LessThanAll(z, underflow) ? Vector<double>.Zero : Exp(z);
                Vector.StoreUnsafe(e, ref target, (nuint)i);
            }
        }
        // Scalar path: the elements after the last whole vector, or every element without vector hardware; below the
        // underflow threshold Exp returns +0.0, so the test only skips work (NaN fails it and reaches Exp).
        for (; i < n; i++)
        {
            double z = x[i] - shift;
            result[i] = z < UnderflowThreshold ? 0.0 : Exp(z);
        }
    }

    /// <summary>fdlibm's <c>Lg1</c> (the remez polynomial of <c>log(1 + f)</c> in <c>s = f / (2 + f)</c>).</summary>
    private const double Lg1 = 6.666666666666735130e-01;
    /// <summary>fdlibm's <c>Lg2</c>.</summary>
    private const double Lg2 = 3.999999999940941908e-01;
    /// <summary>fdlibm's <c>Lg3</c>.</summary>
    private const double Lg3 = 2.857142874366239149e-01;
    /// <summary>fdlibm's <c>Lg4</c>.</summary>
    private const double Lg4 = 2.222219843214978396e-01;
    /// <summary>fdlibm's <c>Lg5</c>.</summary>
    private const double Lg5 = 1.818357216161805012e-01;
    /// <summary>fdlibm's <c>Lg6</c>.</summary>
    private const double Lg6 = 1.531383769920937332e-01;
    /// <summary>fdlibm's <c>Lg7</c>.</summary>
    private const double Lg7 = 1.479819860511658591e-01;

    /// <summary><c>2^54</c> (fdlibm's <c>two54</c>): scales a subnormal argument of the logarithm into the normal range.</summary>
    private const double Two54 = 1.80143985094819840000e+16;

    /// <summary>
    ///     The bit pattern of <see cref="Shifter" />: the pattern plus a small integer <c>k</c> is the pattern of
    ///     <c>Shifter + k</c>, which minus <see cref="Shifter" /> is <c>k</c> as a double, exactly and without a conversion
    ///     instruction (AVX2 has none for 64-bit integers).
    /// </summary>
    private const long ShifterBits = 0x4338000000000000L;

    /// <summary>The smallest bit pattern of a positive normal double (<c>2^-1022</c>).</summary>
    private const long SmallestNormalBits = 0x0010000000000000L;

    /// <summary>The bit pattern of <c>+∞</c>: every positive finite double's pattern is below it.</summary>
    private const long PositiveInfinityBits = 0x7FF0000000000000L;

    /// <summary>
    ///     The natural logarithm of every lane of <paramref name="x" />: FreeBSD's <c>e_log.c</c> algorithm (fdlibm, error
    ///     under one ulp), deterministic in the same way as <see cref="Exp(Vector{double})" />.
    /// </summary>
    /// <param name="x">The arguments, one per lane.</param>
    /// <returns>The logarithms, each lane bit for bit <see cref="Log(double)" /> of that lane.</returns>
    /// <remarks>
    ///     <para>
    ///         <b>Algorithm (fdlibm <c>__ieee754_log</c>).</b> <c>x = 2^k·(1 + f)</c> with <c>1 + f</c> in [√2/2, √2) (the
    ///         exponent field read and the mantissa re-biased in the bit pattern), <c>s = f/(2 + f)</c>, <c>R</c> fdlibm's
    ///         degree-14 polynomial in <c>s</c> taken as two polynomials in <c>s^4</c>, and
    ///         <c>log x = k·ln2_hi - ((hfsq - (s·(hfsq + R) + k·ln2_lo)) - f)</c> with <c>hfsq = f²/2</c> where fdlibm takes
    ///         that form, <c>k·ln2_hi - ((s·(f - R) - k·ln2_lo) - f)</c> elsewhere. fdlibm's shortcut for
    ///         <c>|f| &lt; 2^-20</c> is left out: the general form is as accurate there, and one form fewer keeps every lane
    ///         on the same instructions. Only IEEE additions, subtractions, multiplications, one division and integer
    ///         operations on the bit patterns are used, none fused.
    ///     </para>
    ///     <para>
    ///         <b>Special arguments.</b> Zero, negative, subnormal, infinite and NaN arguments are rare in the callers; a
    ///         vector holding any of them goes lane by lane through <see cref="Log(double)" />, which treats them as fdlibm
    ///         does (<c>-∞</c>, NaN, scaled by <c>2^54</c>, <c>+∞</c>, the NaN itself).
    ///     </para>
    ///     <para>Call it only where <see cref="Vector.IsHardwareAccelerated" /> holds.</para>
    /// </remarks>
    internal static Vector<double> Log(Vector<double> x)
    {
        Vector<long> bits = Vector.AsVectorInt64(x);
        // A positive normal finite lane has a bit pattern in [2^-1022's, +inf's); a vector with any other lane is rare and
        // goes lane by lane through the scalar twin, whose special cases follow fdlibm.
        if (!(Vector.GreaterThanOrEqualAll(bits, new Vector<long>(SmallestNormalBits))
              && Vector.LessThanAll(bits, new Vector<long>(PositiveInfinityBits))))
        {
            Span<double> lanes = stackalloc double[Vector<double>.Count];
            for (int lane = 0; lane < Vector<double>.Count; lane++)
                lanes[lane] = Log(x[lane]);
            return new Vector<double>(lanes);
        }

        // hx: the high word (positive here, so the logical shifts are the arithmetic ones); k: the unbiased exponent; the
        // mantissa's high 20 bits re-biased so that 1 + f lies in [√2/2, √2), with k adjusted by the carry i.
        Vector<long> hx = Vector.ShiftRightLogical(bits, 32);
        Vector<long> k = Vector.ShiftRightLogical(hx, 20) - new Vector<long>(1023);
        hx &= new Vector<long>(0x000FFFFF);
        Vector<long> i = (hx + new Vector<long>(0x95F64)) & new Vector<long>(0x100000);
        Vector<long> normalized = Vector.ShiftLeft(hx | (i ^ new Vector<long>(0x3FF00000)), 32)
                                  | (bits & new Vector<long>(0xFFFFFFFFL));
        k += Vector.ShiftRightLogical(i, 20);
        Vector<double> f = Vector.AsVectorDouble(normalized) - Vector<double>.One;
        Vector<double> s = f / (new Vector<double>(2.0) + f);
        // k as a double, exactly, through the shifter's bit pattern.
        Vector<double> dk = Vector.AsVectorDouble(new Vector<long>(ShifterBits) + k) - new Vector<double>(Shifter);
        Vector<double> z = s * s;
        Vector<double> w = z * z;
        Vector<double> t1 = w * (new Vector<double>(Lg2) + w * (new Vector<double>(Lg4) + w * new Vector<double>(Lg6)));
        Vector<double> t2 = z * (new Vector<double>(Lg1) + w * (new Vector<double>(Lg3)
                                                             + w * (new Vector<double>(Lg5) + w * new Vector<double>(Lg7))));
        Vector<double> r = t2 + t1;
        Vector<double> hfsq = new Vector<double>(0.5) * f * f;
        Vector<double> ln2Hi = new Vector<double>(Ln2Hi);
        Vector<double> ln2Lo = new Vector<double>(Ln2Lo);
        Vector<double> withHfsq = dk * ln2Hi - ((hfsq - (s * (hfsq + r) + dk * ln2Lo)) - f);
        Vector<double> withoutHfsq = dk * ln2Hi - ((s * (f - r) - dk * ln2Lo) - f);
        // fdlibm's choice of form, on the re-biased high word: (hx - 0x6147a) | (0x6b851 - hx) > 0.
        Vector<long> form = (hx - new Vector<long>(0x6147A)) | (new Vector<long>(0x6B851) - hx);
        return Vector.ConditionalSelect(
            Vector.AsVectorDouble(Vector.GreaterThan(form, Vector<long>.Zero)), withHfsq, withoutHfsq);
    }

    /// <summary>
    ///     The scalar twin of <see cref="Log(Vector{double})" />: the same operations in the same order on one value, so its
    ///     result has exactly the bits a vector lane gets for the same input.
    /// </summary>
    /// <param name="x">The argument.</param>
    /// <returns>
    ///     <c>log x</c> under one ulp from the true value; <c>-∞</c> for both zeros, NaN for a negative argument,
    ///     <c>+∞</c> for <c>+∞</c>, and <paramref name="x" /> itself when it is NaN.
    /// </returns>
    internal static double Log(double x)
    {
        long bits = BitConverter.DoubleToInt64Bits(x);
        if (bits >= SmallestNormalBits && bits < PositiveInfinityBits)
            return LogOfNormal(bits, 0);
        // fdlibm's special cases.
        if (x == 0.0)
            return double.NegativeInfinity;
        if (double.IsNaN(x))
            return x;
        if (x < 0.0)
            return double.NaN;
        if (double.IsPositiveInfinity(x))
            return x;
        // A positive subnormal: scaled by 2^54 (exact) into the normal range, the exponent corrected by -54.
        return LogOfNormal(BitConverter.DoubleToInt64Bits(x * Two54), -54);
    }

    /// <summary>
    ///     The body of <see cref="Log(double)" /> for a positive normal finite argument given by its bit pattern, plus a
    ///     correction of its exponent: the operations of <see cref="Log(Vector{double})" />'s main path, in its order.
    /// </summary>
    /// <param name="bits">The bit pattern of a positive normal finite double.</param>
    /// <param name="exponentOffset">Added to the exponent read from <paramref name="bits" /> (-54 for a scaled subnormal).</param>
    /// <returns>The logarithm of the value the pattern encodes, times <c>2^exponentOffset</c>.</returns>
    private static double LogOfNormal(long bits, long exponentOffset)
    {
        long hx = bits >> 32;
        long k = exponentOffset + (hx >> 20) - 1023;
        hx &= 0x000FFFFF;
        long i = (hx + 0x95F64) & 0x100000;
        double f = BitConverter.Int64BitsToDouble(((hx | (i ^ 0x3FF00000)) << 32) | (bits & 0xFFFFFFFFL)) - 1.0;
        k += i >> 20;
        double s = f / (2.0 + f);
        double dk = BitConverter.Int64BitsToDouble(ShifterBits + k) - Shifter;
        double z = s * s;
        double w = z * z;
        double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
        double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
        double r = t2 + t1;
        double hfsq = 0.5 * f * f;
        double withHfsq = dk * Ln2Hi - ((hfsq - (s * (hfsq + r) + dk * Ln2Lo)) - f);
        double withoutHfsq = dk * Ln2Hi - ((s * (f - r) - dk * Ln2Lo) - f);
        return ((hx - 0x6147A) | (0x6B851 - hx)) > 0 ? withHfsq : withoutHfsq;
    }

    /// <summary>
    ///     <c>-x</c> for every lane, made by flipping each lane's sign bit, so <c>-(+0.0)</c> is <c>-0.0</c> on every
    ///     platform and runtime, as the scalar twins' <c>-x</c> gives. Use it in place of the unary minus wherever a lane can
    ///     be zero and the sign of that zero reaches a result that must equal its scalar twin bit for bit.
    /// </summary>
    /// <param name="x">The values, one per lane.</param>
    /// <returns>Each lane of <paramref name="x" /> with its sign bit flipped (a NaN lane stays NaN, its sign flipped).</returns>
    /// <remarks>
    ///     <para>
    ///         <b>Why not the operator.</b> The unary minus on a floating-point <see cref="Vector{T}" /> is not a sign flip on
    ///         every runtime: on the macOS arm64 runner (.NET 8, 2026-12-16) <c>-v</c> gave <c>+0.0</c> for a <c>+0.0</c>
    ///         lane, which is <c>0 - v</c> (round-to-nearest makes <c>0.0 - 0.0</c> positive), while x64 and every scalar
    ///         negation give <c>-0.0</c>. <c>TruncNorm.FastLogNdtr</c>'s lanes above <c>a ≈ 39.6</c>, where <c>erfc</c>
    ///         underflows to zero, then differed from its scalar twin. An XOR of the bit patterns is exact everywhere.
    ///     </para>
    ///     <para>
    ///         A nonzero operand negates exactly either way (<c>0 - x</c> is <c>-x</c> for every nonzero finite or infinite
    ///         <c>x</c>), so the operator stays where the operand cannot be zero in the lanes a result keeps; only NaN's sign
    ///         differs then, and NaN payloads are not reproducible across hardware in the first place.
    ///     </para>
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<double> Negate(Vector<double> x) =>
        Vector.AsVectorDouble(Vector.AsVectorInt64(x) ^ new Vector<long>(long.MinValue));
}
