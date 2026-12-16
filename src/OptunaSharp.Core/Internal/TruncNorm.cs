using System;
using System.Collections.Generic;

namespace OptunaSharp.Internal;

/// <summary>
///     Partial port of <c>optuna/samplers/_tpe/_truncnorm.py</c> (itself lifted from SciPy) — the
///     log-Gaussian-probability-mass machinery that <c>PedAnovaImportanceEvaluator</c> depends on
///     via <c>_MixtureOfProductDistribution.log_pdf</c>. The sampling half of that module (<c>ppf</c>
///     / <c>rvs</c> / <c>_ndtri_exp</c>) lands with the TPE sampler in Phase 2.8.
///
///     <para><b>[Misaligned] erf/erfc.</b> <c>_ndtr</c>/<c>_ndtr_single</c> call Optuna's
///     <c>math.erf</c>/<c>math.erfc</c>, which on CPython resolve to the platform C library
///     (<c>ucrt</c> on Windows). No pure-managed <c>erf</c> reproduces that libm bit-for-bit —
///     <see cref="Erf" /> ports FreeBSD's <c>s_erf.c</c>, which differs from <c>ucrt</c> by ~1-3 ULP.
///     Consequently the truncated-normal density (and any importance value that rides on it) matches
///     Python only to a few ULP, not bit-for-bit. This is the same class of system-libm divergence
///     the plan already excuses for LAPACK-backed linear algebra; the categorical path, the trial
///     selection, and everything not routed through <c>erf</c> stay bit-exact. Optuna's own ≥2000-
///     element vectorized <c>erf</c> approximation IS reproduced bit-for-bit by
///     <see cref="Erf.ComputeArray(double[])" />.</para>
/// </summary>
internal static class TruncNorm
{
    private static readonly double Sqrt2 = Math.Sqrt(2.0);

    // Python: _norm_pdf_C = sqrt(2*pi); _norm_pdf_logC = log(_norm_pdf_C).
    /// <summary>The log normalization constant subtracted from the standard-normal log density.</summary>
    internal static readonly double NormPdfLogC = Math.Log(Math.Sqrt(2.0 * Math.PI));

    // Python: _ndtri_exp_approx_C = sqrt(3) / pi.
    private static readonly double NdtriExpApproxC = Math.Sqrt(3.0) / Math.PI;

    // sys.float_info.epsilon (machine epsilon for float64), NOT double.Epsilon (smallest subnormal).
    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>Python <c>_ndtr_single(a)</c> — the scalar normal CDF used inside <c>_log_ndtr</c>.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>The standard-normal cumulative probability of the scalar argument.</returns>
    private static double NdtrSingle(double a)
    {
        double x = a / Sqrt2;
        double y;
        if (x < -1.0 / Sqrt2)
            y = 0.5 * Erf.Erfc(-x);
        else if (x < 1.0 / Sqrt2)
            y = 0.5 + 0.5 * Erf.Compute(x);
        else
            y = 1.0 - 0.5 * Erf.Erfc(x);
        return y;
    }

    /// <summary>Python <c>_ndtr(a)</c> — the vectorized normal CDF (uses the <c>_erf.py</c> variant).</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>Elementwise standard-normal cumulative probabilities.</returns>
    private static double[] Ndtr(double[] a)
    {
        var result = new double[a.Length];
        Ndtr(a, result);
        return result;
    }

    /// <summary>
    ///     <see cref="Ndtr(double[])" /> into a caller's buffer, with its two temporaries rented from the shared pool
    ///     (Rustuna plan 13, item S6): the same per-element arithmetic, and the vectorized-<c>erf</c> switch still sees the
    ///     logical length, because the rented buffers are passed on as spans of exactly <paramref name="a" />'s length.
    /// </summary>
    /// <param name="a">The standardized arguments.</param>
    /// <param name="result">Receives one probability per element of <paramref name="a" />; at least as long.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="result" /> is shorter than <paramref name="a" />.</exception>
    private static void Ndtr(ReadOnlySpan<double> a, Span<double> result)
    {
        int n = a.Length;
        double[] scaledBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(n);
        double[] erfBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(n);
        try
        {
            var scaled = new Span<double>(scaledBuffer, 0, n);
            var erf = new Span<double>(erfBuffer, 0, n);
            // Both elementwise loops run a vector at a time where the hardware has vectors (2026-12-08 perf pass): a
            // lane-wise division by the same √2 and the same 0.5 + 0.5·erf, each IEEE operation rounding as the scalar one
            // does, so every element keeps its bits; the elements after the last whole vector take the scalar loops.
            int width = System.Numerics.Vector<double>.Count;
            bool vectors = System.Numerics.Vector.IsHardwareAccelerated && n >= width;
            if (result.Length < n)
                throw new IndexOutOfRangeException("The ndtr result buffer is shorter than its input.");
            int i = 0;
            if (vectors)
            {
                ref double a0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(a);
                ref double s0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(scaled);
                var sqrt2 = new System.Numerics.Vector<double>(Sqrt2);
                for (; i <= n - width; i += width)
                    System.Numerics.Vector.StoreUnsafe(System.Numerics.Vector.LoadUnsafe(ref a0, (nuint)i) / sqrt2, ref s0, (nuint)i);
            }
            for (; i < n; i++)
                scaled[i] = a[i] / Sqrt2;
            Erf.ComputeArray(scaled, erf);
            i = 0;
            if (vectors)
            {
                ref double e0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(erf);
                ref double r0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(result);
                var half = new System.Numerics.Vector<double>(0.5);
                for (; i <= n - width; i += width)
                    System.Numerics.Vector.StoreUnsafe(
                        half + half * System.Numerics.Vector.LoadUnsafe(ref e0, (nuint)i), ref r0, (nuint)i);
            }
            for (; i < n; i++)
                result[i] = 0.5 + 0.5 * erf[i];
        }
        finally
        {
            // Returned on every path: a rented buffer that is never returned only costs the pool, but this keeps the
            // pool's buckets warm for the next call of the same size.
            System.Buffers.ArrayPool<double>.Shared.Return(scaledBuffer);
            System.Buffers.ArrayPool<double>.Shared.Return(erfBuffer);
        }
    }

    /// <summary>Python <c>_log_ndtr_single(a)</c>.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>The log standard-normal cumulative probability, evaluated stably in the tails.</returns>
    /// <remarks>Internal (was private) since the 2026-12-08 perf pass: the fast-math tests measure
    ///     <see cref="FastLogNdtr(double)" />'s error against it.</remarks>
    internal static double LogNdtrSingle(double a)
    {
        if (a > 6.0)
            return -NdtrSingle(-a);
        if (a > -20.0)
            return Math.Log(NdtrSingle(a));

        double logLhs = -0.5 * a * a - Math.Log(-a) - 0.5 * Math.Log(2.0 * Math.PI);
        double lastTotal = 0.0;
        double rightHandSide = 1.0;
        double numerator = 1.0;
        double denomFactor = 1.0;
        double denomCons = 1.0 / (a * a);
        int sign = 1;
        int i = 0;

        while (Math.Abs(lastTotal - rightHandSide) > MachineEpsilon)
        {
            i += 1;
            lastTotal = rightHandSide;
            sign = -sign;
            denomFactor *= denomCons;
            numerator *= 2 * i - 1;
            rightHandSide += sign * numerator * denomFactor;
        }

        return logLhs + Math.Log(rightHandSide);
    }

    /// <summary>
    ///     <c>0.5·log(2π)</c> as a literal (0.918938533204672741780...), so the fast path's series does not depend on the
    ///     platform's <see cref="Math.Log(double)" />.
    /// </summary>
    private const double HalfLogTwoPi = 0.918938533204672741780329736406;

    /// <summary>
    ///     <c>log Φ(a)</c> for every lane: the fast-math form of <see cref="LogNdtrSingle" /> behind the opt-in
    ///     <see cref="OptunaSharp.FastMath" />, the same branches with <see cref="Erf.FastErfcNonNegative(System.Numerics.Vector{double})" />,
    ///     <see cref="Erf.FastErfSmall(System.Numerics.Vector{double})" /> and <see cref="VectorMath.Log(System.Numerics.Vector{double})" />.
    /// </summary>
    /// <param name="a">The arguments, one per lane.</param>
    /// <returns>Each lane's log normal CDF, bit for bit <see cref="FastLogNdtr(double)" />.</returns>
    /// <remarks>
    ///     <para>
    ///         <see cref="LogNdtrSingle" />'s branches: above 6, <c>-Φ(-a)</c>; above -20, <c>log Φ(a)</c> with
    ///         <c>Φ(a)</c> from <c>erfc</c> in the tails (<c>|a/√2| ≥ 1/√2</c>) and from <c>erf</c> between, as
    ///         <see cref="NdtrSingle" /> takes them; at or below -20 the asymptotic series. Every lane above -20 computes the
    ///         <c>erfc</c> of <c>|a|/√2</c> and the logarithm, and the lanes take what their branch selects; a vector
    ///         holding a lane at or below -20 (or NaN) goes lane by lane through the scalar twin, whose series loops a
    ///         different number of times per element. A few ulps at most from <see cref="LogNdtrSingle" />.
    ///     </para>
    ///     <para>Call it only where <see cref="System.Numerics.Vector.IsHardwareAccelerated" /> holds.</para>
    /// </remarks>
    internal static System.Numerics.Vector<double> FastLogNdtr(System.Numerics.Vector<double> a)
    {
        if (!System.Numerics.Vector.GreaterThanAll(a, new System.Numerics.Vector<double>(-20.0)))
        {
            Span<double> lanes = stackalloc double[System.Numerics.Vector<double>.Count];
            for (int lane = 0; lane < System.Numerics.Vector<double>.Count; lane++)
                lanes[lane] = FastLogNdtr(a[lane]);
            return new System.Numerics.Vector<double>(lanes);
        }

        System.Numerics.Vector<double> x = a / new System.Numerics.Vector<double>(Sqrt2);
        // erfc(|x|) serves both tails: Φ(a) = 0.5·erfc(-x) on the left, 1 - 0.5·erfc(x) on the right, -0.5·erfc(x) above 6.
        System.Numerics.Vector<double> erfc = Erf.FastErfcNonNegative(System.Numerics.Vector.Abs(x));
        System.Numerics.Vector<double> half = new System.Numerics.Vector<double>(0.5);
        System.Numerics.Vector<double> bound = new System.Numerics.Vector<double>(1.0 / Sqrt2);
        System.Numerics.Vector<long> left = System.Numerics.Vector.LessThan(x, -bound);
        System.Numerics.Vector<double> ndtr = System.Numerics.Vector.ConditionalSelect(
            System.Numerics.Vector.AsVectorDouble(left), half * erfc, System.Numerics.Vector<double>.One - half * erfc);
        System.Numerics.Vector<long> middle = ~left & System.Numerics.Vector.LessThan(x, bound);
        if (!System.Numerics.Vector.EqualsAll(middle, System.Numerics.Vector<long>.Zero))
        {
            // |x| < 1/√2: 0.5 + 0.5·erf(x).
            ndtr = System.Numerics.Vector.ConditionalSelect(
                System.Numerics.Vector.AsVectorDouble(middle), half + half * Erf.FastErfSmall(x), ndtr);
        }
        // Above -20 every Φ(a) is a normal positive double (Φ(-20) is about 2.8e-89), so the logarithm's fast path applies.
        System.Numerics.Vector<double> logNdtr = VectorMath.Log(ndtr);
        // -0.5·erfc(x) by a sign-bit flip, not the unary minus: from a ≈ 39.6 on, erfc underflows to +0.0 and the scalar
        // twin returns -0.0, which .NET 8's vector minus does not give on arm64 (see VectorMath.Negate).
        return System.Numerics.Vector.ConditionalSelect(
            System.Numerics.Vector.GreaterThan(a, new System.Numerics.Vector<double>(6.0)),
            VectorMath.Negate(half * erfc), logNdtr);
    }

    /// <summary>
    ///     The scalar twin of <see cref="FastLogNdtr(System.Numerics.Vector{double})" />: the same branch and the same
    ///     operations in the same order for one value, so its result has the bits a vector lane gets.
    /// </summary>
    /// <param name="a">The argument.</param>
    /// <returns><c>log Φ(a)</c>, a few ulps at most from <see cref="LogNdtrSingle" />; NaN for NaN.</returns>
    internal static double FastLogNdtr(double a)
    {
        if (!(a > -20.0))
            return FastLogNdtrSeries(a);
        double x = a / Sqrt2;
        if (a > 6.0)
            return -(0.5 * Erf.FastErfcNonNegative(Math.Abs(x)));
        double ndtr;
        if (x < -(1.0 / Sqrt2))
            ndtr = 0.5 * Erf.FastErfcNonNegative(Math.Abs(x));
        else if (x < 1.0 / Sqrt2)
            ndtr = 0.5 + 0.5 * Erf.FastErfSmall(x);
        else
            ndtr = 1.0 - 0.5 * Erf.FastErfcNonNegative(Math.Abs(x));
        return VectorMath.Log(ndtr);
    }

    /// <summary>
    ///     <see cref="LogNdtrSingle" />'s asymptotic series for <c>a ≤ -20</c> (and NaN), with
    ///     <see cref="VectorMath.Log(double)" /> for <see cref="Math.Log(double)" /> and <see cref="HalfLogTwoPi" /> for
    ///     <c>0.5·log(2π)</c>: the fast path's form, independent of the platform's C runtime.
    /// </summary>
    /// <param name="a">The argument, at most -20 or NaN.</param>
    /// <returns><c>log Φ(a)</c> from the series; NaN for NaN, <c>-∞</c> for <c>-∞</c>.</returns>
    private static double FastLogNdtrSeries(double a)
    {
        double logLhs = -0.5 * a * a - VectorMath.Log(-a) - HalfLogTwoPi;
        double lastTotal = 0.0;
        double rightHandSide = 1.0;
        double numerator = 1.0;
        double denomFactor = 1.0;
        double denomCons = 1.0 / (a * a);
        int sign = 1;
        int i = 0;
        while (Math.Abs(lastTotal - rightHandSide) > MachineEpsilon)
        {
            i += 1;
            lastTotal = rightHandSide;
            sign = -sign;
            denomFactor *= denomCons;
            numerator *= 2 * i - 1;
            rightHandSide += sign * numerator * denomFactor;
        }
        return logLhs + VectorMath.Log(rightHandSide);
    }

    /// <summary><c>ln 0.075</c>: below it a fast-math quantile comes from AS241's lower tail (<c>p = e^y &lt; 0.075</c>).</summary>
    private const double As241LowerLog = -2.5902671654458267;

    /// <summary><c>ln 0.925</c>: above it a fast-math quantile comes from AS241's upper tail; between, from its central form.</summary>
    private const double As241UpperLog = -0.0779615414697118;

    /// <summary>
    ///     The smallest log probability AS241 serves in the fast path (<c>ln 10^-300</c> is -690.78): AS241's far-tail
    ///     approximation is fitted for probabilities down to about 10^-300; below this an element is solved by Newton's
    ///     method (<see cref="FastNdtriExpNewton" />).
    /// </summary>
    private const double As241MinLog = -690.0;

    /// <summary>AS241's central numerator coefficient of <c>r^7</c> (<c>p</c> within 0.425 of 0.5, <c>r = 0.180625 - q²</c>).</summary>
    private const double CentralA7 = 2.5090809287301226727e+3;
    /// <summary>AS241's central numerator coefficient of <c>r^6</c>.</summary>
    private const double CentralA6 = 3.3430575583588128105e+4;
    /// <summary>AS241's central numerator coefficient of <c>r^5</c>.</summary>
    private const double CentralA5 = 6.7265770927008700853e+4;
    /// <summary>AS241's central numerator coefficient of <c>r^4</c>.</summary>
    private const double CentralA4 = 4.5921953931549871457e+4;
    /// <summary>AS241's central numerator coefficient of <c>r^3</c>.</summary>
    private const double CentralA3 = 1.3731693765509461125e+4;
    /// <summary>AS241's central numerator coefficient of <c>r^2</c>.</summary>
    private const double CentralA2 = 1.9715909503065514427e+3;
    /// <summary>AS241's central numerator coefficient of <c>r</c>.</summary>
    private const double CentralA1 = 1.3314166789178437745e+2;
    /// <summary>AS241's central numerator constant term.</summary>
    private const double CentralA0 = 3.3871328727963666080e+0;
    /// <summary>AS241's central denominator coefficient of <c>r^7</c>.</summary>
    private const double CentralB7 = 5.2264952788528545610e+3;
    /// <summary>AS241's central denominator coefficient of <c>r^6</c>.</summary>
    private const double CentralB6 = 2.8729085735721942674e+4;
    /// <summary>AS241's central denominator coefficient of <c>r^5</c>.</summary>
    private const double CentralB5 = 3.9307895800092710610e+4;
    /// <summary>AS241's central denominator coefficient of <c>r^4</c>.</summary>
    private const double CentralB4 = 2.1213794301586595867e+4;
    /// <summary>AS241's central denominator coefficient of <c>r^3</c>.</summary>
    private const double CentralB3 = 5.3941960214247511077e+3;
    /// <summary>AS241's central denominator coefficient of <c>r^2</c>.</summary>
    private const double CentralB2 = 6.8718700749205790830e+2;
    /// <summary>AS241's central denominator coefficient of <c>r</c> (the constant term is 1).</summary>
    private const double CentralB1 = 4.2313330701600911252e+1;

    /// <summary>AS241's near-tail numerator coefficient of <c>r^7</c> (<c>r = sqrt(-ln min(p, 1 - p)) - 1.6</c>, at most 5 before the shift).</summary>
    private const double NearA7 = 7.74545014278341407640e-4;
    /// <summary>AS241's near-tail numerator coefficient of <c>r^6</c>.</summary>
    private const double NearA6 = 2.27238449892691845833e-2;
    /// <summary>AS241's near-tail numerator coefficient of <c>r^5</c>.</summary>
    private const double NearA5 = 2.41780725177450611770e-1;
    /// <summary>AS241's near-tail numerator coefficient of <c>r^4</c>.</summary>
    private const double NearA4 = 1.27045825245236838258e+0;
    /// <summary>AS241's near-tail numerator coefficient of <c>r^3</c>.</summary>
    private const double NearA3 = 3.64784832476320460504e+0;
    /// <summary>AS241's near-tail numerator coefficient of <c>r^2</c>.</summary>
    private const double NearA2 = 5.76949722146069140550e+0;
    /// <summary>AS241's near-tail numerator coefficient of <c>r</c>.</summary>
    private const double NearA1 = 4.63033784615654529590e+0;
    /// <summary>AS241's near-tail numerator constant term.</summary>
    private const double NearA0 = 1.42343711074968357734e+0;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^7</c>.</summary>
    private const double NearB7 = 1.05075007164441684324e-9;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^6</c>.</summary>
    private const double NearB6 = 5.47593808499534494600e-4;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^5</c>.</summary>
    private const double NearB5 = 1.51986665636164571966e-2;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^4</c>.</summary>
    private const double NearB4 = 1.48103976427480074590e-1;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^3</c>.</summary>
    private const double NearB3 = 6.89767334985100004550e-1;
    /// <summary>AS241's near-tail denominator coefficient of <c>r^2</c>.</summary>
    private const double NearB2 = 1.67638483018380384940e+0;
    /// <summary>AS241's near-tail denominator coefficient of <c>r</c> (the constant term is 1).</summary>
    private const double NearB1 = 2.05319162663775882187e+0;

    /// <summary>AS241's far-tail numerator coefficient of <c>r^7</c> (<c>r = sqrt(-ln min(p, 1 - p)) - 5</c>, above 5 before the shift).</summary>
    private const double FarA7 = 2.01033439929228813265e-7;
    /// <summary>AS241's far-tail numerator coefficient of <c>r^6</c>.</summary>
    private const double FarA6 = 2.71155556874348757815e-5;
    /// <summary>AS241's far-tail numerator coefficient of <c>r^5</c>.</summary>
    private const double FarA5 = 1.24266094738807843860e-3;
    /// <summary>AS241's far-tail numerator coefficient of <c>r^4</c>.</summary>
    private const double FarA4 = 2.65321895265761230930e-2;
    /// <summary>AS241's far-tail numerator coefficient of <c>r^3</c>.</summary>
    private const double FarA3 = 2.96560571828504891230e-1;
    /// <summary>AS241's far-tail numerator coefficient of <c>r^2</c>.</summary>
    private const double FarA2 = 1.78482653991729133580e+0;
    /// <summary>AS241's far-tail numerator coefficient of <c>r</c>.</summary>
    private const double FarA1 = 5.46378491116411436990e+0;
    /// <summary>AS241's far-tail numerator constant term.</summary>
    private const double FarA0 = 6.65790464350110377720e+0;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^7</c>.</summary>
    private const double FarB7 = 2.04426310338993978564e-15;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^6</c>.</summary>
    private const double FarB6 = 1.42151175831644588870e-7;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^5</c>.</summary>
    private const double FarB5 = 1.84631831751005468180e-5;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^4</c>.</summary>
    private const double FarB4 = 7.86869131145613259100e-4;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^3</c>.</summary>
    private const double FarB3 = 1.48753612908506148525e-2;
    /// <summary>AS241's far-tail denominator coefficient of <c>r^2</c>.</summary>
    private const double FarB2 = 1.36929880922735805310e-1;
    /// <summary>AS241's far-tail denominator coefficient of <c>r</c> (the constant term is 1).</summary>
    private const double FarB1 = 5.99832206555887937690e-1;

    /// <summary>
    ///     The fast-math <see cref="NdtriExp(ReadOnlySpan{double}, Span{double})" />: the standard normal quantile of
    ///     <c>e^y</c> for every element, from Wichura's AS241 (Applied Statistics 37(3), 1988, "The Percentage Points of the
    ///     Normal Distribution"; the coefficients as CPython's <c>statistics.NormalDist.inv_cdf</c> carries them) instead of
    ///     Optuna's Newton iteration.
    /// </summary>
    /// <param name="y">The log probabilities, each at most 0.</param>
    /// <param name="x">Receives one quantile per element of <paramref name="y" />; at least as long, not overlapping it.</param>
    /// <exception cref="ArgumentException"><paramref name="x" /> is shorter than <paramref name="y" />.</exception>
    /// <remarks>
    ///     <para>
    ///         <b>Why.</b> The default solve takes about five global Newton steps, each a <c>log Φ</c> (the C library's
    ///         <c>erfc</c> with two exponentials, then a logarithm) and an exponential per element: about 48 ns per element and
    ///         step on worker2, and about a tenth of a TPE study. AS241 needs, per element, one square root and one degree-7
    ///         rational function in the tails (<c>r = sqrt(-y)</c> on the lower one, no logarithm at all; on the upper one
    ///         <c>sqrt(-log(-expm1(y)))</c>) or one exponential and one rational function in the center, and has the
    ///         accuracy the Newton solve reaches (about 1e-16 relative).
    ///     </para>
    ///     <para>
    ///         <b>Branches, by <c>y</c>:</b> below <c>ln 0.075</c> the lower tail (negated); up to <c>ln 0.925</c> the central
    ///         form in <c>q = e^y - 0.5</c>; above, the upper tail in <c>1 - p = -expm1(y)</c>; each tail with AS241's near
    ///         set up to <c>r = 5</c> and its far set beyond. Below <see cref="As241MinLog" /> (and for NaN) an element goes
    ///         through <see cref="FastNdtriExpNewton" />. A <c>y</c> of 0 or above gives NaN, as the default solve does.
    ///     </para>
    ///     <para>
    ///         <b>Deterministic.</b> <see cref="VectorMath.Exp(double)" />, <see cref="VectorMath.Log(double)" />, IEEE square
    ///         roots, and <see cref="MathUtil.Expm1" /> (managed: NumSharp's port of <c>s_expm1.c</c> in the upper tail's
    ///         range), each vector lane equal to the scalar twin <see cref="FastNdtriExp(double)" />.
    ///     </para>
    /// </remarks>
    internal static void FastNdtriExp(ReadOnlySpan<double> y, Span<double> x)
    {
        int n = y.Length;
        if (x.Length < n)
            throw new ArgumentException("The quantile buffer is shorter than its input.", nameof(x));
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
        {
            // Vector path: whole vectors; each element's quantile depends on that element alone.
            int width = System.Numerics.Vector<double>.Count;
            ref double source = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y);
            ref double target = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(x);
            for (; i <= n - width; i += width)
                System.Numerics.Vector.StoreUnsafe(FastNdtriExp(System.Numerics.Vector.LoadUnsafe(ref source, (nuint)i)), ref target, (nuint)i);
        }
        // Scalar path: the elements after the last whole vector, or every element without vector hardware.
        for (; i < n; i++)
            x[i] = FastNdtriExp(y[i]);
    }

    /// <summary>
    ///     AS241's quantile of <c>e^y</c> for every lane (see <see cref="FastNdtriExp(ReadOnlySpan{double}, Span{double})" />).
    /// </summary>
    /// <param name="y">The log probabilities, one per lane.</param>
    /// <returns>The quantiles, each lane bit for bit <see cref="FastNdtriExp(double)" /> of that lane.</returns>
    /// <remarks>
    ///     Each branch is evaluated only when a lane takes it and selected into those lanes; a vector holding a lane below
    ///     <see cref="As241MinLog" /> or NaN goes lane by lane through the scalar twin. The upper tail's <c>1 - p</c> is
    ///     <see cref="MathUtil.Expm1" /> lane by lane (the other lanes get 1, whose logarithm is never used). Call it only
    ///     where <see cref="System.Numerics.Vector.IsHardwareAccelerated" /> holds.
    /// </remarks>
    private static System.Numerics.Vector<double> FastNdtriExp(System.Numerics.Vector<double> y)
    {
        int width = System.Numerics.Vector<double>.Count;
        if (!System.Numerics.Vector.GreaterThanOrEqualAll(y, new System.Numerics.Vector<double>(As241MinLog)))
        {
            Span<double> lanes = stackalloc double[width];
            for (int lane = 0; lane < width; lane++)
                lanes[lane] = FastNdtriExp(y[lane]);
            return new System.Numerics.Vector<double>(lanes);
        }

        System.Numerics.Vector<long> lower = System.Numerics.Vector.LessThan(y, new System.Numerics.Vector<double>(As241LowerLog));
        System.Numerics.Vector<long> upper = System.Numerics.Vector.GreaterThan(y, new System.Numerics.Vector<double>(As241UpperLog));
        System.Numerics.Vector<long> central = ~(lower | upper);
        System.Numerics.Vector<double> result = System.Numerics.Vector<double>.Zero;

        if (!System.Numerics.Vector.EqualsAll(central, System.Numerics.Vector<long>.Zero))
        {
            System.Numerics.Vector<double> q = VectorMath.Exp(y) - new System.Numerics.Vector<double>(0.5);
            System.Numerics.Vector<double> r = new System.Numerics.Vector<double>(0.180625) - q * q;
            System.Numerics.Vector<double> num = new System.Numerics.Vector<double>(CentralA7);
            num = num * r + new System.Numerics.Vector<double>(CentralA6);
            num = num * r + new System.Numerics.Vector<double>(CentralA5);
            num = num * r + new System.Numerics.Vector<double>(CentralA4);
            num = num * r + new System.Numerics.Vector<double>(CentralA3);
            num = num * r + new System.Numerics.Vector<double>(CentralA2);
            num = num * r + new System.Numerics.Vector<double>(CentralA1);
            num = (num * r + new System.Numerics.Vector<double>(CentralA0)) * q;
            System.Numerics.Vector<double> den = new System.Numerics.Vector<double>(CentralB7);
            den = den * r + new System.Numerics.Vector<double>(CentralB6);
            den = den * r + new System.Numerics.Vector<double>(CentralB5);
            den = den * r + new System.Numerics.Vector<double>(CentralB4);
            den = den * r + new System.Numerics.Vector<double>(CentralB3);
            den = den * r + new System.Numerics.Vector<double>(CentralB2);
            den = den * r + new System.Numerics.Vector<double>(CentralB1);
            den = den * r + System.Numerics.Vector<double>.One;
            result = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(central), num / den, result);
        }

        System.Numerics.Vector<long> tails = lower | upper;
        if (!System.Numerics.Vector.EqualsAll(tails, System.Numerics.Vector<long>.Zero))
        {
            // r = sqrt(-ln p) on the lower tail, sqrt(-ln(1 - p)) on the upper one.
            System.Numerics.Vector<double> r = System.Numerics.Vector.SquareRoot(-y);
            if (!System.Numerics.Vector.EqualsAll(upper, System.Numerics.Vector<long>.Zero))
            {
                Span<double> oneMinusP = stackalloc double[width];
                for (int lane = 0; lane < width; lane++)
                    oneMinusP[lane] = upper[lane] != 0 ? -MathUtil.Expm1(y[lane]) : 1.0;
                System.Numerics.Vector<double> upperR = System.Numerics.Vector.SquareRoot(-VectorMath.Log(new System.Numerics.Vector<double>(oneMinusP)));
                r = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(upper), upperR, r);
            }
            System.Numerics.Vector<double> magnitude = As241Tail(r);
            result = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(lower), -magnitude, result);
            result = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(upper), magnitude, result);
        }
        return result;
    }

    /// <summary>
    ///     AS241's tail quantile magnitude for every lane: the near set (<c>r ≤ 5</c>, in <c>r - 1.6</c>) or the far set (in
    ///     <c>r - 5</c>), each evaluated only when a lane takes it.
    /// </summary>
    /// <param name="r">The lanes' <c>sqrt(-ln min(p, 1 - p))</c>.</param>
    /// <returns>Each lane's quantile magnitude, bit for bit <see cref="As241Tail(double)" />.</returns>
    private static System.Numerics.Vector<double> As241Tail(System.Numerics.Vector<double> r)
    {
        System.Numerics.Vector<long> near = System.Numerics.Vector.LessThanOrEqual(r, new System.Numerics.Vector<double>(5.0));
        System.Numerics.Vector<double> result = System.Numerics.Vector<double>.Zero;
        if (!System.Numerics.Vector.EqualsAll(near, System.Numerics.Vector<long>.Zero))
        {
            System.Numerics.Vector<double> t = r - new System.Numerics.Vector<double>(1.6);
            System.Numerics.Vector<double> num = new System.Numerics.Vector<double>(NearA7);
            num = num * t + new System.Numerics.Vector<double>(NearA6);
            num = num * t + new System.Numerics.Vector<double>(NearA5);
            num = num * t + new System.Numerics.Vector<double>(NearA4);
            num = num * t + new System.Numerics.Vector<double>(NearA3);
            num = num * t + new System.Numerics.Vector<double>(NearA2);
            num = num * t + new System.Numerics.Vector<double>(NearA1);
            num = num * t + new System.Numerics.Vector<double>(NearA0);
            System.Numerics.Vector<double> den = new System.Numerics.Vector<double>(NearB7);
            den = den * t + new System.Numerics.Vector<double>(NearB6);
            den = den * t + new System.Numerics.Vector<double>(NearB5);
            den = den * t + new System.Numerics.Vector<double>(NearB4);
            den = den * t + new System.Numerics.Vector<double>(NearB3);
            den = den * t + new System.Numerics.Vector<double>(NearB2);
            den = den * t + new System.Numerics.Vector<double>(NearB1);
            den = den * t + System.Numerics.Vector<double>.One;
            result = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(near), num / den, result);
        }
        System.Numerics.Vector<long> far = ~near;
        if (!System.Numerics.Vector.EqualsAll(far, System.Numerics.Vector<long>.Zero))
        {
            System.Numerics.Vector<double> t = r - new System.Numerics.Vector<double>(5.0);
            System.Numerics.Vector<double> num = new System.Numerics.Vector<double>(FarA7);
            num = num * t + new System.Numerics.Vector<double>(FarA6);
            num = num * t + new System.Numerics.Vector<double>(FarA5);
            num = num * t + new System.Numerics.Vector<double>(FarA4);
            num = num * t + new System.Numerics.Vector<double>(FarA3);
            num = num * t + new System.Numerics.Vector<double>(FarA2);
            num = num * t + new System.Numerics.Vector<double>(FarA1);
            num = num * t + new System.Numerics.Vector<double>(FarA0);
            System.Numerics.Vector<double> den = new System.Numerics.Vector<double>(FarB7);
            den = den * t + new System.Numerics.Vector<double>(FarB6);
            den = den * t + new System.Numerics.Vector<double>(FarB5);
            den = den * t + new System.Numerics.Vector<double>(FarB4);
            den = den * t + new System.Numerics.Vector<double>(FarB3);
            den = den * t + new System.Numerics.Vector<double>(FarB2);
            den = den * t + new System.Numerics.Vector<double>(FarB1);
            den = den * t + System.Numerics.Vector<double>.One;
            result = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.AsVectorDouble(far), num / den, result);
        }
        return result;
    }

    /// <summary>
    ///     The scalar twin of <see cref="FastNdtriExp(System.Numerics.Vector{double})" />: the same branch and the same
    ///     operations in the same order for one log probability.
    /// </summary>
    /// <param name="y">The log probability.</param>
    /// <returns>The standard normal quantile of <c>e^y</c>; NaN for NaN and for <c>y ≥ 0</c>.</returns>
    internal static double FastNdtriExp(double y)
    {
        if (!(y >= As241MinLog))
            return double.IsNaN(y) ? y : FastNdtriExpNewton(y);
        if (y < As241LowerLog)
            return -As241Tail(Math.Sqrt(-y));
        if (y <= As241UpperLog)
        {
            double q = VectorMath.Exp(y) - 0.5;
            double r = 0.180625 - q * q;
            double num = CentralA7;
            num = num * r + CentralA6;
            num = num * r + CentralA5;
            num = num * r + CentralA4;
            num = num * r + CentralA3;
            num = num * r + CentralA2;
            num = num * r + CentralA1;
            num = (num * r + CentralA0) * q;
            double den = CentralB7;
            den = den * r + CentralB6;
            den = den * r + CentralB5;
            den = den * r + CentralB4;
            den = den * r + CentralB3;
            den = den * r + CentralB2;
            den = den * r + CentralB1;
            den = den * r + 1.0;
            return num / den;
        }
        return As241Tail(Math.Sqrt(-VectorMath.Log(-MathUtil.Expm1(y))));
    }

    /// <summary>The scalar twin of <see cref="As241Tail(System.Numerics.Vector{double})" />.</summary>
    /// <param name="r">The value's <c>sqrt(-ln min(p, 1 - p))</c>.</param>
    /// <returns>The quantile magnitude, bit for bit a vector lane's.</returns>
    private static double As241Tail(double r)
    {
        double num, den;
        if (r <= 5.0)
        {
            double t = r - 1.6;
            num = NearA7;
            num = num * t + NearA6;
            num = num * t + NearA5;
            num = num * t + NearA4;
            num = num * t + NearA3;
            num = num * t + NearA2;
            num = num * t + NearA1;
            num = num * t + NearA0;
            den = NearB7;
            den = den * t + NearB6;
            den = den * t + NearB5;
            den = den * t + NearB4;
            den = den * t + NearB3;
            den = den * t + NearB2;
            den = den * t + NearB1;
            den = den * t + 1.0;
        }
        else
        {
            double t = r - 5.0;
            num = FarA7;
            num = num * t + FarA6;
            num = num * t + FarA5;
            num = num * t + FarA4;
            num = num * t + FarA3;
            num = num * t + FarA2;
            num = num * t + FarA1;
            num = num * t + FarA0;
            den = FarB7;
            den = den * t + FarB6;
            den = den * t + FarB5;
            den = den * t + FarB4;
            den = den * t + FarB3;
            den = den * t + FarB2;
            den = den * t + FarB1;
            den = den * t + 1.0;
        }
        return num / den;
    }

    /// <summary>
    ///     The fast path's quantile for a log probability below <see cref="As241MinLog" /> (deeper than AS241's fitted
    ///     range): Newton's method on this element alone, from the default solve's initial guess for <c>y &lt; -5</c>, with
    ///     <see cref="FastLogNdtr(double)" /> and <see cref="VectorMath.Exp(double)" />.
    /// </summary>
    /// <param name="y">The log probability, below -690 (or <c>-∞</c>).</param>
    /// <returns>The quantile, to <c>|dx| &lt; 1e-8·|x|</c> as the default solve; NaN for <c>-∞</c> after 100 steps, as the default.</returns>
    private static double FastNdtriExpNewton(double y)
    {
        double x = -Math.Sqrt(-2.0 * (y + NormPdfLogC));
        for (int iter = 0; iter < 100; iter++)
        {
            double logNdtrX = FastLogNdtr(x);
            double logNormPdfX = -0.5 * (x * x) - NormPdfLogC;
            double dx = (logNdtrX - y) * VectorMath.Exp(logNdtrX - logNormPdfX);
            x -= dx;
            if (Math.Abs(dx) < 1e-8 * Math.Abs(x))
                break;
        }
        return x;
    }

    /// <summary>Python <c>_log_diff(log_p, log_q) = log_p + log1p(-exp(log_q - log_p))</c>.</summary>
    /// <param name="logP">The logarithm of the first term in a log-space subtraction.</param>
    /// <param name="logQ">The logarithm of the positive quantity to subtract from the first.</param>
    /// <returns>The logarithm of exp(logP) minus exp(logQ).</returns>
    private static double LogDiff(double logP, double logQ) => logP + MathUtil.Log1p(-Math.Exp(logQ - logP));

    /// <summary>
    ///     Python <c>_log_gauss_mass(a, b)</c> — log of the Gaussian probability mass in the
    ///     interval <c>[a, b]</c>. Element-wise over 1-D arrays.
    /// </summary>
    /// <param name="a">The standardized lower truncation bound for each interval.</param>
    /// <param name="b">The standardized upper truncation bound for each interval.</param>
    /// <returns>The log standard-normal probability mass inside each corresponding interval.</returns>
    internal static double[] LogGaussMass(double[] a, double[] b)
    {
        var outArr = new double[a.Length];
        LogGaussMass(a, b, outArr);
        return outArr;
    }

    /// <summary>
    ///     <see cref="LogGaussMass(double[], double[])" /> into a caller's buffer, with every temporary rented from the
    ///     shared pool (Rustuna plan 13, item S6). TPE calls it with tens of thousands of elements per estimator, and the
    ///     array version's temporaries landed on the large-object heap each time.
    /// </summary>
    /// <param name="a">The standardized lower truncation bound for each interval.</param>
    /// <param name="b">The standardized upper truncation bound for each interval; as long as <paramref name="a" />.</param>
    /// <param name="result">Receives one log mass per interval; at least as long as <paramref name="a" />, every element written.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="b" /> or <paramref name="result" /> is shorter than <paramref name="a" />.</exception>
    /// <remarks>
    ///     Same values as the array version, element by element: the central elements are gathered in index order into
    ///     buffers of exactly the central count, so <see cref="Erf.ComputeArray(ReadOnlySpan{double}, Span{double})" />
    ///     picks its exact or vectorized path from the same count as before.
    /// </remarks>
    internal static void LogGaussMass(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
    {
        int n = a.Length;

        // case_left = b <= 0; case_right = a > 0; case_central = ~(left | right). NumPy assigns
        // left, then right (overwriting), then central — so a > 0 wins the left/right overlap.
        int[] centralBuffer = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(n, 1));
        double[] scratch = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(4 * n, 1));
        try
        {
            int central = 0;
            for (int i = 0; i < n; i++)
            {
                if (!(a[i] > 0.0) && !(b[i] <= 0.0))
                    centralBuffer[central++] = i;
            }

            if (central > 0)
            {
                // Four views of one rented buffer, each exactly the central count long.
                var ac = new Span<double>(scratch, 0, central);
                var negB = new Span<double>(scratch, central, central);
                var ndtrAc = new Span<double>(scratch, 2 * central, central);
                var ndtrNegB = new Span<double>(scratch, 3 * central, central);
                for (int k = 0; k < central; k++)
                {
                    ac[k] = a[centralBuffer[k]];
                    negB[k] = -b[centralBuffer[k]];
                }
                Ndtr(ac, ndtrAc);
                Ndtr(negB, ndtrNegB);
                for (int k = 0; k < central; k++)
                    result[centralBuffer[k]] = MathUtil.Log1p(-ndtrAc[k] - ndtrNegB[k]);
            }

            for (int i = 0; i < n; i++)
            {
                if (a[i] > 0.0)
                    // mass_case_right(a, b) = mass_case_left(-b, -a).
                    result[i] = LogDiff(LogNdtrSingle(-a[i]), LogNdtrSingle(-b[i]));
                else if (b[i] <= 0.0)
                    result[i] = LogDiff(LogNdtrSingle(b[i]), LogNdtrSingle(a[i]));
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(centralBuffer);
            System.Buffers.ArrayPool<double>.Shared.Return(scratch);
        }
    }

    // ------------------------------------------------------------------------------------------
    // Sampling half of _truncnorm.py (arrives with TPE, PORTING_PLAN Phase 2.8).
    // ------------------------------------------------------------------------------------------

    /// <summary>Python <c>_log_ndtr(a)</c> — the vectorized <c>frompyfunc(_log_ndtr_single)</c>.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>Elementwise log standard-normal cumulative probabilities.</returns>
    internal static double[] LogNdtr(double[] a)
    {
        var result = new double[a.Length];
        for (int i = 0; i < a.Length; i++)
            result[i] = LogNdtrSingle(a[i]);
        return result;
    }

    /// <summary>Python <c>_norm_logpdf(x) = -(x**2) / 2 - _norm_pdf_logC</c> (scalar; array <c>**2</c> == <c>x*x</c>).</summary>
    /// <param name="x">The scalar argument.</param>
    /// <returns>The logarithm of the standard-normal density.</returns>
    internal static double NormLogPdf(double x) => -(x * x) / 2.0 - NormPdfLogC;

    // Cephes ndtri (the inverse of the standard-normal CDF) — reference-quality (~1 ULP). The GP QMC
    // normal Sobol' sampler needs Φ⁻¹(u); torch computes it as erfinv(2u−1)·√2 (machine-accurate), and
    // cephes ndtri(u) reproduces that to ~1e-15 (rides only log/sqrt, which match NumPy bit-for-bit, and
    // deterministic multiply-adds). See OptunaSharp.Gp.Qmc (PORTING_PLAN Phase 3.2 part 3e-3).
    private const double NdtriS2Pi = 2.50662827463100050242e0;  // sqrt(2π)
    private const double NdtriExpMinus2 = 0.13533528323661269189;  // exp(-2)

    private static readonly double[] NdtriP0 =
        { -5.99633501014107895267e1, 9.80010754185999661536e1, -5.66762857469070293439e1, 1.39312609387279679503e1, -1.23916583867381258016e0 };
    private static readonly double[] NdtriQ0 =
        { 1.95448858338141759834e0, 4.67627912898881538453e0, 8.63602421390890590575e1, -2.25462687854119370527e2, 2.00260212380060660359e2, -8.20372256168333339912e1, 1.59056225126211695515e1, -1.18331621121330003142e0 };
    private static readonly double[] NdtriP1 =
        { 4.05544892305962419923e0, 3.15251094599893866154e1, 5.71628192246421288162e1, 4.40805073893200834700e1, 1.46849561928858024014e1, 2.18663306850790267539e0, -1.40256079171354495875e-1, -3.50424626827848203418e-2, -8.57456785154685413611e-4 };
    private static readonly double[] NdtriQ1 =
        { 1.57799883256466749731e1, 4.53907635128879210584e1, 4.13172038254672030440e1, 1.50425385692907503408e1, 2.50464946208309415979e0, -1.42182922854787788574e-1, -3.80806407691578277194e-2, -9.33259480895457427372e-4 };
    private static readonly double[] NdtriP2 =
        { 3.23774891776946035970e0, 6.91522889068984211695e0, 3.93881025292474443415e0, 1.33303460815807542389e0, 2.01485389549179081538e-1, 1.23716634817820021358e-2, 3.01581553508235416007e-4, 2.65806974686737550832e-6, 6.23974539184983293730e-9 };
    private static readonly double[] NdtriQ2 =
        { 6.02427039364742014255e0, 3.67983563856160859403e0, 1.37702099489081330271e0, 2.16236993594496635890e-1, 1.34204006088543189037e-2, 3.28014464682127739104e-4, 2.89247864745380683936e-6, 6.79019408009981274425e-9 };

    /// <summary>
    ///     Cephes <c>ndtri(y0)</c> — <c>Φ⁻¹(y0)</c>, the argument whose standard-normal CDF equals
    ///     <paramref name="y0" /> (three rational-approximation regions). <c>ndtri(0) = −∞</c>,
    ///     <c>ndtri(1) = +∞</c>.
    /// </summary>
    /// <param name="y0">The probability whose standard-normal quantile is requested.</param>
    /// <returns>The standard-normal quantile for the supplied probability.</returns>
    internal static double Ndtri(double y0)
    {
        if (y0 <= 0.0)
            return double.NegativeInfinity;
        if (y0 >= 1.0)
            return double.PositiveInfinity;

        int code = 1;
        double y = y0;
        if (y > 1.0 - NdtriExpMinus2)  // y0 > 1 - exp(-2)
        {
            y = 1.0 - y;
            code = 0;
        }
        if (y > NdtriExpMinus2)  // y in (exp(-2), 1 - exp(-2)) → central region
        {
            y -= 0.5;
            double y2 = y * y;
            double x0 = y + y * (y2 * Polevl(y2, NdtriP0) / P1evl(y2, NdtriQ0));
            return x0 * NdtriS2Pi;
        }

        double x = Math.Sqrt(-2.0 * Math.Log(y));
        double xInner = x - Math.Log(x) / x;
        double z = 1.0 / x;
        double x1 = x < 8.0
            ? z * Polevl(z, NdtriP1) / P1evl(z, NdtriQ1)
            : z * Polevl(z, NdtriP2) / P1evl(z, NdtriQ2);
        double result = xInner - x1;
        return code != 0 ? -result : result;
    }

    /// <summary>Cephes <c>polevl</c> — evaluate the polynomial with coefficients <paramref name="coef" /> (highest degree first).</summary>
    /// <param name="x">The scalar argument.</param>
    /// <param name="coef">Polynomial coefficients in descending-power order.</param>
    /// <returns>The value of the polynomial with the supplied coefficients.</returns>
    private static double Polevl(double x, double[] coef)
    {
        double ans = coef[0];
        for (int i = 1; i < coef.Length; i++)
            ans = ans * x + coef[i];
        return ans;
    }

    /// <summary>Cephes <c>p1evl</c> — same as <see cref="Polevl" /> but with an implicit leading coefficient of 1.</summary>
    /// <param name="x">The scalar argument.</param>
    /// <param name="coef">Polynomial coefficients in descending-power order.</param>
    /// <returns>The value of the polynomial with an implicit leading coefficient of one.</returns>
    private static double P1evl(double x, double[] coef)
    {
        double ans = x + coef[0];
        for (int i = 1; i < coef.Length; i++)
            ans = ans * x + coef[i];
        return ans;
    }

    /// <summary>
    ///     Python <c>_ndtri_exp(y)</c> — the Newton iteration returning <c>x</c> with
    ///     <c>y == log_ndtr(x)</c>. Operates element-wise but iterates globally (all elements step
    ///     together, break when every element's update satisfies <c>|dx| &lt; 1e-8 |x|</c>), exactly
    ///     as NumPy's whole-array loop does.
    /// </summary>
    /// <param name="y">The second numerical input, aligned with the first input where both are sequences.</param>
    /// <returns>Standard-normal quantiles evaluated from log probabilities.</returns>
    internal static double[] NdtriExp(double[] y)
    {
        var x = new double[y.Length];
        NdtriExp(y, x);
        return x;
    }

    /// <summary>
    ///     <see cref="NdtriExp(double[])" /> into a caller's buffer, with its working arrays rented from the shared pool
    ///     (2026-12-07 perf pass): the same iteration, element for element and step for step.
    /// </summary>
    /// <param name="y">The log probabilities; the iteration runs over exactly these elements.</param>
    /// <param name="x">Receives one quantile per element of <paramref name="y" />; at least as long, not overlapping it.</param>
    /// <exception cref="IndexOutOfRangeException"><paramref name="x" /> is shorter than <paramref name="y" />.</exception>
    /// <remarks>
    ///     <para>
    ///         Each Newton step used to evaluate <c>log_ndtr</c> of the whole array into a new array before the update loop,
    ///         one allocation per step (TPE's candidate sampling takes about five steps over 144 elements per ask). The
    ///         update of element <c>i</c> reads only <c>x[i]</c>, <c>z[i]</c> and its own <c>log_ndtr(x[i])</c>, and when
    ///         the loop reaches element <c>i</c> no update of this step has touched <c>x[i]</c> yet, so evaluating
    ///         <see cref="LogNdtrSingle" /> there gives the very value the array held. The convergence test is still the
    ///         conjunction over every element of the step, so every element takes the same number of steps as before.
    ///     </para>
    ///     <para>
    ///         <b>Fast math (opt-in, <see cref="OptunaSharp.FastMath" />; 2026-12-08 perf pass).</b> With the switch on (read
    ///         once per call) no Newton iteration runs: every element's quantile comes from Wichura's AS241 rational
    ///         approximations of the normal quantile (accurate to about 1e-16 relative, the accuracy the Newton solve
    ///         reaches), a vector of elements at a time (<see cref="FastNdtriExp(ReadOnlySpan{double}, Span{double})" />).
    ///         Each element's result depends on that element alone, and the scalar twin gives a vector lane's bits, so a
    ///         fast-math result is the same on every vector width.
    ///     </para>
    /// </remarks>
    internal static void NdtriExp(ReadOnlySpan<double> y, Span<double> x)
    {
        // The fast-math switch (read once): AS241's closed forms, element by element, instead of the Newton iteration.
        if (OptunaSharp.FastMath.Enabled)
        {
            FastNdtriExp(y, x);
            return;
        }
        int n = y.Length;
        double[] zBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n, 1));
        bool[] flippedBuffer = System.Buffers.ArrayPool<bool>.Shared.Rent(Math.Max(n, 1));
        try
        {
            var z = new Span<double>(zBuffer, 0, n);
            // A rented array keeps old contents, so every element is written: false unless flipped below.
            var flipped = new Span<bool>(flippedBuffer, 0, n);
            for (int i = 0; i < n; i++)
            {
                z[i] = y[i];
                flipped[i] = false;
                if (y[i] > -1e-2)
                {
                    // Flip the sign near zero for stability: z = log(-expm1(y)).
                    flipped[i] = true;
                    z[i] = Math.Log(-MathUtil.Expm1(y[i]));
                }
            }

            for (int i = 0; i < n; i++)
            {
                if (z[i] < -5.0)
                    x[i] = -Math.Sqrt(-2.0 * (z[i] + NormPdfLogC));
                else
                    x[i] = -NdtriExpApproxC * Math.Log(MathUtil.Expm1(-z[i]));
            }

            for (int iter = 0; iter < 100; iter++)
            {
                bool allConverged = true;
                for (int i = 0; i < n; i++)
                {
                    // log_ndtr(x) of this step, from x[i] before its update (see the remarks).
                    double logNdtrX = LogNdtrSingle(x[i]);
                    double x2 = x[i] * x[i];
                    double logNormPdfX = -0.5 * x2 - NormPdfLogC;
                    // exp(log_ndtr_x - log_norm_pdf_x) instead of ndtr/norm_pdf for numerical stability.
                    double dx = (logNdtrX - z[i]) * Math.Exp(logNdtrX - logNormPdfX);
                    x[i] -= dx;
                    if (!(Math.Abs(dx) < 1e-8 * Math.Abs(x[i])))
                        allConverged = false;
                }
                if (allConverged)
                    break;
            }

            for (int i = 0; i < n; i++)
            {
                if (flipped[i])
                    x[i] = -x[i];
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(zBuffer);
            System.Buffers.ArrayPool<bool>.Shared.Return(flippedBuffer);
        }
    }

    /// <summary>
    ///     Python <c>_truncnorm.ppf(q, a, b)</c> — the percent-point function of the truncated
    ///     standard normal on <c>[a, b]</c>. Inputs are same-length flattened arrays (the caller
    ///     broadcasts). <c>case_left</c> (<c>a &lt; 0</c>) and <c>case_right</c> are computed on
    ///     disjoint subsets for numerical stability, matching Optuna.
    /// </summary>
    /// <param name="q">The probabilities at which truncated-normal quantiles are requested.</param>
    /// <param name="a">The standardized lower truncation bound for each requested quantile.</param>
    /// <param name="b">The standardized upper truncation bound for each requested quantile.</param>
    /// <returns>The truncated-normal quantile at each supplied probability and interval.</returns>
    internal static double[] Ppf(double[] q, double[] a, double[] b)
    {
        var outArr = new double[q.Length];
        Ppf(q, a, b, outArr);
        return outArr;
    }

    /// <summary>
    ///     <see cref="Ppf(double[], double[], double[])" /> into a caller's buffer, every temporary rented from the shared
    ///     pool (2026-12-07 perf pass: TPE samples its candidates through it on every ask, and its index lists, subsets and
    ///     intermediate arrays were about a sixth of a 6-parameter TPE study's allocation).
    /// </summary>
    /// <param name="q">The probabilities at which truncated-normal quantiles are requested; their count is the call's length.</param>
    /// <param name="a">The standardized lower truncation bound for each requested quantile; at least as long as <paramref name="q" />.</param>
    /// <param name="b">The standardized upper truncation bound for each requested quantile; at least as long as <paramref name="q" />.</param>
    /// <param name="outArr">Receives one quantile per probability; at least as long as <paramref name="q" />, not overlapping the inputs.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="a" /> or <paramref name="b" /> is shorter than <paramref name="q" />.</exception>
    /// <exception cref="IndexOutOfRangeException"><paramref name="outArr" /> is shorter than <paramref name="q" />.</exception>
    /// <remarks>
    ///     The same values as the array version had: the log masses come from the span
    ///     <see cref="LogGaussMass(ReadOnlySpan{double}, ReadOnlySpan{double}, Span{double})" /> over exactly the call's
    ///     elements (the vectorized-<c>erf</c> switch sees the same count); each subset's <c>log_ndtr</c> of its bound, which
    ///     the array version took into an array of its own first, is the elementwise <see cref="LogNdtrSingle" /> of the
    ///     same element; and each subset still goes through one <see cref="NdtriExp(ReadOnlySpan{double}, Span{double})" />
    ///     call over exactly its elements in index order, so the global Newton iteration steps the same elements together.
    /// </remarks>
    internal static void Ppf(ReadOnlySpan<double> q, ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> outArr)
    {
        int n = q.Length;
        int rent = Math.Max(n, 1);
        // Three n-element grids in one rented buffer: the log masses, a subset's arguments and that subset's results.
        double[] work = System.Buffers.ArrayPool<double>.Shared.Rent(3 * rent);
        // The two subsets' element indices, each in index order (the order NumPy's boolean masks select them in).
        int[] leftIdx = System.Buffers.ArrayPool<int>.Shared.Rent(rent);
        int[] rightIdx = System.Buffers.ArrayPool<int>.Shared.Rent(rent);
        try
        {
            var logMass = new Span<double>(work, 0, n);
            LogGaussMass(a.Slice(0, n), b.Slice(0, n), logMass);

            int leftCount = 0, rightCount = 0;
            for (int i = 0; i < n; i++)
            {
                if (a[i] < 0.0)
                    leftIdx[leftCount++] = i;
                else
                    rightIdx[rightCount++] = i;
            }

            if (leftCount > 0)
            {
                // ppf_left: _ndtri_exp(_log_sum(_log_ndtr(a), log(q) + log_mass)).
                var arg = new Span<double>(work, rent, leftCount);
                var res = new Span<double>(work, 2 * rent, leftCount);
                for (int k = 0; k < leftCount; k++)
                {
                    int i = leftIdx[k];
                    arg[k] = MathUtil.LogAddExp(LogNdtrSingle(a[i]), Math.Log(q[i]) + logMass[i]);
                }
                NdtriExp(arg, res);
                for (int k = 0; k < leftCount; k++)
                    outArr[leftIdx[k]] = res[k];
            }

            if (rightCount > 0)
            {
                // ppf_right: -_ndtri_exp(_log_sum(_log_ndtr(-b), log1p(-q) + log_mass)).
                var arg = new Span<double>(work, rent, rightCount);
                var res = new Span<double>(work, 2 * rent, rightCount);
                for (int k = 0; k < rightCount; k++)
                {
                    int i = rightIdx[k];
                    arg[k] = MathUtil.LogAddExp(LogNdtrSingle(-b[i]), MathUtil.Log1p(-q[i]) + logMass[i]);
                }
                NdtriExp(arg, res);
                for (int k = 0; k < rightCount; k++)
                    outArr[rightIdx[k]] = -res[k];
            }

            // out[q == 0] = a; out[q == 1] = b; out[a == b] = nan (applied sequentially, in this order).
            for (int i = 0; i < n; i++)
            {
                if (q[i] == 0.0)
                    outArr[i] = a[i];
                if (q[i] == 1.0)
                    outArr[i] = b[i];
                if (a[i] == b[i])
                    outArr[i] = double.NaN;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(work);
            System.Buffers.ArrayPool<int>.Shared.Return(leftIdx);
            System.Buffers.ArrayPool<int>.Shared.Return(rightIdx);
        }
    }
}
