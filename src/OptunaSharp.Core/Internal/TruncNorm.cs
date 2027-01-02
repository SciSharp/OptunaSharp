using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.Intrinsics;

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

    // The array CDF uses erf even in the tails, unlike NdtrSingle. Both erf paths
    // return exactly -1 at x <= -6, including -infinity. The wider cutoff avoids
    // doing the division just to test it. Keep log1p's sign for two zero tails.
    private static readonly double FullLogMass = MathUtil.Log1p(-0.0);

    /// <summary>Computes the logarithm of the normal mass across zero by removing both exterior tails.</summary>
    /// <param name="a">Standardized lower bound on the nonpositive side.</param>
    /// <param name="b">Standardized upper bound on the positive side.</param>
    /// <returns>Log probability of the central interval.</returns>
    private static double CentralLogMass(double a, double b)
    {
        double left = a <= -9.0 ? 0.0 : 0.5 + 0.5 * Erf.Compute(a / Sqrt2);
        // The original array stored -b before scaling. The .NET 10 JIT can fold
        // -b / Sqrt2 into b / -Sqrt2, which leaves the sign of a NaN unchanged.
        double negB = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(b) ^ long.MinValue);
        double right = negB <= -9.0 ? 0.0 : 0.5 + 0.5 * Erf.Compute(negB / Sqrt2);
        return MathUtil.Log1p(-left - right);
    }

    /// <summary>Chooses a tail or central calculation for one standard normal interval.</summary>
    /// <param name="lo">Lower standardized bound.</param>
    /// <param name="hi">Upper standardized bound.</param>
    /// <returns>Log probability between the bounds, using reflection for a positive lower bound.</returns>
    private static double ScalarLogMass(double lo, double hi)
        => lo > 0.0 ? LogDiff(LogNdtrSingle(-lo), LogNdtrSingle(-hi))
            : hi <= 0.0 ? LogDiff(LogNdtrSingle(hi), LogNdtrSingle(lo))
            : lo <= -9.0 && hi >= 9.0 ? FullLogMass : CentralLogMass(lo, hi);

    /// <summary>Python <c>_log_ndtr_single(a)</c>.</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <returns>The log standard-normal cumulative probability, evaluated stably in the tails.</returns>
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

    // Near zero solve for the complementary probability and flip the sign at the end.
    private const double FlipThreshold = -1e-2;

    /// <summary>Reflects probabilities close to one before the inverse normal calculation.</summary>
    /// <param name="y">Natural logarithm of the requested cumulative probability.</param>
    /// <returns>The log of the complementary probability near one, otherwise the original log probability.</returns>
    private static double StableLogProbability(double y) =>
        y > FlipThreshold ? Math.Log(-MathUtil.Expm1(y)) : y;

    /// <summary>Estimates the starting point for the inverse normal Newton iteration.</summary>
    /// <param name="z">Log probability after any tail reflection.</param>
    /// <returns>The initial quantile estimate, using a square-root approximation in the far tail.</returns>
    private static double InitialQuantile(double z) => z < -5.0
        ? -Math.Sqrt(-2.0 * (z + NormPdfLogC))
        : -NdtriExpApproxC * Math.Log(MathUtil.Expm1(-z));

    // Return the length of the prefix that can use an ordinary logarithm.
    /// <summary>Evaluates leading blocks of normal CDF values while all lanes can share a polynomial branch.</summary>
    /// <param name="x">Current quantile estimates.</param>
    /// <param name="cdfs">
    ///     Buffer for cumulative probabilities before taking logarithms. Only the returned prefix is valid.
    /// </param>
    /// <returns>Number of coordinates evaluated before a mixed block or scalar remainder.</returns>
    private static int ComputeCdfPrefix(ReadOnlySpan<double> x, Span<double> cdfs)
    {
        int i = 0;
        for (; i <= cdfs.Length - Vector<double>.Count; i += Vector<double>.Count)
        {
            var current = new Vector<double>(x[i..]);
            var scaled = current / new Vector<double>(Sqrt2);
            var abs = Vector.Abs(scaled);
            var half = new Vector<double>(0.5);
            Vector<double> cdf;
            if (Vector.LessThanAll(abs, new Vector<double>(0.84375))
                && Vector.GreaterThanOrEqualAll(abs, new Vector<double>(Erf.TinyBound)))
            {
                var ratio = Erf.SmallRatio(scaled);
                cdf = half + half * (scaled + scaled * ratio);
                // NdtrSingle switches to erfc at -1 (exclusive) and
                // +1 (inclusive). Preserve erfc's subtraction order.
                var cutoff = new Vector<double>(1.0 / Sqrt2);
                if (!Vector.LessThanAll(abs, cutoff))
                {
                    var tailCdf = half * (half - (abs * ratio + (abs - half)));
                    cdf = Vector.ConditionalSelect(Vector.LessThan(scaled, -cutoff), tailCdf, cdf);
                    cdf = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(scaled, cutoff),
                        Vector<double>.One - tailCdf, cdf);
                }
            }
            else if (Vector.GreaterThanOrEqualAll(abs, new Vector<double>(0.84375))
                     && Vector.LessThanAll(abs, new Vector<double>(1.25)))
            {
                var tailCdf = half * Erf.ErfcNearOne(abs);
                cdf = Vector.ConditionalSelect(Vector.LessThan(scaled, Vector<double>.Zero),
                    tailCdf, Vector<double>.One - tailCdf);
            }
            else
            {
                // Mixed lanes and tails can still share the log pass when LogNdtrSingle
                // uses Log(NdtrSingle(x)). Leave all other cases to the scalar loop.
                if (!Vector.GreaterThanAll(current, new Vector<double>(-20.0))
                    || !Vector.LessThanOrEqualAll(current, new Vector<double>(6.0)))
                    break;
                for (int lane = 0; lane < Vector<double>.Count; lane++)
                    cdfs[i + lane] = NdtrSingle(current[lane]);
                continue;
            }
            cdf.CopyTo(cdfs[i..]);
        }
        return i;
    }

    // The two likely polynomial ranges are only grouping hints. Recheck
    // the actual scaled arguments on every Newton step.
    /// <summary>
    ///     Groups log probabilities by approximation interval, refines the quantiles and restores input order.
    /// </summary>
    /// <param name="y">Input log probabilities, retained to undo tail reflection.</param>
    /// <param name="x">Work area for iterates and destination for the final quantiles in original order.</param>
    /// <param name="z">Scratch space for reflected log probabilities.</param>
    /// <param name="cdfs">Scratch space for normal CDF values and their logarithms.</param>
    /// <param name="order">Scratch indices mapping the grouped entries back to input positions.</param>
    private static void NdtriExpVectorized(ReadOnlySpan<double> y, Span<double> x,
        Span<double> z, Span<double> cdfs, Span<int> order)
    {
        int n = y.Length;
        int center = 0, tail = n;
        for (int i = 0; i < n; i++)
        {
            double p = StableLogProbability(y[i]);
            int j = p is > -2.1 and < -0.13 ? center++ : --tail;
            order[j] = i;
            z[j] = p;
            x[j] = InitialQuantile(p);
        }

        // Group arguments near |x / sqrt(2)| = 1 in the remaining
        // region. Each permutation carries the original destination.
        int nearOne = center;
        for (int j = center; j < n; j++)
        {
            if (z[j] is not (> -3.2 and < -2.22 or > -0.115 and < -0.04))
                continue;
            (order[j], order[nearOne]) = (order[nearOne], order[j]);
            (z[j], z[nearOne]) = (z[nearOne], z[j]);
            (x[j], x[nearOne]) = (x[nearOne], x[j]);
            nearOne++;
        }

        for (int iter = 0; iter < 100; iter++)
        {
            bool converged = true;
            // Keep the polynomial evaluation independent of the scalar Log and Exp
            // calls so the CPU can evaluate multiple vectors concurrently.
            int prefixLength = ComputeCdfPrefix(x, cdfs);
            for (int j = 0; j < prefixLength; j++)
                cdfs[j] = Math.Log(cdfs[j]);

            int i = 0;
            for (; i < prefixLength; i += Vector<double>.Count)
            {
                if (Vector<double>.Count is 2 or 4)
                {
                    // Keep the platform's scalar Log and Exp. Vectorize the
                    // independent Newton updates at the hardware's native width.
                    var current = new Vector<double>(x[i..]);
                    var logs = new Vector<double>(cdfs[i..]);
                    var density = -0.5 * (current * current) - new Vector<double>(NormPdfLogC);
                    var exponent = logs - density;
                    var factor = Vector<double>.Count == 2
                        ? Vector128.Create(Math.Exp(exponent[0]), Math.Exp(exponent[1])).AsVector()
                        : VectorMath.ExpFour(exponent[0], exponent[1], exponent[2], exponent[3]);
                    var step = (logs - new Vector<double>(z[i..])) * factor;
                    var next = current - step;
                    next.CopyTo(x[i..]);
                    converged &= Vector.LessThanAll(Vector.Abs(step), 1e-8 * Vector.Abs(next));
                }
                else
                {
                    for (int lane = 0; lane < Vector<double>.Count; lane++)
                        converged &= NewtonStep(ref x[i + lane], z[i + lane], cdfs[i + lane]);
                }
            }
            for (; i < n; i++)
                converged &= NewtonStep(ref x[i], z[i], LogNdtrSingle(x[i]));
            if (converged)
                break;
        }

        for (int i = 0; i < n; i++)
        {
            int j = order[i];
            z[j] = y[j] > FlipThreshold ? -x[i] : x[i];
        }
        z.CopyTo(x);
    }

    /// <summary>Performs one Newton correction for a normal quantile in log probability space.</summary>
    /// <param name="x">Current estimate, replaced by the corrected quantile.</param>
    /// <param name="z">Target log probability.</param>
    /// <param name="logNdtrX">Log normal CDF evaluated at the estimate before this step.</param>
    /// <returns>True if the absolute correction is below 1e-8 times the magnitude of the updated estimate.</returns>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static bool NewtonStep(ref double x, double z, double logNdtrX)
    {
        double logNormPdfX = -0.5 * (x * x) - NormPdfLogC;
        double dx = (logNdtrX - z) * Math.Exp(logNdtrX - logNormPdfX);
        x -= dx;
        return Math.Abs(dx) < 1e-8 * Math.Abs(x);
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
    ///     The count of all central intervals selects the erf formula, even when both tails
    ///     round to zero and the interval needs no evaluation. This is the count before compaction.
    /// </remarks>
    internal static void LogGaussMass(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
        => LogGaussMass(a, b, result, forceLargeErf: false);

    // Deduplicating bounds must not switch the error-function formula.
    /// <summary>Computes log normal masses with the error-function branch selected for the original batch.</summary>
    /// <param name="a">Lower bounds in standardized coordinates.</param>
    /// <param name="b">Matching upper bounds.</param>
    /// <param name="result">Destination for one log mass per interval.</param>
    /// <param name="forceLargeErf">
    ///     True to keep the large-array error function after repeated intervals have been removed.
    /// </param>
    private static void LogGaussMass(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result, bool forceLargeErf)
    {
        int n = a.Length;
        if (!forceLargeErf && n < Erf.VectorizedThreshold)
        {
            // At most n intervals are central. No gather, scatter or scratch is needed.
            for (int i = 0; i < n; i++)
                result[i] = ScalarLogMass(a[i], b[i]);
            return;
        }

        int[] indices = System.Buffers.ArrayPool<int>.Shared.Rent(n);
        try
        {
            int central = 0, active = 0;
            for (int i = 0; i < n; i++)
            {
                double lo = a[i], hi = b[i];
                // NumPy assigns the right tail last when both conditions hold.
                if (lo > 0.0)
                    result[i] = LogDiff(LogNdtrSingle(-lo), LogNdtrSingle(-hi));
                else if (hi <= 0.0)
                    result[i] = LogDiff(LogNdtrSingle(hi), LogNdtrSingle(lo));
                else
                {
                    central++;
                    if (lo <= -9.0 && hi >= 9.0)
                        result[i] = FullLogMass;
                    else
                        indices[active++] = i;
                }
            }

            if (!forceLargeErf && central < Erf.VectorizedThreshold)
            {
                for (int k = 0; k < active; k++)
                {
                    int i = indices[k];
                    result[i] = CentralLogMass(a[i], b[i]);
                }
            }
            else if (active != 0)
            {
                // The formula is now fixed. Lay out the two CDF arguments together
                // and reuse their storage for the elementwise erf results.
                double[] scratch = System.Buffers.ArrayPool<double>.Shared.Rent(2 * active);
                try
                {
                    var scaled = scratch.AsSpan(0, 2 * active);
                    int count = active;
                    for (int k = 0; k < active; k++)
                    {
                        int i = indices[k];
                        double left = a[i], right = -b[i];
                        if ((left <= -9.0 && right > -9.0) || (right <= -9.0 && left > -9.0))
                        {
                            // One CDF rounds to +0. Keep just the other argument.
                            scaled[k] = (left <= -9.0 ? right : left) / Sqrt2;
                            indices[k] = ~i;
                        }
                        else
                        {
                            scaled[k] = left / Sqrt2;
                            scaled[count++] = right / Sqrt2;
                        }
                    }
                    Erf.ComputeLargeArray(scaled[..count], scaled[..count]);
                    int second = active;
                    for (int k = 0; k < active; k++)
                    {
                        double left = 0.5 + 0.5 * scaled[k];
                        int i = indices[k];
                        if (i < 0)
                            result[~i] = MathUtil.Log1p(-left);
                        else
                            result[i] = MathUtil.Log1p(-left - (0.5 + 0.5 * scaled[second++]));
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<double>.Shared.Return(scratch);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(indices);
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
    /// </remarks>
    internal static void NdtriExp(ReadOnlySpan<double> y, Span<double> x)
    {
        int n = y.Length;
        if (!Vector.IsHardwareAccelerated || n < 16 || n > Array.MaxLength / 2)
        {
            NdtriExpScalar(y, x);
            return;
        }

        var values = System.Buffers.ArrayPool<double>.Shared.Rent(2 * n);
        var order = System.Buffers.ArrayPool<int>.Shared.Rent(n);
        try
        {
            NdtriExpVectorized(y, x, values.AsSpan(0, n), values.AsSpan(n, n), order.AsSpan(0, n));
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(order);
            System.Buffers.ArrayPool<double>.Shared.Return(values);
        }
    }

    /// <summary>Inverts log normal probabilities using scalar Newton steps and restores reflected tails.</summary>
    /// <param name="y">Log cumulative probabilities in input order.</param>
    /// <param name="x">Destination with one slot for each standard normal quantile.</param>
    internal static void NdtriExpScalar(ReadOnlySpan<double> y, Span<double> x)
    {
        int n = y.Length;
        double[] zBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n, 1));
        try
        {
            var z = new Span<double>(zBuffer, 0, n);
            for (int i = 0; i < n; i++)
            {
                z[i] = StableLogProbability(y[i]);
                x[i] = InitialQuantile(z[i]);
            }
            for (int iter = 0; iter < 100; iter++)
            {
                bool allConverged = true;
                for (int i = 0; i < n; i++)
                {
                    // Every element runs even after an earlier one failed its test.
                    allConverged &= NewtonStep(ref x[i], z[i], LogNdtrSingle(x[i]));
                }
                if (allConverged)
                    break;
            }

            for (int i = 0; i < n; i++)
            {
                if (y[i] > FlipThreshold)
                    x[i] = -x[i];
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(zBuffer);
        }
    }

    /// <summary>
    ///     Evaluates repeated kernel bounds once per distinct kernel and dimension, then restores candidate
    ///     order.
    /// </summary>
    /// <param name="a">Standardized lower bounds grouped by dimension.</param>
    /// <param name="b">Standardized upper bounds in the same order.</param>
    /// <param name="kernels">Kernel selected by each candidate, repeated implicitly for every dimension.</param>
    /// <param name="mass">Destination for each interval's log probability mass.</param>
    /// <param name="logCdf">Destination for the log CDF at the lower bound or the reflected upper bound.</param>
    /// <param name="low">Scratch space for distinct lower bounds in first-occurrence order.</param>
    /// <param name="high">Scratch space for the corresponding distinct upper bounds.</param>
    private static void RepeatedKernelBounds(
        ReadOnlySpan<double> a, ReadOnlySpan<double> b, ReadOnlySpan<int> kernels,
        Span<double> mass, Span<double> logCdf, Span<double> low, Span<double> high)
    {
        // The same candidate selects the same kernel in every dimension.
        // Keep the first occurrence order, using at most 128 entries per map.
        int width = kernels.Length;
        Span<int> selected = stackalloc int[width];
        Span<int> slot = stackalloc int[width];
        int distinct = 0;
        for (int j = 0; j < width; j++)
        {
            int first = kernels[..j].IndexOf(kernels[j]);
            slot[j] = first < 0 ? distinct : slot[first];
            if (first < 0)
                selected[distinct++] = j;
        }

        if (distinct == width)
        {
            for (int i = 0; i < a.Length; i++)
                logCdf[i] = LogNdtrSingle(a[i] < 0.0 ? a[i] : -b[i]);
            LogGaussMass(a, b, mass);
            return;
        }

        int n = a.Length;
        int central = 0;
        if (n >= Erf.VectorizedThreshold)
            for (int i = 0; i < n; i++)
                if (!(a[i] > 0.0) && !(b[i] <= 0.0))
                    central++;

        int count = 0;
        for (int d = 0; d < n; d += width)
        {
            for (int j = 0; j < distinct; j++)
            {
                int i = d + selected[j];
                low[count] = a[i];
                high[count] = b[i];
                logCdf[count] = LogNdtrSingle(a[i] < 0.0 ? a[i] : -b[i]);
                count++;
            }
        }
        LogGaussMass(low[..count], high[..count], mass, central >= Erf.VectorizedThreshold);
        // Expand from the end. Each source precedes or equals its destination,
        // so neither compact array is overwritten before its last read.
        for (int d = n - width; d >= 0; d -= width)
        {
            count -= distinct;
            for (int j = width - 1; j >= 0; j--)
            {
                int source = count + slot[j];
                mass[d + j] = mass[source];
                logCdf[d + j] = logCdf[source];
            }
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
    /// <param name="kernels">Selected kernel indices in one candidate batch, shared across dimensions.</param>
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
    internal static void Ppf(ReadOnlySpan<double> q, ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> outArr,
        ReadOnlySpan<int> kernels = default)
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
            // Draws sharing a kernel in the same dimension have identical bounds.
            // Keep all quantiles in their original left/right Newton batches.
            bool reuse = kernels.Length is > 0 and <= 128 && n % kernels.Length == 0;
            if (reuse)
            {
                // The argument and result buffers are idle until the two solves.
                // Keep each log CDF in its output slot until replaced by its quantile.
                RepeatedKernelBounds(a[..n], b[..n], kernels, logMass, outArr,
                    work.AsSpan(rent, n), work.AsSpan(2 * rent, n));
            }
            else
                LogGaussMass(a[..n], b[..n], logMass);
            // For ordinary continuous kernels every lower bound is negative.
            // In that case the left batch is already contiguous and its result
            // can go straight to the output. Keep the original batch boundaries.
            int leftCount = 0, rightCount = 0;
            for (int i = 0; i < n; i++)
            {
                if (!(a[i] < 0.0))
                    rightIdx[rightCount++] = i;
            }

            if (rightCount == 0 && n > 0 && outArr.Length >= n)
            {
                var arg = work.AsSpan(rent, n);
                for (int i = 0; i < n; i++)
                    arg[i] = MathUtil.LogAddExp(reuse ? outArr[i] : LogNdtrSingle(a[i]), Math.Log(q[i]) + logMass[i]);
                // With no right batch, all log masses have now been consumed.
                // Reuse that grid, the idle result grid and the left indices for
                // the solver. The middle grid still holds its input arguments.
                if (n >= 16 && Vector.IsHardwareAccelerated)
                    NdtriExpVectorized(arg, outArr[..n], logMass, work.AsSpan(2 * rent, n), leftIdx.AsSpan(0, n));
                else
                    NdtriExpScalar(arg, outArr[..n]);
            }
            else if (rightCount < n)
            {
                var arg = work.AsSpan(rent, n - rightCount);
                for (int i = 0; i < n; i++)
                {
                    if (!(a[i] < 0.0))
                        continue;
                    leftIdx[leftCount] = i;
                    arg[leftCount++] = MathUtil.LogAddExp(reuse ? outArr[i] : LogNdtrSingle(a[i]), Math.Log(q[i]) + logMass[i]);
                }
                var res = work.AsSpan(2 * rent, leftCount);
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
                    arg[k] = MathUtil.LogAddExp(reuse ? outArr[i] : LogNdtrSingle(-b[i]), MathUtil.Log1p(-q[i]) + logMass[i]);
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
