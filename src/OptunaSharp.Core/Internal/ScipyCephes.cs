using System;
using System.Globalization;

namespace OptunaSharp.Internal;

/// <summary>
///     Bit-exact ports of the SciPy special functions cmaes' <c>CMAwM</c> margin correction calls:
///     <c>scipy.stats.norm.cdf</c> (<c>scipy.special.ndtr</c>) and <c>scipy.stats.chi2.ppf(q, df=1)</c>
///     (<c>2 * scipy.special.gammaincinv(0.5, q)</c>), line for line from SciPy 1.18.1's vendored <c>xsf</c>
///     (commit <c>f7b85f505a94fd398024478d2e747b01dd2d7a6d</c>, <c>include/xsf/cephes/{ndtr,igami,igam,gamma,
///     lanczos,unity,zeta,polevl}.h</c>): the cephes library's algorithms.
/// </summary>
/// <remarks>
///     <para>
///         <b>Why exact.</b> The margin correction feeds <c>norm.cdf</c> and <c>chi2.ppf</c> results into the mean
///         and the per-dimension scaling of every discrete dimension on every tell; through the covariance update a
///         one-ULP difference there reaches the continuous dimensions too, and a long study then parts from Optuna's.
///         The earlier managed approximations (<see cref="Erf" />'s FreeBSD <c>s_erf</c>, and
///         <c>chi2.ppf(q, 1) = Φ⁻¹((1+q)/2)²</c> through <see cref="TruncNorm.NdtriExp(double[])" />) were within a few ULP,
///         which is not the same study.
///     </para>
///     <para>
///         <b>What makes it exact.</b> Every operation is the C++ one in the same order (<c>polevl</c>'s Horner
///         steps, the series' and continued fraction's loop bodies, the same constants), and every elementary
///         function is the C runtime's: <see cref="Math.Exp" />, <see cref="Math.Log(double)" /> and <see cref="Math.Pow" />
///         call the platform C runtime, as SciPy's compiled <c>std::exp/log/pow</c> do (on Windows both resolve to
///         the UCRT: 0 mismatches over 200,000 arguments each, measured 2026-11-25). <see cref="Math.Sqrt" /> is
///         correctly rounded everywhere. Measured against SciPy 1.18.1 on Windows: <c>ndtr</c> and
///         <c>gammaincinv(0.5, p)</c> each equal on 200,000 random arguments covering every branch.
///     </para>
///     <para>
///         <b>Scope.</b> Only what <c>chi2.ppf(df=1)</c> reaches is ported: the incomplete-gamma family for
///         <c>0 &lt; a &lt; 1</c>. SciPy's <c>a == 1</c> and <c>a &gt; 1</c> first guesses call the C runtime's
///         <c>log1p</c>, which .NET does not expose, and its <c>a &gt; 20</c> paths use an asymptotic series not
///         ported here, so those throw instead of returning a value that might differ from SciPy's.
///     </para>
/// </remarks>
internal static class ScipyCephes
{
    // ---- const.h ---------------------------------------------------------------------------------

    /// <summary>2^-53 (cephes MACHEP).</summary>
    private const double Machep = 1.1102230246251565404236316680908203125E-16;

    /// <summary>log(DBL_MAX) (cephes MAXLOG).</summary>
    private const double Maxlog = 7.097827128933839730962063185871E2;

    /// <summary>Euler's constant (cephes SCIPY_EULER).</summary>
    private const double ScipyEuler = 0.577215664901532860606512090082402431;

    /// <summary>sqrt(1/2) (C's M_SQRT1_2).</summary>
    private const double Sqrt1Over2 = 0.70710678118654752440;

    /// <summary>log(sqrt(2*pi)) as cephes' lgam spells it (LS2PI).</summary>
    private const double Ls2Pi = 0.91893853320467274178;

    /// <summary>The largest argument lgam returns finite for (MAXLGM).</summary>
    private const double Maxlgm = 2.556348e305;

    /// <summary>The Lanczos approximation's g (lanczos.h).</summary>
    private const double LanczosG = 6.024680040776729583740234375;

    /// <summary>
    ///     C's <c>std::numeric_limits&lt;double&gt;::quiet_NaN()</c> and NumPy's <c>np.nan</c>: the positive quiet NaN
    ///     (bits <c>7ff8000000000000</c>). .NET's <see cref="double.NaN" /> is the negative one (<c>fff8...</c>), so
    ///     returning it would differ from SciPy's NaN in the sign bit.
    /// </summary>
    private static readonly double QuietNaN = BitConverter.Int64BitsToDouble(0x7FF8000000000000);

    // ---- ndtr.h ----------------------------------------------------------------------------------

    private static readonly double[] NdtrP =
    {
        2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0,
        4.86371970985681366614E1, 1.96520832956077098242E2, 5.26445194995477358631E2,
        9.34528527171957607540E2, 1.02755188689515710272E3, 5.57535335369399327526E2,
    };

    private static readonly double[] NdtrQ =
    {
        1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2, 9.75708501743205489753E2,
        1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3, 5.57535340817727675546E2,
    };

    private static readonly double[] NdtrR =
    {
        5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0,
        6.16021097993053585195E0, 7.40974269950448939160E0, 2.97886665372100240670E0,
    };

    private static readonly double[] NdtrS =
    {
        2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1,
        1.70814450747565897222E1, 9.60896809063285878198E0, 3.36907645100081516050E0,
    };

    private static readonly double[] NdtrT =
    {
        9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3, 7.00332514112805075473E3,
        5.55923013010394962768E4,
    };

    private static readonly double[] NdtrU =
    {
        3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3, 2.26290000613890934246E4,
        4.92673942608635921086E4,
    };

    // ---- gamma.h ---------------------------------------------------------------------------------

    private static readonly double[] GammaP =
    {
        1.60119522476751861407E-4, 1.19135147006586384913E-3, 1.04213797561761569935E-2,
        4.76367800457137231464E-2, 2.07448227648435975150E-1, 4.94214826801497100753E-1,
        9.99999999999999996796E-1,
    };

    private static readonly double[] GammaQ =
    {
        -2.31581873324120129819E-5, 5.39605580493303397842E-4, -4.45641913851797240494E-3,
        1.18139785222060435552E-2, 3.58236398605498653373E-2, -2.34591795718243348568E-1,
        7.14304917030273074085E-2, 1.00000000000000000320E0,
    };

    private static readonly double[] GammaA =
    {
        8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
        -2.77777777730099687205E-3, 8.33333333333331927722E-2,
    };

    private static readonly double[] GammaB =
    {
        -1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
        -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5,
    };

    private static readonly double[] GammaC =
    {
        -3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
        -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6,
    };

    // ---- unity.h ---------------------------------------------------------------------------------

    private static readonly double[] UnityEp =
    {
        1.2617719307481059087798E-4, 3.0299440770744196129956E-2, 9.9999999999999999991025E-1,
    };

    private static readonly double[] UnityEq =
    {
        3.0019850513866445504159E-6, 2.5244834034968410419224E-3, 2.2726554820815502876593E-1,
        2.0000000000000000000897E0,
    };

    // ---- zeta.h ----------------------------------------------------------------------------------

    private static readonly double[] ZetaA =
    {
        12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9, 7.47242496e10,
        -2.950130727918164224e12, 1.1646782814350067249e14, -4.5979787224074726105e15, 1.8152105401943546773e17,
        -7.1661652561756670113e18,
    };

    // ---- lanczos.h -------------------------------------------------------------------------------

    private static readonly double[] LanczosSumExpgScaledNum =
    {
        0.006061842346248906525783753964555936883222, 0.5098416655656676188125178644804694509993,
        19.51992788247617482847860966235652136208, 449.9445569063168119446858607650988409623,
        6955.999602515376140356310115515198987526, 75999.29304014542649875303443598909137092,
        601859.6171681098786670226533699352302507, 3481712.15498064590882071018964774556468,
        14605578.08768506808414169982791359218571, 43338889.32467613834773723740590533316085,
        86363131.28813859145546927288977868422342, 103794043.1163445451906271053616070238554,
        56906521.91347156388090791033559122686859,
    };

    private static readonly double[] LanczosSumExpgScaledDenom =
    {
        1, 66, 1925, 32670, 357423, 2637558, 13339535, 45995730, 105258076, 150917976, 120543840, 39916800, 0,
    };

    // ---- scipy.stats wrappers (what cmaes calls) -------------------------------------------------

    /// <summary>
    ///     <c>scipy.stats.norm.cdf(x, loc, scale)</c>: <c>ndtr((x - loc) / scale)</c> under
    ///     <c>rv_continuous.cdf</c>'s argument rules.
    /// </summary>
    /// <param name="x">The coordinate.</param>
    /// <param name="loc">The mean.</param>
    /// <param name="scale">The standard deviation (SciPy returns NaN unless it is positive).</param>
    /// <returns>The normal cumulative probability, bit for bit SciPy's.</returns>
    internal static double NormCdf(double x, double loc, double scale)
    {
        // rv_continuous.cdf divides first, then answers NaN for a bad scale or a NaN coordinate, 1 above the
        // support and 0 below it; ndtr alone gives the same 1 and 0 at the infinities, so only NaN needs a branch.
        double z = (x - loc) / scale;
        if (!(scale > 0) || double.IsNaN(z)) return QuietNaN;
        return Ndtr(z);
    }

    /// <summary>
    ///     <c>scipy.stats.chi2.ppf(q, df=1)</c>: <c>2 * gammaincinv(0.5, q)</c> under <c>rv_continuous.ppf</c>'s
    ///     argument rules (the support's ends at 0 and 1, NaN outside).
    /// </summary>
    /// <param name="q">The probability.</param>
    /// <returns>The one-degree-of-freedom chi-square quantile, bit for bit SciPy's.</returns>
    internal static double Chi2PpfDf1(double q)
    {
        if (q > 0 && q < 1)
            return 2 * Igami(0.5, q) * 1.0 + 0.0;      // SciPy's `_ppf(q, df) * scale + loc` with scale 1, loc 0
        if (q == 0) return 0.0;                         // the support's lower end, 0 * scale + loc
        if (q == 1) return double.PositiveInfinity;     // its upper end
        return QuietNaN;                              // SciPy's badvalue
    }

    // ---- polevl.h --------------------------------------------------------------------------------

    /// <summary>cephes <c>polevl</c>: <c>coef[0] x^n + ... + coef[n]</c> by Horner's rule from the top.</summary>
    /// <param name="x">The argument.</param>
    /// <param name="coef">The coefficients, the highest degree first.</param>
    /// <param name="n">The degree.</param>
    /// <returns>The polynomial's value.</returns>
    internal static double Polevl(double x, double[] coef, int n)
    {
        double ans = coef[0];
        for (int i = 1; i <= n; i++)
            ans = ans * x + coef[i];
        return ans;
    }

    /// <summary>cephes <c>p1evl</c>: as <see cref="Polevl" /> with an implicit leading coefficient of 1.</summary>
    /// <param name="x">The argument.</param>
    /// <param name="coef">The coefficients after the implicit 1.</param>
    /// <param name="n">The degree.</param>
    /// <returns>The polynomial's value.</returns>
    internal static double P1evl(double x, double[] coef, int n)
    {
        double ans = x + coef[0];
        for (int i = 1; i < n; i++)
            ans = ans * x + coef[i];
        return ans;
    }

    /// <summary>cephes <c>ratevl</c>: a rational function, evaluated in <c>1/x</c> when <c>|x| &gt; 1</c>.</summary>
    /// <param name="x">The argument.</param>
    /// <param name="num">The numerator's coefficients, the lowest degree first.</param>
    /// <param name="m">The numerator's degree.</param>
    /// <param name="denom">The denominator's coefficients, the lowest degree first.</param>
    /// <param name="n">The denominator's degree.</param>
    /// <returns>The rational function's value.</returns>
    internal static double Ratevl(double x, double[] num, int m, double[] denom, int n)
    {
        double absx = Math.Abs(x);
        int dir, p;
        double y;
        if (absx > 1)
        {
            dir = -1;
            p = m;
            y = 1 / x;
        }
        else
        {
            dir = 1;
            p = 0;
            y = x;
        }
        double numAns = num[p];
        p += dir;
        for (int i = 1; i <= m; i++)
        {
            numAns = numAns * y + num[p];
            p += dir;
        }
        p = absx > 1 ? n : 0;
        double denomAns = denom[p];
        p += dir;
        for (int i = 1; i <= n; i++)
        {
            denomAns = denomAns * y + denom[p];
            p += dir;
        }
        return absx > 1 ? Math.Pow(x, m - n) * numAns / denomAns : numAns / denomAns;
    }

    // ---- ndtr.h ----------------------------------------------------------------------------------

    /// <summary>cephes <c>erfc</c>.</summary>
    /// <param name="a">The argument.</param>
    /// <returns><c>erfc(a)</c>.</returns>
    internal static double Erfc(double a)
    {
        if (double.IsNaN(a)) return QuietNaN;
        double x = a < 0.0 ? -a : a;
        if (x < 1.0) return 1.0 - Erf(a);
        double z = -a * a;
        if (z < -Maxlog) return a < 0 ? 2.0 : 0.0;     // cephes' `under` label: the result underflows
        z = Math.Exp(z);
        double p, q;
        if (x < 8.0)
        {
            p = Polevl(x, NdtrP, 8);
            q = P1evl(x, NdtrQ, 8);
        }
        else
        {
            p = Polevl(x, NdtrR, 5);
            q = P1evl(x, NdtrS, 6);
        }
        double y = (z * p) / q;
        if (a < 0) y = 2.0 - y;
        if (y != 0.0) return y;
        return a < 0 ? 2.0 : 0.0;
    }

    /// <summary>cephes <c>erf</c>.</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>erf(x)</c>.</returns>
    internal static double Erf(double x)
    {
        if (double.IsNaN(x)) return QuietNaN;
        if (x < 0.0) return -Erf(-x);
        if (Math.Abs(x) > 1.0) return 1.0 - Erfc(x);
        double z = x * x;
        return x * Polevl(z, NdtrT, 4) / P1evl(z, NdtrU, 5);
    }

    /// <summary>cephes <c>ndtr</c>: the standard normal CDF (<c>scipy.special.ndtr</c>).</summary>
    /// <param name="a">The argument.</param>
    /// <returns><c>Φ(a)</c>.</returns>
    internal static double Ndtr(double a)
    {
        if (double.IsNaN(a)) return QuietNaN;
        double x = a * Sqrt1Over2;
        double z = Math.Abs(x);
        double y;
        if (z < 1.0)
        {
            y = 0.5 + 0.5 * Erf(x);
        }
        else
        {
            y = 0.5 * Erfc(z);
            if (x > 0) y = 1.0 - y;
        }
        return y;
    }

    // ---- gamma.h ---------------------------------------------------------------------------------

    /// <summary>cephes <c>Gamma</c> for <c>0 &lt; x &lt;= 33</c> (the incomplete-gamma family's arguments).</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>Γ(x)</c>.</returns>
    /// <exception cref="NotSupportedException">x outside (0, 33]: cephes' Stirling and reflection branches are not ported.</exception>
    internal static double Gamma(double x)
    {
        if (!(x > 0) || x > 33.0)
            throw new NotSupportedException("ScipyCephes.Gamma ports cephes' 0 < x <= 33 branch only.");
        double z = 1.0;
        while (x >= 3.0)
        {
            x -= 1.0;
            z *= x;
        }
        while (x < 2.0)
        {
            if (x < 1.0e-9) return z / ((1.0 + 0.5772156649015329 * x) * x);   // cephes' `small` label
            z /= x;
            x += 1.0;
        }
        if (x == 2.0) return z;
        x -= 2.0;
        double p = Polevl(x, GammaP, 6);
        double q = Polevl(x, GammaQ, 7);
        return z * p / q;
    }

    /// <summary>cephes <c>lgam</c> for <c>x &gt;= -34</c>: <c>log|Γ(x)|</c>.</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>log|Γ(x)|</c> (+∞ at a pole).</returns>
    /// <exception cref="NotSupportedException">x below -34: cephes' reflection branch (sinpi) is not ported.</exception>
    internal static double Lgam(double x)
    {
        if (!double.IsFinite(x)) return x;
        if (x < -34.0)
            throw new NotSupportedException("ScipyCephes.Lgam does not port cephes' x < -34 reflection branch.");
        double p, q, u, z;
        if (x < 13.0)
        {
            z = 1.0;
            p = 0.0;
            u = x;
            while (u >= 3.0)
            {
                p -= 1.0;
                u = x + p;
                z *= u;
            }
            while (u < 2.0)
            {
                if (u == 0.0) return double.PositiveInfinity;   // cephes' `lgsing` label: a pole
                z /= u;
                p += 1.0;
                u = x + p;
            }
            if (z < 0.0) z = -z;
            if (u == 2.0) return Math.Log(z);
            p -= 2.0;
            x = x + p;
            p = x * Polevl(x, GammaB, 5) / P1evl(x, GammaC, 6);
            return Math.Log(z) + p;
        }
        if (x > Maxlgm) return double.PositiveInfinity;
        if (x >= 1000.0)
        {
            // lgam_large_x
            q = (x - 0.5) * Math.Log(x) - x + Ls2Pi;
            if (x > 1.0e8) return q;
            p = 1.0 / (x * x);
            p = ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p + 0.0833333333333333333333) / x;
            return q + p;
        }
        q = (x - 0.5) * Math.Log(x) - x + Ls2Pi;
        p = 1.0 / (x * x);
        return q + Polevl(p, GammaA, 4) / x;
    }

    // ---- zeta.h ----------------------------------------------------------------------------------

    /// <summary>cephes <c>zeta</c>: the Hurwitz zeta function for <c>x &gt; 1</c>, <c>q &gt; 0</c>.</summary>
    /// <param name="x">The order.</param>
    /// <param name="q">The shift.</param>
    /// <returns><c>ζ(x, q)</c>.</returns>
    /// <exception cref="NotSupportedException">q &lt;= 0 or x &lt; 1: cephes' domain branches are not ported.</exception>
    internal static double Zeta(double x, double q)
    {
        if (x == 1.0) return double.PositiveInfinity;
        if (x < 1.0 || q <= 0.0)
            throw new NotSupportedException("ScipyCephes.Zeta ports x > 1, q > 0 only.");
        if (q > 1e8) return (1 / (x - 1) + 1 / (2 * q)) * Math.Pow(q, 1 - x);
        // Euler-Maclaurin summation.
        double s = Math.Pow(q, -x);
        double a = q;
        int i = 0;
        double b = 0.0;
        while (i < 9 || a <= 9.0)
        {
            i += 1;
            a += 1.0;
            b = Math.Pow(a, -x);
            s += b;
            if (Math.Abs(b / s) < Machep) return s;
        }
        double w = a;
        s += b * w / (x - 1.0);
        s -= 0.5 * b;
        a = 1.0;
        double k = 0.0;
        for (i = 0; i < 12; i++)
        {
            a *= x + k;
            b /= w;
            double t = a * b / ZetaA[i];
            s = s + t;
            t = Math.Abs(t / s);
            if (t < Machep) return s;
            k += 1.0;
            a *= x + k;
            b /= w;
            k += 1.0;
        }
        return s;
    }

    // ---- unity.h ---------------------------------------------------------------------------------

    /// <summary>cephes <c>expm1</c>.</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>exp(x) - 1</c>.</returns>
    internal static double Expm1(double x)
    {
        if (!double.IsFinite(x))
        {
            if (double.IsNaN(x)) return x;
            return x > 0 ? x : -1.0;
        }
        if (x < -0.5 || x > 0.5) return Math.Exp(x) - 1.0;
        double xx = x * x;
        double r = x * Polevl(xx, UnityEp, 2);
        r = r / (Polevl(xx, UnityEq, 3) - r);
        return r + r;
    }

    /// <summary>cephes <c>lgam1p_taylor</c>: <c>log Γ(1 + x)</c> by its Taylor series, for <c>|x| &lt;= 0.5</c>.</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>log Γ(1 + x)</c>.</returns>
    private static double Lgam1pTaylor(double x)
    {
        if (x == 0) return 0;
        double res = -ScipyEuler * x;
        double xfac = -x;
        for (int n = 2; n < 42; n++)
        {
            xfac *= -x;
            double coeff = Zeta(n, 1) * xfac / n;
            res += coeff;
            if (Math.Abs(coeff) < Machep * Math.Abs(res)) break;
        }
        return res;
    }

    /// <summary>cephes <c>lgam1p</c>: <c>log Γ(1 + x)</c>, accurate near 0 and 1.</summary>
    /// <param name="x">The argument.</param>
    /// <returns><c>log Γ(1 + x)</c>.</returns>
    internal static double Lgam1p(double x)
    {
        if (Math.Abs(x) <= 0.5) return Lgam1pTaylor(x);
        if (Math.Abs(x - 1) < 0.5) return Math.Log(x) + Lgam1pTaylor(x - 1);
        return Lgam(x + 1);
    }

    // ---- igam.h (0 < a < 1) ----------------------------------------------------------------------

    /// <summary>cephes <c>igam_fac</c>: <c>x^a e^-x / Γ(a)</c>, through the Lanczos form when x is near a.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument.</param>
    /// <returns>The factor (0 when it underflows).</returns>
    /// <exception cref="NotSupportedException">a or x of 200 or more near each other (the log1pmx form, unported).</exception>
    private static double IgamFac(double a, double x)
    {
        if (Math.Abs(a - x) > 0.4 * Math.Abs(a))
        {
            double ax = a * Math.Log(x) - x - Lgam(a);
            if (ax < -Maxlog) return 0.0;               // SciPy flags an underflow and returns 0
            return Math.Exp(ax);
        }
        double fac = a + LanczosG - 0.5;
        double res = Math.Sqrt(fac / Math.Exp(1)) /
                     Ratevl(a, LanczosSumExpgScaledNum, 12, LanczosSumExpgScaledDenom, 12);
        if (a < 200 && x < 200)
            return res * (Math.Exp(a - x) * Math.Pow(x / fac, a));
        throw new NotSupportedException("ScipyCephes.IgamFac does not port the a, x >= 200 form.");
    }

    /// <summary>cephes <c>igamc_continued_fraction</c>: <c>Q(a, x)</c> by its continued fraction.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument.</param>
    /// <returns><c>Q(a, x)</c>.</returns>
    private static double IgamcContinuedFraction(double a, double x)
    {
        const double big = 4.503599627370496e15;
        const double biginv = 2.22044604925031308085e-16;
        double ax = IgamFac(a, x);
        if (ax == 0.0) return 0.0;
        double y = 1.0 - a;
        double z = x + y + 1.0;
        double c = 0.0;
        double pkm2 = 1.0;
        double qkm2 = x;
        double pkm1 = x + 1.0;
        double qkm1 = z * x;
        double ans = pkm1 / qkm1;
        for (int i = 0; i < 2000; i++)
        {
            c += 1.0;
            y += 1.0;
            z += 2.0;
            double yc = y * c;
            double pk = pkm1 * z - pkm2 * yc;
            double qk = qkm1 * z - qkm2 * yc;
            double t;
            if (qk != 0)
            {
                double r = pk / qk;
                t = Math.Abs((ans - r) / r);
                ans = r;
            }
            else
            {
                t = 1.0;
            }
            pkm2 = pkm1;
            pkm1 = pk;
            qkm2 = qkm1;
            qkm1 = qk;
            if (Math.Abs(pk) > big)
            {
                pkm2 *= biginv;
                pkm1 *= biginv;
                qkm2 *= biginv;
                qkm1 *= biginv;
            }
            if (t <= Machep) break;
        }
        return ans * ax;
    }

    /// <summary>cephes <c>igam_series</c>: <c>P(a, x)</c> by its power series.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument.</param>
    /// <returns><c>P(a, x)</c>.</returns>
    private static double IgamSeries(double a, double x)
    {
        double ax = IgamFac(a, x);
        if (ax == 0.0) return 0.0;
        double r = a;
        double c = 1.0;
        double ans = 1.0;
        for (int i = 0; i < 2000; i++)
        {
            r += 1.0;
            c *= x / r;
            ans += c;
            if (c <= Machep * ans) break;
        }
        return ans * ax / a;
    }

    /// <summary>cephes <c>igamc_series</c>: <c>Q(a, x)</c> for small x by DLMF 8.7.3.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument.</param>
    /// <returns><c>Q(a, x)</c>.</returns>
    private static double IgamcSeries(double a, double x)
    {
        double fac = 1;
        double sum = 0;
        for (int n = 1; n < 2000; n++)
        {
            fac *= -x / n;
            double term = fac / (a + n);
            sum += term;
            if (Math.Abs(term) <= Machep * Math.Abs(sum)) break;
        }
        double logx = Math.Log(x);
        double head = -Expm1(a * logx - Lgam1p(a));
        return head - Math.Exp(a * logx - Lgam(a)) * sum;
    }

    /// <summary>cephes <c>igam</c>: the regularized lower incomplete gamma function <c>P(a, x)</c>, for <c>0 &lt; a &lt; 1</c>.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument (x &gt;= 0).</param>
    /// <returns><c>P(a, x)</c>.</returns>
    /// <exception cref="NotSupportedException">a outside (0, 1): the asymptotic paths are not ported.</exception>
    internal static double Igam(double a, double x)
    {
        RequireSmallShape(a);
        if (double.IsNaN(x)) return QuietNaN;
        if (x < 0) return QuietNaN;
        if (x == 0) return 0;
        if (double.IsInfinity(x)) return 1;
        if (x > 1.0 && x > a) return 1.0 - Igamc(a, x);
        return IgamSeries(a, x);
    }

    /// <summary>cephes <c>igamc</c>: the regularized upper incomplete gamma function <c>Q(a, x)</c>, for <c>0 &lt; a &lt; 1</c>.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="x">The argument (x &gt;= 0).</param>
    /// <returns><c>Q(a, x)</c>.</returns>
    /// <exception cref="NotSupportedException">a outside (0, 1): the asymptotic paths are not ported.</exception>
    internal static double Igamc(double a, double x)
    {
        RequireSmallShape(a);
        if (double.IsNaN(x)) return QuietNaN;
        if (x < 0) return QuietNaN;
        if (x == 0) return 1;
        if (double.IsInfinity(x)) return 0;
        if (x > 1.1)
            return x < a ? 1.0 - IgamSeries(a, x) : IgamcContinuedFraction(a, x);
        if (x <= 0.5)
            return -0.4 / Math.Log(x) < a ? 1.0 - IgamSeries(a, x) : IgamcSeries(a, x);
        return x * 1.1 < a ? 1.0 - IgamSeries(a, x) : IgamcSeries(a, x);
    }

    // ---- igami.h (0 < a < 1) ---------------------------------------------------------------------

    /// <summary>cephes <c>find_inverse_gamma</c>'s <c>a &lt; 1</c> branch: DiDonato and Morris's first guess.</summary>
    /// <param name="a">The shape (0 &lt; a &lt; 1).</param>
    /// <param name="p">The lower-tail probability.</param>
    /// <param name="q"><c>1 - p</c>.</param>
    /// <returns>The first guess of <c>x</c> with <c>P(a, x) = p</c>.</returns>
    private static double FindInverseGamma(double a, double p, double q)
    {
        double g = Gamma(a);
        double b = q * g;
        if ((b > 0.6) || ((b >= 0.45) && (a >= 0.3)))
        {
            // DiDonato & Morris Eq 21: there is a small error in the published formula, cephes' corrected form.
            double u = (b * q > 1e-8) && (q > 1e-5) ? Math.Pow(p * g * a, 1 / a) : Math.Exp((-q / a) - ScipyEuler);
            return u / (1 - (u / (a + 1)));
        }
        if ((a < 0.3) && (b >= 0.35))
        {
            double t = Math.Exp(-ScipyEuler - b);
            double u = t * Math.Exp(t);
            return t * Math.Exp(u);
        }
        if ((b > 0.15) || (a >= 0.3))
        {
            double y = -Math.Log(b);
            double u = y - (1 - a) * Math.Log(y);
            return y - (1 - a) * Math.Log(u) - Math.Log(1 + (1 - a) / (1 + u));
        }
        if (b > 0.1)
        {
            double y = -Math.Log(b);
            double u = y - (1 - a) * Math.Log(y);
            return y - (1 - a) * Math.Log(u) -
                   Math.Log((u * u + 2 * (3 - a) * u + (2 - a) * (3 - a)) / (u * u + (5 - a) * u + 2));
        }
        {
            double y = -Math.Log(b);
            double c1 = (a - 1) * Math.Log(y);
            double c1_2 = c1 * c1;
            double c1_3 = c1_2 * c1;
            double c1_4 = c1_2 * c1_2;
            double a_2 = a * a;
            double a_3 = a_2 * a;
            double c2 = (a - 1) * (1 + c1);
            double c3 = (a - 1) * (-(c1_2 / 2) + (a - 2) * c1 + (3 * a - 5) / 2);
            double c4 = (a - 1) * ((c1_3 / 3) - (3 * a - 5) * c1_2 / 2 + (a_2 - 6 * a + 7) * c1 +
                                   (11 * a_2 - 46 * a + 47) / 6);
            double c5 = (a - 1) * (-(c1_4 / 4) + (11 * a - 17) * c1_3 / 6 + (-3 * a_2 + 13 * a - 13) * c1_2 +
                                   (2 * a_3 - 25 * a_2 + 72 * a - 61) * c1 / 2 +
                                   (25 * a_3 - 195 * a_2 + 477 * a - 379) / 12);
            double y_2 = y * y;
            double y_3 = y_2 * y;
            double y_4 = y_2 * y_2;
            return y + c1 + (c2 / y) + (c3 / y_2) + (c4 / y_3) + (c5 / y_4);
        }
    }

    /// <summary>cephes <c>igami</c>: <c>scipy.special.gammaincinv(a, p)</c> for <c>0 &lt; a &lt; 1</c>.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="p">The lower-tail probability.</param>
    /// <returns><c>x</c> with <c>P(a, x) = p</c>: DiDonato and Morris's guess, then three Halley steps.</returns>
    /// <exception cref="NotSupportedException">a outside (0, 1).</exception>
    internal static double Igami(double a, double p)
    {
        RequireSmallShape(a);
        if (double.IsNaN(p)) return QuietNaN;
        if (p < 0 || p > 1) return QuietNaN;          // SciPy flags a domain error; its result is NaN
        if (p == 0.0) return 0.0;
        if (p == 1.0) return double.PositiveInfinity;
        if (p > 0.9) return Igamci(a, 1 - p);
        double x = FindInverseGamma(a, p, 1 - p);
        // Halley's method.
        for (int i = 0; i < 3; i++)
        {
            double fac = IgamFac(a, x);
            if (fac == 0.0) return x;
            double fFp = (Igam(a, x) - p) * x / fac;
            // The ratio of the first and second derivatives simplifies.
            double fppFp = -1.0 + (a - 1) / x;
            x = double.IsInfinity(fppFp) ? x - fFp : x - fFp / (1.0 - 0.5 * fFp * fppFp);
        }
        return x;
    }

    /// <summary>cephes <c>igamci</c>: <c>scipy.special.gammainccinv(a, q)</c> for <c>0 &lt; a &lt; 1</c>.</summary>
    /// <param name="a">The shape.</param>
    /// <param name="q">The upper-tail probability.</param>
    /// <returns><c>x</c> with <c>Q(a, x) = q</c>.</returns>
    /// <exception cref="NotSupportedException">a outside (0, 1).</exception>
    internal static double Igamci(double a, double q)
    {
        RequireSmallShape(a);
        if (double.IsNaN(q)) return QuietNaN;
        if (q < 0.0 || q > 1.0) return QuietNaN;
        if (q == 0.0) return double.PositiveInfinity;
        if (q == 1.0) return 0.0;
        if (q > 0.9) return Igami(a, 1 - q);
        double x = FindInverseGamma(a, 1 - q, q);
        for (int i = 0; i < 3; i++)
        {
            double fac = IgamFac(a, x);
            if (fac == 0.0) return x;
            double fFp = (Igamc(a, x) - q) * x / (-fac);
            double fppFp = -1.0 + (a - 1) / x;
            x = double.IsInfinity(fppFp) ? x - fFp : x - fFp / (1.0 - 0.5 * fFp * fppFp);
        }
        return x;
    }

    /// <summary>Refuse a shape outside the ported paths.</summary>
    /// <param name="a">The shape.</param>
    /// <exception cref="NotSupportedException">a is not in (0, 1): SciPy's other paths need the C runtime's log1p or
    ///     an asymptotic series, which this port does not reproduce.</exception>
    private static void RequireSmallShape(double a)
    {
        if (!(a > 0 && a < 1))
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                $"ScipyCephes ports SciPy's incomplete gamma for 0 < a < 1 only (chi2 df=1 uses a = 0.5); got a = {PythonRepr.FloatRepr(a)}."));
    }
}
