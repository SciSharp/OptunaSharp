using System;
using System.IO;
using System.Text.Json;
using AwesomeAssertions;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests.Internal;

/// <summary>
///     Pins <see cref="ScipyCephes" /> (the bit-exact ports of SciPy's <c>ndtr</c> and <c>gammaincinv</c> that cmaes'
///     CMAwM margin correction reaches through <c>scipy.stats.norm.cdf</c> and <c>scipy.stats.chi2.ppf(df=1)</c>) to
///     SciPy 1.18.1 itself.
///     <list type="bullet">
///         <item><description>
///             On Windows: the committed corpus <c>oracle/scipy_cephes.json</c> (SciPy 1.18.1, win-amd64, recorded by
///             <c>oracle/gen_scipy_cephes_oracle.py</c>) is replayed with no Python: <c>ndtr</c>, <c>chi2.ppf(df=1)</c>,
///             <c>gammaincinv</c> (a from 1e-6 to 0.9), <c>gammainc</c> and <c>gammaincc</c>, every value bit for bit.
///         </description></item>
///         <item><description>
///             On every OS: the special values SciPy's <c>rv_continuous</c> wrappers return, and the refusal of shapes
///             outside the ported paths.
///         </description></item>
///     </list>
///     The corpus is Windows-only because the cephes code calls the platform's exp / log / pow (the UCRT there), as
///     .NET's <see cref="Math" /> does; another platform's libm may round a last place differently.
/// </summary>
[TestClass]
public class ScipyCephesOracleTests
{
    /// <summary>Loads the committed SciPy corpus copied next to the test assembly.</summary>
    /// <returns>The corpus root: <c>ndtr</c>, <c>chi2_ppf_df1</c>, <c>gammaincinv</c>, <c>gammainc</c>, <c>gammaincc</c>.</returns>
    /// <exception cref="FileNotFoundException">The corpus was not copied to the output directory.</exception>
    private static JsonElement LoadCorpus()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "oracle", "scipy_cephes.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
    }

    /// <summary>Decodes a corpus entry: 16 hex digits of an IEEE-754 bit pattern, sign of zero and NaN payload kept.</summary>
    /// <param name="element">A JSON string holding the bit pattern.</param>
    /// <returns>The exact double the pattern encodes.</returns>
    private static double FromBits(JsonElement element)
        => BitConverter.Int64BitsToDouble(unchecked((long)Convert.ToUInt64(element.GetString(), 16)));

    /// <summary>A double's bit pattern as 16 lowercase hex digits, for messages.</summary>
    /// <param name="value">The double.</param>
    /// <returns>The hex text.</returns>
    private static string Bits(double value) => BitConverter.DoubleToInt64Bits(value).ToString("x16");

    /// <summary>Skips (Inconclusive) off Windows: the corpus records Windows SciPy, whose cephes code calls the UCRT.</summary>
    /// <exception cref="AssertInconclusiveException">The test runs on a platform other than Windows.</exception>
    private static void RequireWindows()
    {
        if (!OperatingSystem.IsWindows())
            Assert.Inconclusive("The SciPy corpus is a win-amd64 pin: SciPy's cephes code calls the platform libm.");
    }

    /// <summary>Replays one corpus array of <c>[input..., expected]</c> rows through a function, bit for bit.</summary>
    /// <param name="rows">The corpus array.</param>
    /// <param name="arity">How many inputs a row holds before its expected value.</param>
    /// <param name="function">The ported function.</param>
    /// <param name="name">The function's name, for messages.</param>
    private static void Replay(JsonElement rows, int arity, Func<double[], double> function, string name)
    {
        int count = 0;
        foreach (var row in rows.EnumerateArray())
        {
            var inputs = new double[arity];
            for (int i = 0; i < arity; i++) inputs[i] = FromBits(row[i]);
            double expected = FromBits(row[arity]);
            double actual = function(inputs);
            // NaN carries SciPy's payload too, so the bit patterns are compared, not the values.
            Bits(actual).Should().Be(Bits(expected), $"{name}({string.Join(", ", inputs)}) [row {count}]");
            count++;
        }
        count.Should().BeGreaterThan(0, $"the corpus holds {name} rows");
    }

    /// <summary>ndtr matches SciPy's bits on every corpus argument: the erf range, both erfc ranges, the tails.</summary>
    [TestMethod]
    [WindowsOnly]
    public void Ndtr_MatchesSciPyBitForBit()
    {
        RequireWindows();
        Replay(LoadCorpus().GetProperty("ndtr"), 1, x => ScipyCephes.Ndtr(x[0]), "ndtr");
    }

    /// <summary>chi2.ppf(q, df=1) (2 * gammaincinv(0.5, q) under rv_continuous.ppf) matches SciPy's bits.</summary>
    [TestMethod]
    [WindowsOnly]
    public void Chi2PpfDf1_MatchesSciPyBitForBit()
    {
        RequireWindows();
        Replay(LoadCorpus().GetProperty("chi2_ppf_df1"), 1, q => ScipyCephes.Chi2PpfDf1(q[0]), "chi2.ppf");
    }

    /// <summary>gammaincinv(a, p) for a from 1e-6 to 0.9 matches SciPy's bits: every first-guess branch, both tails.</summary>
    [TestMethod]
    [WindowsOnly]
    public void Gammaincinv_MatchesSciPyBitForBit()
    {
        RequireWindows();
        Replay(LoadCorpus().GetProperty("gammaincinv"), 2, v => ScipyCephes.Igami(v[0], v[1]), "gammaincinv");
    }

    /// <summary>gammainc and gammaincc match SciPy's bits: the series, the continued fraction, the Lanczos window.</summary>
    [TestMethod]
    [WindowsOnly]
    public void Gammainc_And_Gammaincc_MatchSciPyBitForBit()
    {
        RequireWindows();
        var corpus = LoadCorpus();
        Replay(corpus.GetProperty("gammainc"), 2, v => ScipyCephes.Igam(v[0], v[1]), "gammainc");
        Replay(corpus.GetProperty("gammaincc"), 2, v => ScipyCephes.Igamc(v[0], v[1]), "gammaincc");
    }

    /// <summary>The wrappers return SciPy's special values: the support's ends, NaN outside it and for a bad scale.</summary>
    [TestMethod]
    public void Wrappers_ReturnSciPysSpecialValues()
    {
        ScipyCephes.Chi2PpfDf1(0.0).Should().Be(0.0);
        ScipyCephes.Chi2PpfDf1(1.0).Should().Be(double.PositiveInfinity);
        double.IsNaN(ScipyCephes.Chi2PpfDf1(-0.1)).Should().BeTrue();
        double.IsNaN(ScipyCephes.Chi2PpfDf1(1.1)).Should().BeTrue();
        double.IsNaN(ScipyCephes.Chi2PpfDf1(double.NaN)).Should().BeTrue();
        double.IsNaN(ScipyCephes.NormCdf(0.3, 0.0, 0.0)).Should().BeTrue("rv_continuous answers NaN unless scale > 0");
        ScipyCephes.NormCdf(double.PositiveInfinity, 0.0, 1.0).Should().Be(1.0);
        ScipyCephes.NormCdf(double.NegativeInfinity, 0.0, 1.0).Should().Be(0.0);
        ScipyCephes.Ndtr(0.0).Should().Be(0.5);
    }

    /// <summary>Shapes outside the ported 0 &lt; a &lt; 1 paths throw instead of answering what SciPy might not.</summary>
    [TestMethod]
    public void IncompleteGamma_RefusesShapesOutsideThePortedPaths()
    {
        foreach (double a in new[] { 0.0, 1.0, 2.5, 25.0, -0.5 })
        {
            ((Action)(() => ScipyCephes.Igami(a, 0.3))).Should().Throw<NotSupportedException>($"a = {a}");
            ((Action)(() => ScipyCephes.Igam(a, 0.3))).Should().Throw<NotSupportedException>($"a = {a}");
            ((Action)(() => ScipyCephes.Igamc(a, 0.3))).Should().Throw<NotSupportedException>($"a = {a}");
        }
    }
}
