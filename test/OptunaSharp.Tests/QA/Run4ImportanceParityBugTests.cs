using System;
using AwesomeAssertions;
using OptunaSharp.Importance.PedAnova;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Importance parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected behavior
///     is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each was fixed on 2026-12-12 and its test kept as a
///     regression guard.
/// </summary>
[TestClass]
public class Run4ImportanceParityBugTests
{
    /// <summary>
    ///     QA-108 (fixed 2026-12-12; QA-16's PED-ANOVA instance): <c>PedAnovaImportanceEvaluator</c> must reject quantiles
    ///     outside <c>0 &lt; target_quantile &lt; region_quantile &lt;= 1</c> when it is constructed, as Optuna's
    ///     <c>assert 0.0 &lt; target_quantile &lt; region_quantile &lt;= 1.0, "condition ... must be satisfied"</c> does.
    ///     The port wrote that check as <c>Debug.Assert</c>, which the compiler removes from Release builds, the
    ///     configuration that ships. Invalid quantiles were therefore accepted: a target quantile at or above the region
    ///     quantile returned meaningless importances, and a zero, negative or above-one quantile threw
    ///     <see cref="IndexOutOfRangeException" /> later, during evaluation.
    /// </summary>
    /// <remarks>
    ///     Observed 2026-12-11. Optuna 5.0.0 raises <c>AssertionError: condition 0.0 &lt; `target_quantile` &lt;
    ///     `region_quantile` &lt;= 1.0 must be satisfied</c> for every pair below, the two NaN pairs included (checked
    ///     2026-12-12). Before the fix, on a 40-trial study driven by <c>x</c>, the Release port returned
    ///     <c>{y: 0.5, x: 0.5}</c> for <c>(0.5, 0.2)</c> and <c>(0.3, 0.3)</c>, where the valid default <c>(0.1, 1.0)</c> gives
    ///     <c>{x: 0.979…, y: 0.021…}</c>, and threw <c>IndexOutOfRangeException</c> for <c>(0, 1)</c>, <c>(0.1, 1.5)</c> and
    ///     <c>(-0.1, 0.5)</c>. The port maps Python's <c>AssertionError</c> to <see cref="ArgumentException" /> with the
    ///     assert's own message, as for QA-80's cmaes asserts in <c>Cma.cs</c>.
    /// </remarks>
    /// <param name="targetQuantile">The <c>target_quantile</c> argument; invalid together with <paramref name="regionQuantile" />.</param>
    /// <param name="regionQuantile">The <c>region_quantile</c> argument.</param>
    [TestMethod]
    [DataRow(0.5, 0.2)]
    [DataRow(0.3, 0.3)]
    [DataRow(0.0, 1.0)]
    [DataRow(0.1, 1.5)]
    [DataRow(-0.1, 0.5)]
    [DataRow(double.NaN, 0.5)]
    [DataRow(0.1, double.NaN)]
    public void PedAnova_InvalidQuantiles_RejectedAtConstructionLikeOptuna(double targetQuantile, double regionQuantile)
    {
        Action act = () => _ = new PedAnovaImportanceEvaluator(targetQuantile: targetQuantile, regionQuantile: regionQuantile);

        act.Should().Throw<ArgumentException>()
            .WithMessage("condition 0.0 < `target_quantile` < `region_quantile` <= 1.0 must be satisfied");
    }
}
