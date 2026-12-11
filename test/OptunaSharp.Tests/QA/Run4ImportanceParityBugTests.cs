using System;
using System.Diagnostics;
using System.Reflection;
using AwesomeAssertions;
using OptunaSharp.Importance.PedAnova;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Importance parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected behavior
///     is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each test fails today and passes once fixed, at which point
///     its <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4ImportanceParityBugTests
{
    /// <summary>
    ///     QA-108: <c>PedAnovaImportanceEvaluator</c> must reject quantiles outside
    ///     <c>0 &lt; target_quantile &lt; region_quantile &lt;= 1</c> when it is constructed, as Optuna's
    ///     <c>assert 0.0 &lt; target_quantile &lt; region_quantile &lt;= 1.0, "condition ... must be satisfied"</c> does.
    ///     The port writes that check as <see cref="Debug.Assert(bool, string)" />, which the compiler removes from
    ///     Release builds, the configuration that ships. Invalid quantiles are therefore accepted. A target quantile at
    ///     or above the region quantile returns meaningless importances; a zero, negative or above-one quantile
    ///     throws <see cref="IndexOutOfRangeException" /> later, during evaluation.
    /// </summary>
    /// <remarks>
    ///     <para>Observed 2026-12-11. Optuna 5.0.0 raises <c>AssertionError: condition 0.0 &lt; `target_quantile` &lt;
    ///     `region_quantile` &lt;= 1.0 must be satisfied</c> for all five pairs below. The Release port constructs them
    ///     all. On a 40-trial study driven by <c>x</c>, <c>(0.5, 0.2)</c> and <c>(0.3, 0.3)</c> return
    ///     <c>{y: 0.5, x: 0.5}</c>, while the valid default <c>(0.1, 1.0)</c> returns <c>{x: 0.979…, y: 0.021…}</c>.
    ///     <c>(0, 1)</c>, <c>(0.1, 1.5)</c> and <c>(-0.1, 0.5)</c> throw <c>IndexOutOfRangeException</c>. The port maps
    ///     Python's <c>AssertionError</c> to <see cref="ArgumentException" /> with the same text (QA-80's cmaes asserts
    ///     in <c>Cma.cs</c>), and that is what this test expects. A sweep of Optuna's message-carrying asserts found no
    ///     other user-facing one.</para>
    ///     <para>Against a Debug build of Core, the failing <see cref="Debug.Assert(bool, string)" /> would fail-fast the
    ///     test host, so the test reports Inconclusive there instead of running.</para>
    /// </remarks>
    /// <param name="targetQuantile">The <c>target_quantile</c> argument; invalid together with <paramref name="regionQuantile" />.</param>
    /// <param name="regionQuantile">The <c>region_quantile</c> argument.</param>
    [TestMethod]
    [OpenBugs]
    [DataRow(0.5, 0.2)]
    [DataRow(0.3, 0.3)]
    [DataRow(0.0, 1.0)]
    [DataRow(0.1, 1.5)]
    [DataRow(-0.1, 0.5)]
    public void PedAnova_InvalidQuantiles_RejectedAtConstructionLikeOptuna(double targetQuantile, double regionQuantile)
    {
        // A Debug Core keeps the Debug.Assert, whose failure terminates the process rather than throwing.
        var debuggable = typeof(PedAnovaImportanceEvaluator).Assembly.GetCustomAttribute<DebuggableAttribute>();
        if (debuggable is { IsJITOptimizerDisabled: true })
            Assert.Inconclusive("Core is a Debug build: its Debug.Assert would fail-fast the test host.");

        Action act = () => _ = new PedAnovaImportanceEvaluator(targetQuantile: targetQuantile, regionQuantile: regionQuantile);

        act.Should().Throw<ArgumentException>()
            .WithMessage("condition 0.0 < `target_quantile` < `region_quantile` <= 1.0 must be satisfied");
    }
}
