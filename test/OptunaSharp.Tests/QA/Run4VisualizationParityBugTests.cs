using System;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Visualization;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Visualization data-layer parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>).
///     Expected behavior is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each test fails today and passes once
///     fixed, at which point its <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4VisualizationParityBugTests
{
    /// <summary>
    ///     QA-107: <c>plot_rank</c>'s data layer must fail on a NaN target value as Optuna's <c>_get_rank_info</c> does.
    ///     <c>_get_order_with_same_order_averaging</c> computes each rank as <c>sum(indices) / len(indices)</c> over the
    ///     positions where the sorted array equals the value. NaN equals nothing, so that is Python's int <c>0 / 0</c>,
    ///     and Optuna raises <c>ZeroDivisionError: division by zero</c>. The port's <c>OrderWithSameOrderAveraging</c>
    ///     divides doubles, returns a NaN rank, and <c>Rank.GetInfo</c> succeeds.
    ///     <c>PlotlyVisualization.PlotRank</c> then fails further on, inside the colour conversion, with
    ///     <c>FormatException: The input string 'nan' was not in a correct format.</c>
    /// </summary>
    /// <remarks>
    ///     <para>A NaN target value can only come from a custom <c>target</c>, because <c>tell</c> fails a trial whose
    ///     value is NaN. For example, a target that reads a missing user attribute or divides two objectives. The
    ///     helper's own comment calls NaN "an edge case". The port maps Python's incidental <c>ZeroDivisionError</c> to
    ///     <see cref="DivideByZeroException" /> with Python's message, as QA-80 did for cmaes' separable CMA
    ///     (<c>SepCma</c>), and that is what this test expects.</para>
    ///     <para>Observed 2026-12-11: Optuna 5.0.0's <c>_get_rank_info(study, None, target, "Objective Value")</c> and
    ///     <c>plot_rank(study, target=target)</c> both raise <c>ZeroDivisionError: division by zero</c> on four trials
    ///     whose target is NaN for trial 1. The port's <c>Rank.GetInfo</c> returns <c>zs = [3.0, nan, 2.0, 4.0]</c> with
    ///     colour index NaN for trial 1. On the same studies without NaN (numeric, bool, string, <c>None</c> and int/float
    ///     categoricals, log ints, step floats, ±inf values, missing parameters, a single trial, a constant column),
    ///     <c>Rank.GetInfo</c>, <c>Contour.GetInfo</c>, <c>SlicePlot.GetPlotInfo</c> and
    ///     <c>ParallelCoordinate.GetInfo</c> all match Optuna exactly, warnings included.</para>
    /// </remarks>
    [TestMethod]
    [OpenBugs]
    public void Rank_NanTargetValue_RaisesZeroDivisionLikeOptuna()
    {
        var study = Optuna.CreateStudy();
        var x = new FloatDistribution(0, 1);
        double[] values = { 3.0, 1.0, 2.0, 4.0 };
        for (int i = 0; i < values.Length; i++)
        {
            var p = new OrderedDict<string, object?> { ["x"] = 0.1 + 0.2 * i };
            var d = new OrderedDict<string, BaseDistribution> { ["x"] = x };
            study.AddTrial(FrozenTrial.CreateTrial(value: values[i], @params: p, distributions: d));
        }

        Action act = () => Rank.GetInfo(study, target: t => t.Number == 1 ? double.NaN : t.Value!.Value);

        act.Should().Throw<DivideByZeroException>().WithMessage("division by zero");
    }
}
