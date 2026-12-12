using System;
using AwesomeAssertions;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Visualization;
using OptunaSharp.Visualization.Plotly;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Visualization data-layer parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>).
///     Expected behavior is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Fixed on 2026-12-12; the tests stay as
///     regression guards.
/// </summary>
[TestClass]
public class Run4VisualizationParityBugTests
{
    /// <summary>
    ///     QA-107 (fixed 2026-12-12): <c>plot_rank</c>'s data layer must fail on a NaN target value as Optuna's
    ///     <c>_get_rank_info</c> does. <c>_get_order_with_same_order_averaging</c> computes each rank as
    ///     <c>sum(indices) / len(indices)</c> over the positions where the sorted array equals the value. NaN equals
    ///     nothing, so that is Python's int <c>0 / 0</c>, and Optuna raises <c>ZeroDivisionError: division by zero</c>.
    ///     The port's <c>OrderWithSameOrderAveraging</c> divided doubles, returned a NaN rank, and <c>Rank.GetInfo</c>
    ///     succeeded. <c>PlotlyVisualization.PlotRank</c> then failed further on, inside the colour conversion, with
    ///     <c>FormatException: The input string 'nan' was not in a correct format.</c> It now raises
    ///     <see cref="DivideByZeroException" /> where Optuna raises.
    /// </summary>
    /// <remarks>
    ///     <para>A NaN target value can only come from a custom <c>target</c>, because <c>tell</c> fails a trial whose
    ///     value is NaN. For example, a target that reads a missing user attribute or divides two objectives. The port
    ///     maps Python's incidental <c>ZeroDivisionError</c> to <see cref="DivideByZeroException" /> with Python's
    ///     message, as QA-80 did for cmaes' separable CMA (<c>SepCma</c>), and that is what this test expects.</para>
    ///     <para>Observed 2026-12-11: Optuna 5.0.0's <c>_get_rank_info(study, None, target, "Objective Value")</c> and
    ///     <c>plot_rank(study, target=target)</c> both raise <c>ZeroDivisionError: division by zero</c> on four trials
    ///     whose target is NaN for trial 1. The port's <c>Rank.GetInfo</c> returned <c>zs = [3.0, nan, 2.0, 4.0]</c> with
    ///     colour index NaN for trial 1. On the same studies without NaN (numeric, bool, string, <c>None</c> and int/float
    ///     categoricals, log ints, step floats, ±inf values, missing parameters, a single trial, a constant column),
    ///     <c>Rank.GetInfo</c>, <c>Contour.GetInfo</c>, <c>SlicePlot.GetPlotInfo</c> and
    ///     <c>ParallelCoordinate.GetInfo</c> all match Optuna exactly, warnings included.</para>
    /// </remarks>
    [TestMethod]
    public void Rank_NanTargetValue_RaisesZeroDivisionLikeOptuna()
    {
        var study = FourTrialStudy();

        Action act = () => Rank.GetInfo(study, target: NanForTrialOne);

        // Exact and case-sensitive: WithMessage is a case-insensitive wildcard match, looser than a verbatim message needs.
        act.Should().Throw<DivideByZeroException>().Which.Message.Should().Be("division by zero");
    }

    /// <summary>
    ///     QA-107 (fixed 2026-12-12), the chart half: <c>PlotlyVisualization.PlotRank</c> raises the same
    ///     <see cref="DivideByZeroException" /> as Optuna's <c>plot_rank(study, target=target)</c>, which raises
    ///     <c>ZeroDivisionError: division by zero</c>. Before the fix the call got past the data layer and failed in the
    ///     colour conversion with a <see cref="FormatException" /> about the string <c>'nan'</c>, an error that named
    ///     neither the target nor the division.
    /// </summary>
    /// <remarks>Observed 2026-12-11 with Optuna 5.0.0 on the same four trials as the data-layer test.</remarks>
    [TestMethod]
    public void PlotRank_NanTargetValue_RaisesZeroDivisionLikeOptuna()
    {
        var study = FourTrialStudy();

        Action act = () => PlotlyVisualization.PlotRank(study, target: NanForTrialOne);

        act.Should().Throw<DivideByZeroException>().Which.Message.Should().Be("division by zero");
    }

    /// <summary>
    ///     A single-objective study of four completed trials over one float parameter <c>x</c>, with objective values
    ///     3, 1, 2 and 4: the study the QA-107 observation used.
    /// </summary>
    /// <returns>The study, with its trials added directly through <c>AddTrial</c>.</returns>
    private static Study FourTrialStudy()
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
        return study;
    }

    /// <summary>A custom target that is NaN for trial 1 and the objective value for every other trial.</summary>
    /// <param name="trial">A completed trial of <see cref="FourTrialStudy" />.</param>
    /// <returns>NaN for trial number 1, else the trial's value.</returns>
    private static double NanForTrialOne(FrozenTrial trial) => trial.Number == 1 ? double.NaN : trial.Value!.Value;
}
