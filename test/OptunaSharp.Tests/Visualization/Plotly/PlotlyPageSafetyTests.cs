using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AwesomeAssertions;
using Newtonsoft.Json.Linq;
using OptunaSharp.Collections;
using OptunaSharp.Importance;
using OptunaSharp.Samplers;
using OptunaSharp.Terminator;
using OptunaSharp.Visualization.Plotly;
using Plotly.NET;

namespace OptunaSharp.Tests.Visualization.Plotly;

/// <summary>
///     Text from a study must stay text in a chart's page (production review 2026-12-25, CLOUD-6: a study or parameter named
///     <c>&lt;/script&gt;&lt;script&gt;…</c> ran as a script in the browser of every reader). A page is split into tags the way a
///     browser's rules for scripts do it; that a real Chrome sees the same is checked by the review's reproduction.
/// </summary>
[TestClass]
public class PlotlyPageSafetyTests
{
    private const string Evil = "</script><script>window.pwned=1</script>";
    private const string Comment = "<!--<script>";

    /// <summary>Everything a user may name: the study, the parameters, a category, an attribute, the objective.</summary>
    /// <param name="mark">The text that is put into every name.</param>
    /// <param name="objectives">The number of objectives.</param>
    /// <returns>The study.</returns>
    private static Study Named(string mark, int objectives = 1)
    {
        Study study = Optuna.CreateStudy(studyName: "study" + mark, sampler: new RandomSampler(1),
            directions: Enumerable.Repeat(StudyDirection.Minimize, objectives).ToArray());
        study.Optimize(trial =>
        {
            double x = trial.SuggestFloat("lr" + mark, -10, 10), y = trial.SuggestFloat("depth", 0, 1);
            string kind = trial.SuggestCategorical("kind" + mark, new[] { "a" + mark, "b" });
            trial.SetUserAttr("note" + mark, mark);
            if (objectives == 1)
                for (int step = 0; step < 3; step++)
                    trial.Report(x * x + step, step);
            return Enumerable.Range(0, objectives).Select(i => x * x + (i + 1) * y + (kind == "b" ? 1 : 0)).ToArray();
        }, nTrials: 24);
        return study;
    }

    /// <summary>Every kind of chart, of a study full of a text.</summary>
    /// <param name="mark">The text.</param>
    /// <returns>The charts by name.</returns>
    private static IEnumerable<(string Name, GenericChart Chart)> Charts(string mark)
    {
        Study one = Named(mark), other = Named("-other" + mark), two = Named(mark, objectives: 2);
        var fanova = new Func<FanovaImportanceEvaluator>(() => new FanovaImportanceEvaluator(seed: 0));
        yield return ("history", PlotlyVisualization.PlotOptimizationHistory(new[] { one, other }, targetName: "loss" + mark, target: t => t.Value!.Value));
        yield return ("edf", PlotlyVisualization.PlotEdf(new[] { one, other }));
        yield return ("intermediate", PlotlyVisualization.PlotIntermediateValues(one));
        yield return ("hypervolume", PlotlyVisualization.PlotHypervolumeHistory(two, new[] { 200.0, 200.0 }));
        yield return ("timeline", PlotlyVisualization.PlotTimeline(one));
        yield return ("importances", PlotlyVisualization.PlotParamImportances(one, fanova(), targetName: "loss" + mark, target: t => t.Value!.Value));
        yield return ("contour", PlotlyVisualization.PlotContour(one));
        yield return ("contour of two", PlotlyVisualization.PlotContour(one, @params: new[] { "lr" + mark, "kind" + mark }));
        yield return ("rank", PlotlyVisualization.PlotRank(one));
        yield return ("parallel", PlotlyVisualization.PlotParallelCoordinate(one));
        yield return ("slice", PlotlyVisualization.PlotSlice(one));
        yield return ("pareto", PlotlyVisualization.PlotParetoFront(two, targetNames: new[] { "first" + mark, "second" }));
        yield return ("terminator", PlotlyVisualization.PlotTerminatorImprovement(one, improvementEvaluator: new BestValueStagnationEvaluator()));
    }

    /// <summary>
    ///     The scripts of a page as a browser finds them: from a start tag to the first end tag, wherever that stands, except
    ///     that after <c>&lt;!--</c> and a nested start tag the first end tag does not count.
    /// </summary>
    /// <param name="html">The page.</param>
    /// <returns>The scripts' contents.</returns>
    private static List<string> Scripts(string html)
    {
        var scripts = new List<string>();
        for (int at = 0; Regex.Match(html[at..], "<script[^>]*>", RegexOptions.IgnoreCase) is { Success: true } start;)
        {
            int from = at + start.Index + start.Length;
            int end = html.IndexOf("</script", from, StringComparison.OrdinalIgnoreCase);
            string body = html[from..end];
            if (body.IndexOf("<!--", StringComparison.Ordinal) is >= 0 and var comment
                && body.IndexOf("<script", comment, StringComparison.OrdinalIgnoreCase) >= 0)
                body = html[from..html.IndexOf("</script", end + 1, StringComparison.OrdinalIgnoreCase)];
            scripts.Add(body);
            at = from + body.Length;
        }
        return scripts;
    }

    /// <summary>
    ///     With hostile names a page has the same scripts as with harmless ones, whoever writes it: Plotly.NET's own writer, which
    ///     every existing program uses, and this package's. The figure still carries the names letter by letter.
    /// </summary>
    [TestMethod]
    public void TextFromAStudy_NeverBecomesAScript()
    {
        foreach (string mark in new[] { Evil, Comment, Evil.ToUpperInvariant() })
        {
            var harmless = Charts("-plain").ToDictionary(c => c.Name, c => Scripts(GenericChart.toEmbeddedHTML(c.Chart)).Count);
            foreach (var (name, chart) in Charts(mark))
            {
                string page = GenericChart.toEmbeddedHTML(chart), own = chart.ToHtml();
                Scripts(page).Should().HaveCount(harmless[name], "{0} with {1}", name, mark);
                Scripts(own).Should().HaveCount(harmless[name], "{0} with {1}", name, mark);
                Scripts(own).Should().NotContain(s => s.StartsWith("window.pwned", StringComparison.OrdinalIgnoreCase));
                page.Should().Contain("<meta charset=\"utf-8\">");
            }
        }
    }

    /// <summary>What the chart shows is unchanged: the escaped spelling is only one of the page's, not of the figure.</summary>
    [TestMethod]
    public void TheFigure_StillHasTheNamesAsTheyAre()
    {
        var chart = PlotlyVisualization.PlotSlice(Named(Evil), @params: new[] { "kind" + Evil, "lr" + Evil });
        var figure = JObject.Parse(GenericChart.toFigureJson(chart));
        figure["layout"]!["xaxis"]!["title"]!.ToString().Should().Contain("kind" + Evil);
        figure["data"]![0]!["x"]!.Values<string>().Should().Contain("'a" + Evil + "'", "a category is shown as Python writes it");

        // An ordinary figure is not touched, so its tags stand in the page as in Python's.
        string plain = GenericChart.toFigureJson(PlotlyVisualization.PlotOptimizationHistory(Named("-plain")));
        plain.Should().NotContain("\\u003c");
    }

    /// <summary>
    ///     A title that a program adds after the chart was made goes past the chart's own protection; <c>ToHtml</c> and
    ///     <c>WriteHtml</c> protect it. The page can carry plotly.js itself.
    /// </summary>
    [TestMethod]
    public void ToHtml_ProtectsWhatWasAddedLater_AndCanWorkOffline()
    {
        Study study = Named(Evil);
        GenericChart chart = PlotlyVisualization.PlotOptimizationHistory(study).WithLayout(LayoutWithTitle(study.StudyName));
        string page = chart.ToHtml();
        Scripts(page).Should().NotContain(s => s.StartsWith("window.pwned"));
        page.Should().Contain("cdn.plot.ly/plotly-");

        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-{Guid.NewGuid():N}.html");
        try
        {
            File.WriteAllText(path, "previous");
            using var previous = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            chart.WriteHtml(path, includePlotlyJs: true);
            using var reader = new StreamReader(previous);
            reader.ReadToEnd().Should().Be("previous", "other readers must see a complete publication");
            string offline = File.ReadAllText(path);
            offline.Length.Should().BeGreaterThan(2_000_000);
            offline.Should().NotContain("src=\"https://cdn.plot.ly");
            chart.ToHtml().Length.Should().BeLessThan(1_000_000, "the choice belongs to one page, not to the chart");
        }
        finally
        {
            File.Delete(path);
        }

        static Layout LayoutWithTitle(string title)
        {
            var layout = new Layout();
            layout.SetValue("title", title);
            return layout;
        }
    }
}
