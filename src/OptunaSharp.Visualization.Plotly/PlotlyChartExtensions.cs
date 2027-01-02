using System;
using System.IO;
using OptunaSharp.Internal;
using System.Text;
using OptunaSharp.Visualization.Plotly.Internal;
using Plotly.NET;

namespace OptunaSharp.Visualization.Plotly;

/// <summary>
///     Golden-standard Plotly.NET customization for OptunaSharp charts. Every
///     <c>PlotlyVisualization.Plot*</c> returns a <see cref="GenericChart" />, so you extend it the
///     idiomatic Plotly.NET way. Most of the fluent surface already ships in Plotly.NET core (the
///     <c>Plotly.NET</c> namespace) — <c>.WithConfig</c>, <c>.WithLayout</c>, <c>.WithLayoutStyle</c>,
///     <c>.WithSize</c>, <c>.WithTitle</c>, <c>.WithMarginSize</c>, … — so a single
///     <c>using Plotly.NET;</c> gives you them:
///     <code>
///     PlotlyVisualization.PlotOptimizationHistory(study)
///         .WithConfig(config)     // Plotly.NET core: interactivity / static export
///         .WithSize(900, 500)     // Plotly.NET core
///         .WithDisplayOptions(display);   // added here — see below
///     </code>
///     This class adds only what Plotly.NET's fluent surface is <b>missing</b>:
///     <see cref="ToHtml" /> and <see cref="WriteHtml" /> (a page that is safe whatever texts the chart
///     holds, also without network access), <see cref="WithDisplayOptions" /> (Plotly.NET core has no
///     fluent setter for the HTML <see cref="DisplayOptions" />) and <see cref="WithCustomization" />
///     (apply a <see cref="PlotlyChartCustomization" /> bundle in one call — the same thing the
///     <c>Plot*</c> customization overloads do).
/// </summary>
public static class PlotlyChartExtensions
{
    /// <summary>
    ///     The chart as a complete HTML page: plotly.py's <c>figure.to_html()</c>. Serve it as <c>text/html</c>, or mail it.
    /// </summary>
    /// <param name="chart">The chart, from this package or built with Plotly.NET.</param>
    /// <param name="includePlotlyJs">
    ///     <c>true</c> writes plotly.js into the page (about 4 MB), so that it draws without network access; <c>false</c>, the
    ///     default, loads it from Plotly's content delivery network when the page is opened.
    /// </param>
    /// <returns>The page.</returns>
    /// <remarks>
    ///     Prefer it to Plotly.NET's own writers for a page that others open. Those put text into the page's script as it is. The
    ///     charts of this package are safe with either, but a title that you add yourself, such as
    ///     <c>.WithTitle(study.StudyName)</c>, is only safe here.
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="chart" /> is null.</exception>
    public static string ToHtml(this GenericChart chart, bool includePlotlyJs = false)
    {
        ArgumentNullException.ThrowIfNull(chart);
        foreach (Trace trace in GenericChart.getTraces(chart))
            ScriptText.Protect(trace);
        ScriptText.Protect(GenericChart.getLayout(chart));
        ScriptText.Protect(GenericChart.getConfig(chart));
        if (includePlotlyJs)
            chart = chart.WithDisplayOptions(DisplayOptions.setPlotlyReference(PlotlyJSReference.Full).Invoke(new DisplayOptions()));
        return GenericChart.toEmbeddedHTML(chart);
    }

    /// <summary>Writes the chart as a complete HTML page: plotly.py's <c>figure.write_html(path)</c>.</summary>
    /// <param name="chart">The chart, from this package or built with Plotly.NET.</param>
    /// <param name="path">The file, which is replaced when it exists. Its folder has to exist.</param>
    /// <param name="includePlotlyJs">Whether the page draws without network access; see <see cref="ToHtml" />.</param>
    /// <exception cref="ArgumentNullException"><paramref name="chart" /> or <paramref name="path" /> is null.</exception>
    /// <exception cref="IOException">The file cannot be written.</exception>
    /// <exception cref="UnauthorizedAccessException">The file cannot be written.</exception>
    public static void WriteHtml(this GenericChart chart, string path, bool includePlotlyJs = false)
    {
        ArgumentNullException.ThrowIfNull(path);
        string html = chart.ToHtml(includePlotlyJs);
        DurableFile.Publish(path, stream =>
        {
            using var writer = new StreamWriter(stream, new UTF8Encoding(false), leaveOpen: true);
            writer.Write(html);
        }, overwrite: true);
    }

    /// <summary>
    ///     Attach HTML <see cref="DisplayOptions" /> for the rendered page — document title, extra head
    ///     tags, description, chart-config display, … (Fills the gap left by Plotly.NET, whose fluent
    ///     surface has <c>.WithConfig</c>/<c>.WithLayout</c> but no <c>.WithDisplayOptions</c>.)
    /// </summary>
    /// <param name="chart">Chart to which the requested display settings are applied.</param>
    /// <param name="displayOptions">Plotly.NET HTML display settings to attach to the chart.</param>
    /// <returns>The chart returned by Plotly.NET with the requested display options attached.</returns>
    /// <remarks>
    ///     The options are merged into the chart's: what you leave out keeps its value. Until 1.2.0 they replaced them, and a
    ///     <c>new DisplayOptions()</c> without a plotly.js reference made a page that stayed blank.
    /// </remarks>
    public static GenericChart WithDisplayOptions(this GenericChart chart, DisplayOptions displayOptions)
        // Merged into a new object: Plotly.NET's addDisplayOptions would change the options of the chart it was given, too.
        => GenericChart.setDisplayOptions(
            DisplayOptions.combine(DisplayOptions.combine(new DisplayOptions(), GenericChart.getDisplayOptions(chart)), displayOptions),
            chart);

    /// <summary>
    ///     Apply a <see cref="PlotlyChartCustomization" /> bundle in one call: the <see cref="Layout" />
    ///     is merged first (via <c>GenericChart.addLayout</c>, so Optuna's title/axes survive and
    ///     config/display can still override), then the <see cref="Config" />
    ///     (<c>GenericChart.setConfig</c>), then the <see cref="DisplayOptions" />, merged as well
    ///     (<see cref="WithDisplayOptions" />). A <c>null</c> member is skipped. This is exactly what
    ///     the <c>PlotlyVisualization.Plot*(study, customization, …)</c> overloads do.
    /// </summary>
    /// <param name="chart">Chart to which the requested display settings are applied.</param>
    /// <param name="customization">Layout, interaction, and HTML display settings applied after creating the chart.</param>
    /// <returns>The chart after merging the layout and applying non-null config and display settings.</returns>
    public static GenericChart WithCustomization(this GenericChart chart, PlotlyChartCustomization customization)
    {
        if (customization.Layout is { } layout)
            chart = GenericChart.addLayout(layout, chart);
        if (customization.Config is { } config)
            chart = GenericChart.setConfig(config, chart);
        if (customization.DisplayOptions is { } displayOptions)
            chart = chart.WithDisplayOptions(displayOptions);
        return chart;
    }
}
