using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using AwesomeAssertions;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Documentation bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>): published examples that
///     did not compile. Fixed on 2026-12-12; the test stays as a regression guard.
/// </summary>
/// <remarks>
///     The tests read the Markdown from the repository, found by walking up from the test binaries to
///     <c>SciSharp.OptunaSharp.sln</c>. A build outside the source tree (an <c>--artifacts-path</c> on another drive) has
///     no such ancestor, and the tests then report Inconclusive instead of failing for a reason that is not the bug.
/// </remarks>
[TestClass]
public class Run4DocsBugTests
{
    /// <summary>
    ///     QA-98 (fixed 2026-12-12): the Plotly integration page's first example ("Create and export a chart",
    ///     <c>docs/website-src/integrations/visualization/plotly.md</c>) could not compile. It imported both
    ///     <c>Plotly.NET</c> (for <c>GenericChart</c> and <c>GenericChart.toJson</c>) and <c>Plotly.NET.CSharp</c>, then
    ///     called <c>chart.SaveHtml("history.html")</c> and <c>chart.Show()</c> as extension methods. Both namespaces
    ///     define a <c>GenericChartExtensions</c> class with <c>SaveHtml</c> and <c>Show</c> extensions on
    ///     <c>GenericChart</c>, so the C# compiler reported CS0121 ("The call is ambiguous between ...") at both calls,
    ///     and a reader who pasted the example got two errors. The block now imports <c>Plotly.NET.CSharp</c> alone and
    ///     writes <c>Plotly.NET.GenericChart</c> in full, and the prose under it says why.
    /// </summary>
    /// <remarks>
    ///     Verified on 2026-12-11 by compiling the block verbatim against <c>OptunaSharp.Visualization.Plotly</c>
    ///     (Plotly.NET 5.1.0, Plotly.NET.CSharp 0.13.0): <c>CS0121 ... 'Plotly.NET.GenericChartExtensions.SaveHtml(
    ///     GenericChart, string, FSharpOption&lt;bool&gt;)' and 'Plotly.NET.CSharp.GenericChartExtensions.SaveHtml(...)'</c>,
    ///     and the same for <c>Show</c>. The package README avoids it by importing one namespace per block. The check
    ///     below is that compiler condition, computed rather than hard-coded: the extension-method names both
    ///     <c>GenericChartExtensions</c> classes define (found by reflection over the referenced assemblies), called
    ///     unqualified on an instance in a block that imports both namespaces. Calling the method through one class
    ///     (<c>Plotly.NET.CSharp.GenericChartExtensions.SaveHtml(chart, ...)</c>) or dropping one import fixes it.
    /// </remarks>
    [TestMethod]
    public void PlotlyPage_ExamplesDoNotCallAmbiguousGenericChartExtensions()
    {
        string? root = FindRepositoryRoot();
        if (root is null)
            Assert.Inconclusive("The repository (SciSharp.OptunaSharp.sln) is not an ancestor of the test binaries.");

        string page = Path.Combine(root, "docs", "website-src", "integrations", "visualization", "plotly.md");
        string markdown = File.ReadAllText(page);
        var ambiguous = AmbiguousGenericChartExtensions();
        // The premise of the check: Plotly.NET and Plotly.NET.CSharp both extend GenericChart with these names. If a
        // package update removed the overlap, the page could no longer be wrong this way and the list would be empty.
        ambiguous.Should().Contain(new[] { "SaveHtml", "Show" });

        var offences = new List<string>();
        int blockNumber = 0;
        foreach (Match block in Regex.Matches(markdown, @"```csharp\r?\n(?<code>.*?)```", RegexOptions.Singleline))
        {
            blockNumber++;
            string code = block.Groups["code"].Value;
            // Only a block that imports both namespaces makes the unqualified call ambiguous.
            bool importsBoth = Regex.IsMatch(code, @"^\s*using\s+Plotly\.NET\s*;", RegexOptions.Multiline)
                && Regex.IsMatch(code, @"^\s*using\s+Plotly\.NET\.CSharp\s*;", RegexOptions.Multiline);
            if (!importsBoth)
                continue;
            int line = markdown[..block.Index].Count(c => c == '\n') + 2;
            foreach (string name in ambiguous)
            {
                // An instance call `x.Name(`; a call through the class (`...GenericChartExtensions.Name(`) is unambiguous.
                foreach (Match call in Regex.Matches(code, $@"(?<!GenericChartExtensions)\.{name}\s*\("))
                {
                    int callLine = line + code[..call.Index].Count(c => c == '\n');
                    offences.Add($"block {blockNumber} (plotly.md line {callLine}): .{name}(...)");
                }
            }
        }

        // Joined, so a failure lists every offending call (a collection assertion prints only the first item).
        string.Join("; ", offences).Should().BeEmpty(
            "a block that imports both Plotly.NET and Plotly.NET.CSharp cannot call an extension both define without " +
            "CS0121, so the published example does not compile");
    }

    /// <summary>
    ///     The names of the extension methods that both <c>Plotly.NET.GenericChartExtensions</c> and
    ///     <c>Plotly.NET.CSharp.GenericChartExtensions</c> define, read from the assemblies the test references through
    ///     <c>OptunaSharp.Visualization.Plotly</c>.
    /// </summary>
    /// <returns>The shared names, in ordinal order.</returns>
    /// <exception cref="InvalidOperationException">One of the two classes is missing from the loaded Plotly assemblies.</exception>
    private static IReadOnlyList<string> AmbiguousGenericChartExtensions()
    {
        // Load both packages through types the test certainly references, then find each extensions class by name:
        // the F# Plotly.NET module and the C# wrapper's static class are not visible as C# types under one name.
        Assembly fsharp = typeof(Plotly.NET.GenericChart).Assembly;
        Assembly csharp = typeof(Plotly.NET.CSharp.Chart).Assembly;
        Type fsharpExtensions = fsharp.GetType("Plotly.NET.GenericChartExtensions")
            ?? throw new InvalidOperationException("Plotly.NET.GenericChartExtensions not found.");
        Type csharpExtensions = csharp.GetType("Plotly.NET.CSharp.GenericChartExtensions")
            ?? throw new InvalidOperationException("Plotly.NET.CSharp.GenericChartExtensions not found.");
        return ExtensionNames(fsharpExtensions).Intersect(ExtensionNames(csharpExtensions))
            .OrderBy(n => n, StringComparer.Ordinal).ToList();

        static IEnumerable<string> ExtensionNames(Type type) => type
            .GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => m.IsDefined(typeof(ExtensionAttribute), inherit: false))
            .Select(m => m.Name)
            .Distinct();
    }

    /// <summary>
    ///     Walks up from the test binaries to the directory that holds <c>SciSharp.OptunaSharp.sln</c>.
    /// </summary>
    /// <returns>The repository root, or <see langword="null" /> when the binaries were built outside the tree.</returns>
    private static string? FindRepositoryRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "SciSharp.OptunaSharp.sln")))
                return dir.FullName;
        }
        return null;
    }
}
