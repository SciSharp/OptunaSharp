using System;
using System.Reflection;
using AwesomeAssertions;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Supply-chain bugs in the test projects' dependency graph found by QA run 4 (2026-12-11,
///     <c>docs/qa/QA_RUN4_2026-12-11.md</c>). The test fails today and passes once fixed, at which point its
///     <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4SupplyChainBugTests
{
    /// <summary>The first System.Text.Json 10.0 release outside both advisories (vulnerable <c>&gt;= 10.0.0, &lt;= 10.0.15</c>).</summary>
    private static readonly Version FirstPatchedSystemTextJson10 = new(10, 0, 16);

    /// <summary>
    ///     QA-104: every test project resolves the System.Text.Json <b>package</b> 10.0.10 on net8.0, through MSTest 4.5.2
    ///     → Microsoft.Testing.Extensions.CodeCoverage 18.12.0 (directly, and via Microsoft.Extensions.DependencyModel
    ///     10.0.10). Two Microsoft advisories published on 2026-12-10 and 2026-12-11 cover System.Text.Json
    ///     <c>&gt;= 10.0.0, &lt;= 10.0.15</c> (patched in 10.0.16), each a ".NET Denial of Service Vulnerability"
    ///     rated high: GHSA-jhxf-6qff-p2jg (CVE-2026-128145) and GHSA-mr7c-36pq-2g89 (CVE-2026-136570). Every net8.0
    ///     test build warns NU1903.
    /// </summary>
    /// <remarks>
    ///     Test-only: no shipped package depends on System.Text.Json (a rescan of all 20 <c>src</c> projects with
    ///     <c>dotnet list package --vulnerable --include-transitive</c> lists only QA-101's MySqlConnector), and the
    ///     dependency path is the test framework's code-coverage extension (<c>dotnet nuget why</c>). The usual fix is a
    ///     test-wide System.Text.Json ≥ 10.0.16 reference on net8.0, or an MSTest release whose coverage extension
    ///     depends on a patched build. On net10.0 the assembly is the shared framework's, which follows the machine's
    ///     installed runtime (the same advisories cover Microsoft.NETCore.App 10.0.0–10.0.15), not anything this
    ///     repository references, so the check is Inconclusive there. The informational version is the package version
    ///     (<c>10.0.10+f7d9…</c>); the file version (<c>10.0.1026.32716</c>) is not.
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    ///     The loaded System.Text.Json carries no informational version, so its package version cannot be read (never
    ///     the case for Microsoft's builds; it would mean a hand-built assembly).
    /// </exception>
    [TestMethod]
    [OpenBugs]
    public void TestHost_SystemTextJson_IsOutsideTheDecember2026DotNetDosAdvisories()
    {
#if NET8_0
        Assembly json = typeof(System.Text.Json.JsonSerializer).Assembly;
        string informational = json.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
            ?? throw new InvalidOperationException("System.Text.Json carries no informational version.");
        var version = Version.Parse(informational.Split('+')[0]);

        // The net8.0 shared framework's own 8.0 copy is not in the advisories' ranges; only the 10.0 package line is.
        bool affected = version.Major == 10 && version < FirstPatchedSystemTextJson10;
        affected.Should().BeFalse(
            $"the test host loads System.Text.Json {informational}, inside GHSA-jhxf-6qff-p2jg / GHSA-mr7c-36pq-2g89 " +
            "(10.0.0 to 10.0.15, patched in 10.0.16)");
#else
        Assert.Inconclusive("On net10.0 System.Text.Json is the shared framework's, which follows the installed runtime.");
#endif
    }
}
