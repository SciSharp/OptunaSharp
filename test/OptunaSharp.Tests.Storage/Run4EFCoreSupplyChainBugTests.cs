using System;
using System.Diagnostics;
using AwesomeAssertions;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     Supply-chain bugs in the EF Core storage package found by QA run 4 (2026-12-11,
///     <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Fixed on 2026-12-12; the test stays as a regression guard.
/// </summary>
[TestClass]
public class Run4EFCoreSupplyChainBugTests
{
    /// <summary>The first MySqlConnector release outside GHSA-473q-m89c-ghf8's vulnerable range (<c>&lt; 2.6.1</c>).</summary>
    private static readonly Version FirstPatchedMySqlConnector = new(2, 6, 1, 0);

    /// <summary>
    ///     QA-101 (fixed 2026-12-12): <c>OptunaSharp.Storage.EFCore</c> reached MySQL through Pomelo, which resolved
    ///     MySqlConnector 2.3.5 on net8.0 (Pomelo 8.0.3) and 2.4.0 on net10.0 (Pomelo 9.0.0). GitHub advisory
    ///     GHSA-473q-m89c-ghf8 (published 2026-10-28, severity moderate, vulnerable <c>&lt; 2.6.1</c>, patched in 2.6.1):
    ///     "MySqlConnector: Account password disclosed to a man-in-the-middle in zero-configuration TLS mode (clear-text
    ///     password sent before certificate is verified)". Every consumer of the shipped package that did not pin
    ///     MySqlConnector itself got an affected driver. The storage project now references MySqlConnector 2.6.2
    ///     directly.
    /// </summary>
    /// <remarks>
    ///     <c>dotnet list src/OptunaSharp.Storage.EFCore package --vulnerable --include-transitive</c> listed it on both
    ///     TFMs; the 2026-10-27 release review's "no vulnerable packages" predates the advisory. This test project has no
    ///     MySqlConnector reference of its own, so the assembly it loads is the one the package's dependency graph
    ///     resolves: 2.4.0.0 / 2.3.5.0 before the fix, 2.6.2 after.
    /// </remarks>
    [TestMethod]
    public void MySqlDriver_IsOutsideTheGhsa473qVulnerableRange()
    {
        string location = typeof(MySqlConnector.MySqlConnection).Assembly.Location;
        // The assembly version of MySqlConnector 2.x is not the package version; the file version is (2.4.0.0 for 2.4.0).
        var fileVersion = Version.Parse(FileVersionInfo.GetVersionInfo(location).FileVersion!);

        fileVersion.Should().BeGreaterThanOrEqualTo(FirstPatchedMySqlConnector,
            "MySqlConnector < 2.6.1 sends the account password before it verifies the server certificate in " +
            "zero-configuration TLS mode (GHSA-473q-m89c-ghf8)");
    }
}
