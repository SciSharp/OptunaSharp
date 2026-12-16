using System;
using System.Globalization;

namespace OptunaSharp.Tests;

/// <summary>
///     Runs the whole unit suite under a culture of your choice: set <c>OPTUNASHARP_TEST_CULTURE</c> (for example
///     <c>sv-SE</c>, whose minus sign is U+2212, or <c>ar-SA</c>, <c>fa-IR</c>, <c>he-IL</c>, <c>de-DE</c>, <c>tr-TR</c>)
///     and every test thread formats and parses with it. Python's messages never depend on the locale, so every test
///     that compares a message with Optuna's text then doubles as a culture check of that message.
/// </summary>
/// <remarks>
///     <para>
///         Added with the 1.2.0 culture sweep (2026-12-16), which made 389 formatting sites invariant: the suite passed
///         under sv-SE, ar-SA and fa-IR with this switch. Unset (the default, and CI), nothing changes and the machine's
///         culture applies, as before.
///     </para>
///     <para>
///         The culture becomes the process default (<see cref="CultureInfo.DefaultThreadCurrentCulture" />), so it also
///         reaches the thread-pool and <c>nJobs</c> threads the tests start; tests that set their own culture
///         (<c>CultureParityBugTests.WithCulture</c>) still win for their duration. An unknown name fails every test of
///         the run at assembly initialization rather than silently running under the machine's culture.
///     </para>
/// </remarks>
[TestClass]
public class TestCulture
{
    /// <summary>The environment variable naming the culture the suite runs under (unset: the machine's culture).</summary>
    public const string Variable = "OPTUNASHARP_TEST_CULTURE";

    /// <summary>Applies <see cref="Variable" />'s culture to the whole test process before the first test runs.</summary>
    /// <param name="context">MSTest's assembly context (unused).</param>
    /// <exception cref="CultureNotFoundException">The variable names a culture this .NET runtime does not know.</exception>
    [AssemblyInitialize]
    public static void ApplyRequestedCulture(TestContext context)
    {
        string? name = Environment.GetEnvironmentVariable(Variable);
        if (string.IsNullOrWhiteSpace(name))
            return;
        // GetCultureInfo throws for an unknown name, which MSTest reports against every test: a typo cannot pass as a
        // culture run. Both defaults are set so formatting (CurrentCulture) and resources (CurrentUICulture) agree.
        var culture = CultureInfo.GetCultureInfo(name.Trim());
        CultureInfo.DefaultThreadCurrentCulture = culture;
        CultureInfo.DefaultThreadCurrentUICulture = culture;
        CultureInfo.CurrentCulture = culture;
        CultureInfo.CurrentUICulture = culture;
    }
}
