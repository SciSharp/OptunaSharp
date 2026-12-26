using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using AwesomeAssertions;
using OptunaSharp;
using OptunaSharp.Cli;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Cli;

/// <summary>
///     Parity bugs in the <c>optunasharp</c> CLI, most of them found by the 2026-11-02 parity QA run
///     (<c>docs/qa/PARITY_QA_2026-11-02.md</c>, D52: 50 commands run through both <c>optuna</c> and
///     <c>optunasharp</c> on fresh SQLite storages, comparing exit codes, stdout and the user-visible stderr lines).
///     A test of the category <c>OpenBugs</c> fails today; the category goes when it is fixed.
/// </summary>
[TestClass]
public class CliParityBugTests
{
    private readonly List<string> _tempFiles = new();

    /// <summary>Deletes the SQLite files the tests created; a file still locked by a pool is left behind.</summary>
    [TestCleanup]
    public void Cleanup()
    {
        foreach (var f in _tempFiles)
        {
            try
            {
                if (File.Exists(f))
                    File.Delete(f);
            }
            catch (IOException)
            {
                // SQLite's connection pool may still hold the file on Windows; the temp folder is cleaned later.
            }
        }
    }

    /// <summary>Returns a URL for a new, empty SQLite file under the temp folder and remembers it for cleanup.</summary>
    /// <returns>A <c>sqlite:///</c> URL with forward slashes, as the CLI expects.</returns>
    private string FreshDbUrl()
    {
        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-cli-qa-{Guid.NewGuid():N}.db");
        _tempFiles.Add(path);
        return "sqlite:///" + path.Replace('\\', '/');
    }

    /// <summary>Runs the CLI in-process and captures what it writes to standard output.</summary>
    /// <param name="exitCode">The exit code <see cref="CliProgram.Run" /> returned.</param>
    /// <param name="args">The command line, without the executable name.</param>
    /// <returns>Everything written to <see cref="Console.Out" /> during the call.</returns>
    private static string Run(out int exitCode, params string[] args)
    {
        var original = Console.Out;
        var buffer = new StringWriter();
        Console.SetOut(buffer);
        try
        {
            exitCode = CliProgram.Run(args);
        }
        finally
        {
            Console.SetOut(original);
        }
        return buffer.ToString();
    }

    private const string FloatSpace =
        "{\"x\": {\"name\": \"FloatDistribution\", \"attributes\": {\"low\": 0.0, \"high\": 1.0, \"step\": null, \"log\": false}}}";

    /// <summary>
    ///     QA-35: <c>tell --values</c> must accept what Python's <c>float()</c> accepts, including <c>inf</c>; the port
    ///     parsed the option as <see cref="double" /> with .NET's rules, which reject <c>inf</c>, so the command printed
    ///     its help and exited 1 without telling the trial. <b>Fixed 2026-12-26.</b>
    /// </summary>
    /// <remarks>
    ///     Optuna: <c>optuna tell --study-name m --trial-number 0 --values 0.25 inf</c> logs "Told trial 0 with values
    ///     [0.25, inf] and state None." and the trial is COMPLETE with <c>[0.25, inf]</c>. .NET accepts
    ///     <c>Infinity</c> and <c>NaN</c> but not <c>inf</c> (nor <c>1_000</c>). The same parser is behind the known
    ///     catalog item on <c>--values</c> following the locale (de-DE reads <c>0.5</c> as <c>5</c>); parsing with
    ///     <c>PyFloat</c> semantics would fix both. Python's argparse itself rejects <c>-inf</c> (it looks like an
    ///     option), so only positive spellings matter.
    /// </remarks>
    [TestMethod]
    public void Tell_InfValue_AcceptedLikePythonFloat()
    {
        string url = FreshDbUrl();
        Run(out _, "create-study", "--study-name", "m", "--directions", "minimize", "maximize", "--storage", url);
        Run(out _, "ask", "--study-name", "m", "--storage", url, "--sampler", "RandomSampler",
            "--sampler-kwargs", "{\"seed\": 1}", "--search-space", FloatSpace);

        Run(out int exitCode, "tell", "--study-name", "m", "--storage", url, "--trial-number", "0", "--values", "0.25", "inf");

        exitCode.Should().Be(0);
        using var storage = new RDBStorage(url);
        var trial = Optuna.LoadStudy(studyName: "m", storage: storage).Trials[0];
        trial.State.Should().Be(TrialState.Complete);
        trial.Values.Should().Equal(0.25, double.PositiveInfinity);
    }

    /// <summary>
    ///     QA-36: YAML output must end its lines once; on Windows the port writes <c>CR CR LF</c>, because YamlDotNet's
    ///     text already carries <c>CR LF</c> and the console writer converts its line feeds again.
    /// </summary>
    /// <remarks>
    ///     The YAML format is documented as best-effort (PyYAML's exact bytes are not a target), but doubled carriage
    ///     returns are not a YAML difference: a file written with <c>&gt; out.yaml</c> shows a blank line after every
    ///     line in most editors, and tools that split on <c>\n</c> keep a stray <c>\r</c>. Linux (<c>\n</c> newlines)
    ///     is unaffected, so this test only failed on Windows. <b>Fixed 2026-11-12</b> by QA-61 of the 2026-11-10 run:
    ///     <c>-f yaml</c> is now <c>PyYamlSafeDump</c>, which writes <c>\n</c> only, and the printer translates each once.
    /// </remarks>
    [TestMethod]
    public void TrialsYaml_LinesEndOnce()
    {
        string url = FreshDbUrl();
        Run(out _, "create-study", "--study-name", "y", "--storage", url);
        Run(out _, "ask", "--study-name", "y", "--storage", url, "--sampler", "RandomSampler",
            "--sampler-kwargs", "{\"seed\": 1}", "--search-space", FloatSpace);
        Run(out _, "tell", "--study-name", "y", "--storage", url, "--trial-number", "0", "--values", "0.5");

        string yaml = Run(out int exitCode, "trials", "--study-name", "y", "--storage", url, "-f", "yaml");

        exitCode.Should().Be(0);
        yaml.Should().NotContain("\r\r");
    }

    /// <summary>
    ///     The numbers of a command line mean the same on every machine. With a German locale <c>--values 0.25</c> was stored as 25, a hundred times too
    ///     large and without a sign of it, and with a French one it was refused and the trial stayed <c>RUNNING</c> (review pass 2B of 2026-10-27, B-1).
    /// </summary>
    /// <param name="culture">The machine's locale.</param>
    [TestMethod]
    [DataRow("de-DE")]
    [DataRow("fr-FR")]
    [DataRow("sv-SE")]
    [DataRow("ar-SA")]
    public void Tell_ReadsNumbersAsPythonDoes_WhateverTheLocale(string culture)
    {
        string url = FreshDbUrl();
        CultureInfo before = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo(culture);
            Run(out _, "create-study", "--study-name", "m", "--directions", "minimize", "minimize", "minimize", "--storage", url);
            Run(out _, "ask", "--study-name", "m", "--storage", url, "--sampler", "RandomSampler", "--sampler-kwargs", "{\"seed\": 1}", "--search-space", FloatSpace);
            Run(out int exitCode, "tell", "--study-name", "m", "--storage", url, "--trial-number", "0", "--values", "0.25", "-1.5e-3", "1_000.5");
            exitCode.Should().Be(0);
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }
        using var storage = new RDBStorage(url);
        Optuna.LoadStudy(studyName: "m", storage: storage).Trials[0].Values.Should().Equal(0.25, -0.0015, 1000.5);
    }

    /// <summary>A value that Python's <c>float()</c> or <c>int()</c> refuses is a wrong call, in argparse's words, and nothing is told.</summary>
    /// <param name="option">The option.</param>
    /// <param name="value">Its value.</param>
    /// <param name="message">What stderr has to say.</param>
    [TestMethod]
    [DataRow("--values", "0,25", "argument --values: invalid float value: '0,25'")]
    [DataRow("--values", "1.000,5", "argument --values: invalid float value: '1.000,5'")]
    [DataRow("--trial-number", "1.0", "argument --trial-number: invalid int value: '1.0'")]
    [DataRow("--trial-number", "99999999999", "argument --trial-number: invalid int value: '99999999999'")]
    public void Tell_RefusesWhatPythonRefuses(string option, string value, string message)
    {
        TextWriter original = Console.Error;
        var errors = new StringWriter();
        Console.SetError(errors);
        try
        {
            Run(out int exitCode, "tell", "--study-name", "m", "--storage", "sqlite:///never-opened.db", option, value);
            exitCode.Should().Be(2);
        }
        finally
        {
            Console.SetError(original);
        }
        errors.ToString().Should().Contain("optunasharp tell: error: " + message);
        File.Exists("never-opened.db").Should().BeFalse();
    }

    /// <summary>
    ///     A log file that cannot be opened fails the command with status 1, as in Python. It used to end the process like a crash, with status 134 and a core
    ///     dump (production review 2026-12-25, CLOUD-16).
    /// </summary>
    [TestMethod]
    public void LogFileInAMissingFolder_FailsTheCommand()
    {
        string file = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "run.log");
        Run(out int exitCode, "study-names", "--storage", FreshDbUrl(), "--log-file", file);
        exitCode.Should().Be(1);
    }

    /// <summary>
    ///     QA-37: a command-line usage error must exit with code 2, as argparse does; the port exited 1 and printed the
    ///     command's help to standard output instead of an error on standard error. <b>Fixed 2026-12-26.</b>
    /// </summary>
    /// <remarks>
    ///     Optuna: <c>optuna create-study --direction up</c> prints the usage and
    ///     <c>optuna create-study: error: argument --direction: invalid choice: 'up' (choose from minimize, maximize)</c>
    ///     to stderr and exits 2; the same for an invalid <c>tell --state running</c>, an unknown subcommand and a
    ///     missing required option. Scripts that tell usage errors (2) from failed operations (1) apart see them
    ///     differently.
    /// </remarks>
    [TestMethod]
    public void UsageError_ExitsWith2LikeArgparse()
    {
        string url = FreshDbUrl();

        Run(out int exitCode, "create-study", "--study-name", "s", "--direction", "up", "--storage", url).Should().BeEmpty();
        exitCode.Should().Be(2);
        foreach (string[] wrong in new[] { new[] { "tell", "--state", "running" }, new[] { "no-such-command" }, new[] { "trials", "--storage", url }, new[] { "--no-such-option" } })
        {
            Run(out exitCode, wrong);
            exitCode.Should().Be(2, string.Join(' ', wrong));
        }

        // Asking for help is not a mistake, whatever else is on the line, and neither is no command at all.
        foreach (string[] right in new[] { new[] { "tell", "--help" }, Array.Empty<string>(), new[] { "help" }, new[] { "--version" } })
        {
            Run(out exitCode, right).Should().NotBeEmpty();
            exitCode.Should().Be(0, string.Join(' ', right));
        }
    }

    /// <summary>
    ///     QA-44 (CLI tables): table column widths must count code points, as Python's <c>len(str(value))</c> and
    ///     f-string alignment do; the port measures and pads with UTF-16 lengths, so a cell holding characters above
    ///     U+FFFF widens its column by one per such character.
    /// </summary>
    /// <remarks>
    ///     Optuna 5.0.0's <c>trials -f table</c> for a categorical parameter <c>c😀</c> with values <c>😀😀</c> and
    ///     <c>ab</c> sizes the <c>params</c> column to <c>{'c😀': '😀😀'}</c>, 12 code points, so its separator is
    ///     <c>+--------------+</c>; the port counts 15 code units (<c>+-----------------+</c>) and pads the other rows to
    ///     match. Only the separator line is compared; the datetime columns have a fixed width of 19.
    /// </remarks>
    [TestMethod]
    [TestCategory("OpenBugs")]
    public void TrialsTable_AstralCharacters_ColumnWidthsCountCodePointsLikePython()
    {
        string url = FreshDbUrl();
        string emoji = char.ConvertFromUtf32(0x1F600);
        string name = "c" + emoji;
        using (var storage = new RDBStorage(url))
        {
            var study = Optuna.CreateStudy(studyName: "e", storage: storage);
            var distribution = new OptunaSharp.Distributions.CategoricalDistribution(emoji + emoji, "ab");
            foreach (var (value, choice) in new[] { (1.5, emoji + emoji), (2.0, "ab") })
            {
                study.AddTrial(FrozenTrial.CreateTrial(value: value,
                    @params: new OptunaSharp.Collections.OrderedDict<string, object?> { [name] = choice },
                    distributions: new OptunaSharp.Collections.OrderedDict<string, OptunaSharp.Distributions.BaseDistribution> { [name] = distribution }));
            }
        }

        string table = Run(out int exitCode, "trials", "--study-name", "e", "--storage", url, "-f", "table");

        exitCode.Should().Be(0);
        table.Split('\n')[0].TrimEnd('\r').Should().Be(
            "+--------+-------+---------------------+---------------------+----------+--------------+----------+");
    }
}
