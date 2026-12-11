using System;
using System.Collections.Generic;
using System.IO;
using AwesomeAssertions;
using OptunaSharp;
using OptunaSharp.Cli;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.Cli;

/// <summary>
///     Parity bug in the <c>optunasharp</c> CLI found by the 2026-12-11 QA run (<c>docs/qa/QA_RUN_2026-12-11.md</c>,
///     QA-95), fixed the same day; the test now guards the fix.
/// </summary>
[TestClass]
public class Run3CliParityBugTests
{
    private readonly List<string> _tempFiles = new();

    /// <summary>Deletes the SQLite files the test created; a file still locked by a pool is left behind.</summary>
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

    /// <summary>
    ///     QA-95: an unknown keyword in <c>ask --sampler-kwargs</c> must fail the way Optuna's
    ///     <c>getattr(optuna.samplers, name)(**kwargs)</c> does, with Python's <c>TypeError</c> that names the keyword;
    ///     the port throws <c>ValueError: Could not construct sampler 'RandomSampler' from the given --sampler-kwargs
    ///     ({seed, bogus}).</c>, which lists every key and does not say which one is wrong.
    /// </summary>
    /// <remarks>
    ///     Optuna 5.0.0, <c>optuna ask --study-name s --storage sqlite:///k.db --sampler RandomSampler --sampler-kwargs
    ///     '{"seed": 3, "bogus": 1}'</c>: exit code 1, the traceback ends in <c>TypeError: RandomSampler.__init__() got an
    ///     unexpected keyword argument 'bogus'</c>. The port, same command: exit code 1 through an unhandled
    ///     <c>NumSharp.ValueError</c> with the message above (<c>SamplerFactory.Construct</c>, which tries every
    ///     constructor and reports only that none bound). A misspelled keyword (<c>n_startup_trial</c>,
    ///     <c>populationsize</c>) is the usual way to hit it, and Python's message is the one that tells the user what to
    ///     fix. QA-64 (structured kwargs) fixed the binding of JSON objects and arrays, not this error path. The second
    ///     QA run (2026-11-10, direction E17) saw that Python-specific crash texts get the port's own <c>ValueError</c>
    ///     texts and chose not to list them; this one is filed because the port's text drops the offending key.
    ///     <para>
    ///         <b>Fixed 2026-12-11:</b> <c>SamplerFactory.Construct</c> first checks every keyword against the parameter
    ///         names of all public constructors (compared as the binding compares them, so <c>n_startup_trials</c> and
    ///         <c>nStartupTrials</c> are both known) and throws <c>NumSharp.TypeError</c> with Python's text for the first
    ///         unknown one, in the order given. Known keywords that still cannot bind (a value of the wrong type, a missing
    ///         required parameter) keep the port's <c>ValueError</c>.
    ///     </para>
    /// </remarks>
    [TestMethod]
    public void Ask_UnknownSamplerKeyword_RaisesTypeErrorNamingItLikeOptuna()
    {
        string path = Path.Combine(Path.GetTempPath(), $"optunasharp-cli-qa95-{Guid.NewGuid():N}.db");
        _tempFiles.Add(path);
        string url = "sqlite:///" + path.Replace('\\', '/');
        Optuna.CreateStudy(studyName: "s", storage: new RDBStorage(url));

        // System.CommandLine catches the command's exception, prints "Unhandled exception: <type>: <message>" plus the
        // stack trace to standard error and returns 1, so the test reads standard error, not a thrown exception.
        var originalError = Console.Error;
        var error = new StringWriter();
        Console.SetError(error);
        int exitCode;
        try
        {
            exitCode = CliProgram.Run(new[]
            {
                "ask", "--storage", url, "--study-name", "s",
                "--sampler", "RandomSampler", "--sampler-kwargs", "{\"seed\": 3, \"bogus\": 1}",
            });
        }
        finally
        {
            // Process-wide console state: always restore it, or later tests write into this buffer.
            Console.SetError(originalError);
        }

        exitCode.Should().Be(1, "both CLIs fail the command");
        error.ToString().Should().Contain(
            "TypeError: RandomSampler.__init__() got an unexpected keyword argument 'bogus'",
            "Optuna's last traceback line names the unknown keyword");
    }
}
