using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using OptunaSharp.Interop.PythonNet;
using OptunaSharp.Logging;
using OptunaSharp.Tests.Interop.ChildProcess;
using Python.Runtime;

namespace OptunaSharp.Tests.Interop;

/// <summary>
///     The embedded interpreter in an application's process: how the process starts it, shares it and ends (production review
///     2026-12-25: ML-7, ML-9, ML-13, ML-15, ML-18). What decides about a whole process runs in a child process.
/// </summary>
[TestClass]
public class PythonProcessTests : OptunaInteropTestBase
{
    // The scenarios end within a second; what they guard against takes from 20 seconds to for ever.
    private static readonly TimeSpan ExitLimit = TimeSpan.FromSeconds(8);

    private static TimeSpan TimeToExit(GilAwareMonitorTests.ChildRun run)
    {
        string line = run.Stdout.Split('\n').Single(l => l.StartsWith(ChildProcessProtocol.MainEndsMarker, StringComparison.Ordinal));
        long ms = long.Parse(line.AsSpan(ChildProcessProtocol.MainEndsMarker.Length).Trim(), CultureInfo.InvariantCulture);
        return run.Ended - DateTimeOffset.FromUnixTimeMilliseconds(ms);
    }

    /// <summary>
    ///     The process ends when <c>Main</c> does, however many Python objects there are (ML-7). pythonnet used to collect
    ///     garbage 80 times first, for 20 seconds and more with BoTorch, and containers were killed before the application's own
    ///     handlers for the end had run.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void TheProcess_EndsWithMain_AndRunsTheHandlers()
    {
        PythonSession.EnsureOrInconclusive();
        var run = GilAwareMonitorTests.RunChildProcess(ChildProcessProtocol.Exit);

        run.ExitCode.Should().Be(0, "stderr: {0}", run.Stderr);
        TimeToExit(run).Should().BeLessThan(ExitLimit);
        run.Stdout.Should().Contain(ChildProcessProtocol.ShutdownHandlerMarker, "PythonEngine.AddShutdownHandler still works")
            .And.Contain(ChildProcessProtocol.ProcessExitMarker);
    }

    /// <summary>
    ///     A call that keeps the GIL for minutes does not keep the process alive, and the exit code is the one that <c>Main</c>
    ///     returned.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void TheProcess_EndsWhilePythonIsBusy()
    {
        PythonSession.EnsureOrInconclusive();
        var run = GilAwareMonitorTests.RunChildProcess(ChildProcessProtocol.ExitWhilePythonIsBusy);

        run.ExitCode.Should().Be(ChildProcessProtocol.BusyExitCode, "stderr: {0}", run.Stderr);
        TimeToExit(run).Should().BeLessThan(ExitLimit);
    }

    /// <summary>
    ///     An application that has called <c>PythonEngine.Initialize()</c> itself holds the GIL when it uses a bridge for the
    ///     first time. The call waited for ever (ML-9), without an exception or a line in the log.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void AnEngineStartedByTheApplication_IsShared()
    {
        PythonSession.EnsureOrInconclusive();
        var run = GilAwareMonitorTests.RunChildProcess(ChildProcessProtocol.HostEngine);
        run.ExitCode.Should().Be(0, "stderr: {0}", run.Stderr);
        run.Stdout.Should().Contain(ChildProcessProtocol.DoneMarker);
    }

    /// <summary>
    ///     <c>PYTHON</c> names an interpreter that is not there, a typing mistake in a deployment. Another one was used without
    ///     a word, with other packages (ML-13).
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void APythonThatIsNotThere_IsMentioned()
    {
        PythonSession.EnsureOrInconclusive();
        string missing = Path.Combine(Path.GetTempPath(), "no-such-python", "bin", "python");
        var run = GilAwareMonitorTests.RunChildProcess(ChildProcessProtocol.StartOnly, interpreter: missing);
        // Whether another Python is on the PATH, and has a shared library, depends on the machine.
        (run.Stdout + run.Stderr).Should().Contain($"The environment variable PYTHON names {missing}, which cannot be run.");
    }

    /// <summary>
    ///     A thread that keeps the GIL makes every sampler call of the process wait. After a while one line says so, and what
    ///     an application that started the engine itself has forgotten.
    /// </summary>
    /// <returns>The asynchronous test.</returns>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public async Task AGilThatNobodyReleases_IsMentionedInTheLog()
    {
        PythonSession.EnsureOrInconclusive();
        PythonRuntime.Run(() => { }); // the Python thread is up
        TimeSpan patience = PythonThread.GilPatience;
        using var held = new ManualResetEventSlim();
        using var warnings = new WarningCapture();
        PythonThread.GilPatience = TimeSpan.FromMilliseconds(200);
        try
        {
            Task holder = Task.Factory.StartNew(() =>
            {
                using (Py.GIL())
                {
                    held.Set();
                    Thread.Sleep(1500); // .NET code: the GIL is not given up in between
                }
            }, TaskCreationOptions.LongRunning);
            held.Wait();
            await Task.Run(() => PythonRuntime.Run(() => { }));
            await holder;
        }
        finally
        {
            PythonThread.GilPatience = patience;
        }
        warnings.Lines.Should().ContainSingle(line => line.Contains("BeginAllowThreads()"));
    }

    /// <summary>
    ///     An environment with BoTorch and without <c>packaging</c>, which is what <c>pip install botorch</c> gives (ML-18).
    ///     The imports of a modelled trial run without it, and the constructor tries them.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void BoTorch_DoesWithoutPackaging_AndChecksItsImportsAtOnce()
    {
        PythonSession.EnsureOrInconclusive();
        if (PyStr("str(__import__('importlib.util').util.find_spec('botorch') is None)") == "True")
            Assert.Inconclusive("botorch is not installed in the interop interpreter.");

        // None in sys.modules makes an import fail as if the module were not installed.
        PyExec("import sys, botorch\n_kept = {k: v for k, v in sys.modules.items() if k.split('.')[0] == 'packaging'}\n" +
               "for _k in _kept: sys.modules[_k] = None\nsys.modules['packaging'] = None\n");
        try
        {
            ((Action)(() => _ = new OptunaSharp.Interop.BoTorch.BoTorchSampler(seed: 0))).Should().NotThrow();
        }
        finally
        {
            PyExec("del sys.modules['packaging']\nfor _k in list(_kept): sys.modules.pop(_k, None)\nsys.modules.update(_kept)\n");
        }

        // A requirement that is really missing is named by the constructor, not by the eleventh trial.
        PyExec("_kept = sys.modules['gpytorch.mlls']\nsys.modules['gpytorch.mlls'] = None\n");
        try
        {
            ((Action)(() => _ = new OptunaSharp.Interop.BoTorch.BoTorchSampler(seed: 0))).Should()
                .Throw<PythonInteropException>().WithMessage("BoTorch is installed, but not everything it needs*gpytorch.mlls*");
        }
        finally
        {
            PyExec("sys.modules['gpytorch.mlls'] = _kept\n");
        }
    }

    /// <summary>A local registry is found by its checkout and by the folder inside it that Python's function wants (ML-15).</summary>
    /// <param name="folder">The folder below the checkout.</param>
    [TestMethod]
    [TestCategory("RequiresPython")]
    [DataRow("")]
    [DataRow("package")]
    public void ALocalRegistry_IsFoundByItsCheckout(string folder)
    {
        PythonSession.EnsureOrInconclusive();
        if (PyStr("str(__import__('importlib.util').util.find_spec('optunahub') is None)") == "True")
            Assert.Inconclusive("optunahub is not installed in the interop interpreter.");
        string checkout = Directory.CreateTempSubdirectory("registry-").FullName;
        try
        {
            string package = Directory.CreateDirectory(Path.Combine(checkout, "package", "samplers", "tiny")).FullName;
            File.WriteAllText(Path.Combine(package, "__init__.py"), "from optuna.samplers import RandomSampler\n__all__ = ['RandomSampler']\n");
            using OptunaHubModule module = OptunaHub.LoadLocalModule("samplers/tiny", Path.Combine(checkout, folder));
            module.Should().NotBeNull();
        }
        finally
        {
            Directory.Delete(checkout, recursive: true);
        }
    }

    /// <summary>Collects the library's warnings for the length of a test, from any thread.</summary>
    private sealed class WarningCapture : ILogHandler, IDisposable
    {
        private readonly ConcurrentQueue<string> _lines = new();

        /// <summary>Starts to listen.</summary>
        public WarningCapture() => OptunaLogging.AddHandler(this);

        /// <summary>The warnings so far.</summary>
        public string[] Lines => _lines.ToArray();

        /// <summary>Keeps a record that is a warning or worse.</summary>
        /// <param name="record">The record.</param>
        public void Emit(in LogRecord record)
        {
            if (record.Level >= LogLevel.Warning)
                _lines.Enqueue(record.Message);
        }

        /// <summary>Stops listening.</summary>
        public void Dispose() => OptunaLogging.RemoveHandler(this);
    }
}
