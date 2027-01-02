using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Internal;
using Python.Runtime;
using OptunaSharp.Logging;

namespace OptunaSharp.Interop.PythonNet;

/// <summary>
///     Process-wide embedded-CPython session — the <b>generic backend</b> every OptunaSharp pythonnet
///     bridge is built on (OptunaHub, BoTorch, …). Owns discovery of a libpython, one-time
///     <see cref="PythonEngine" /> initialization, the GIL entry point every Python call goes through,
///     and a per-process cache of imported modules (<see cref="Import" />). It is deliberately
///     library-agnostic: consumers layer their own module accessors / Pythonic helpers on top (e.g.
///     <c>OptunaHubRuntime</c>, the BoTorch <c>Python</c> layer).
///     <para>
///     CPython+pythonnet cannot re-initialize after <c>Py_Finalize</c>, so the engine lifecycle is
///     process-scoped: <see cref="Initialize" /> is idempotent and there is no public shutdown.
///     </para>
///     <para><b>GIL discipline:</b> anything that touches a <see cref="PyObject" /> (including its
///     <c>Dispose</c>) must run under the GIL. Use <see cref="Run(Action)" /> / <see cref="Run{T}" />,
///     which acquire it for you; never hand a <see cref="PyObject" /> back out of a <c>Run</c> body.
///     </para>
///     <para><b>One Python thread</b> (plan 10, item 2.5): every <see cref="Run(Action)" /> body runs on one long-lived
///     thread that owns a CPython thread state for the life of the process (see <see cref="PythonThread" />). pythonnet's
///     <c>Py.GIL()</c> on any other .NET thread creates a thread state and frees it when the scope ends, and pybind11
///     libraries (scipy, torch) kept using the freed one: <c>PymooSampler</c> crashed off the main thread and torch hung.
///     A body must therefore not wait for another thread that may be waiting for the Python thread.
///     </para>
///     <para><b>The end of the process.</b> An engine that this class started does not hold the process up when it ends (see
///     <see cref="TakeOverProcessExit" />). One that the application started keeps pythonnet's own shutdown, which works for
///     2 to 23 seconds after <c>Main</c> has returned, depending on how many Python objects there are.
///     </para>
/// </summary>
public static class PythonRuntime
{
    private static readonly Logger _logger = OptunaLogging.GetLogger("optunasharp.python");

    private static readonly object _gate = new();
    private static int _initialized;
    private static string? _sitePackages;   // discovered by ResolvePythonDll, injected after Initialize

    // Why the interpreters that were tried could not be used, for the error when none could.
    private static readonly List<string> _probeNotes = new();

    // pythonnet's private "run the registered shutdown handlers", once its own handler for the process's end is taken off.
    private static Action? _runShutdownHandlers;

    // How long the end of the process waits for the Python call that is running to stop, and then for the shutdown handlers. A
    // container has 10 to 30 seconds from the signal to the kill, and the application has handlers of its own.
    private static readonly TimeSpan _exitLimit = TimeSpan.FromSeconds(2);

    private static readonly ConcurrentDictionary<string, PyObject> _importCache = new();

    /// <summary><c>true</c> once <see cref="PythonEngine" /> is running (started by us or the host).</summary>
    public static bool IsInitialized => PythonEngine.IsInitialized;

    /// <summary>
    ///     Ensure an embedded CPython engine is running, starting one if necessary, and the Python thread that runs every
    ///     <see cref="Run(Action)" /> body with it. Idempotent and thread-safe. Honors <c>PYTHONNET_PYDLL</c> (pythonnet
    ///     reads it directly); otherwise probes a <c>python</c>/<c>python3</c> (or <c>$PYTHON</c>) on PATH for its shared
    ///     library. A host that has already called <see cref="PythonEngine.Initialize()" /> is respected as-is.
    /// </summary>
    /// <exception cref="PythonInteropException">
    ///     No usable libpython could be located or started, or a host shut the engine down, which pythonnet cannot start
    ///     again in the same process.
    /// </exception>
    /// <remarks>
    ///     The engine starts on the Python thread, which then holds CPython's main thread state for the life of the
    ///     process; with a host-started engine the Python thread takes a thread state of its own and keeps it. A failed
    ///     start leaves nothing running, and the next call tries again.
    /// </remarks>
    public static void Initialize()
    {
        if (Volatile.Read(ref _initialized) == 1 && PythonEngine.IsInitialized)
            return;

        lock (_gate)
        {
            if (Volatile.Read(ref _initialized) == 1 && PythonEngine.IsInitialized)
                return;

            if (PythonThread.IsStarted)
            {
                // The Python thread ran this engine, and a host has since called PythonEngine.Shutdown: pythonnet cannot
                // start CPython twice in one process, so say so instead of failing inside the next call.
                throw new PythonInteropException(
                    "The embedded CPython engine was shut down, and pythonnet cannot start it again in the same process.");
            }

            PythonThread.Start(StartEngine);
            // From now on a thread holding the GIL releases it while it waits for an OptunaSharp sampler, pruner or tell
            // monitor; without this an objective inside Py.GIL() deadlocked at nJobs > 1 (P3-1). A host-started engine
            // needs it as much as ours.
            GilAwareMonitor.Install();
            Volatile.Write(ref _initialized, 1);
        }
    }

    /// <summary>
    ///     Starts the embedded engine on the calling thread, the Python thread: finds libpython, starts CPython, releases
    ///     the GIL (the thread keeps its main thread state), and adds the probed interpreter's site-packages to
    ///     <c>sys.path</c>.
    /// </summary>
    /// <exception cref="PythonInteropException">No usable libpython could be located or started.</exception>
    private static void StartEngine()
    {
        try
        {
            ResolvePythonDll();
            // Before pythonnet registers its own in Initialize: such handlers run in the order in which they were registered.
            AppDomain.CurrentDomain.ProcessExit += OnProcessExit;
            PythonEngine.Initialize();
            // At once, before anything else can fail: the starting thread holds the GIL until it releases it, and a
            // start that failed here would otherwise end the thread with the GIL held, hanging every later call.
            PythonEngine.BeginAllowThreads();
            TakeOverProcessExit();
            InjectSitePackages();   // add the probed interpreter's site-packages to sys.path
        }
        catch (Exception ex) when (ex is not PythonInteropException)
        {
            AppDomain.CurrentDomain.ProcessExit -= OnProcessExit;
            string found = _probeNotes.Count > 0 ? string.Join(" ", _probeNotes) + " " : "";
            throw new PythonInteropException(
                "Could not initialize an embedded CPython engine. " + found + "Install a CPython with the packages " +
                "your bridge needs, and if it cannot be found automatically set PYTHONNET_PYDLL to the " +
                "libpython path (e.g. /usr/lib/x86_64-linux-gnu/libpython3.12.so, or " +
                "C:\\...\\python312.dll).", ex);
        }
    }

    /// <summary>
    ///     Takes pythonnet's own handler for the end of the process off, so that a service ends when its <c>Main</c> does.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         That handler (<c>PythonEngine.OnProcessExit</c>) collects garbage in .NET and in Python 80 times each, to free
    ///         objects that the end of the process frees anyway; it never finalizes CPython, so nothing in Python waits for it.
    ///         Measured on one processor, it works for 2 s with pycma, 3.4 s with pymoo and 20 to 23 s with BoTorch, and longer in
    ///         an application with a large heap. It also waits for the GIL, that is for the model fit that is running at that
    ///         moment. Docker and Cloud Run kill a container after 10 s and Kubernetes a pod after 30 s, and what the
    ///         application had registered for its end, flushing a log for example, was then lost.
    ///     </para>
    ///     <para>
    ///         Handlers registered with <c>PythonEngine.AddShutdownHandler</c> still run. pythonnet offers no public way for
    ///         either step. When a later version has renamed its private methods, its handler stays, and
    ///         <see cref="OnProcessExit" /> makes its collections cheap instead.
    ///     </para>
    /// </remarks>
    private static void TakeOverProcessExit()
    {
        const BindingFlags anyStatic = BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public;
        MethodInfo? theirs = typeof(PythonEngine).GetMethod(
            "OnProcessExit", anyStatic, new[] { typeof(object), typeof(EventArgs) });
        MethodInfo? handlers = typeof(PythonEngine).GetMethod("ExecuteShutdownHandlers", anyStatic, Type.EmptyTypes);
        if (theirs is null || handlers is null)
            return;

        // Delegates to the same method are equal, so this one takes off the one that pythonnet registered.
        AppDomain.CurrentDomain.ProcessExit -= theirs.CreateDelegate<EventHandler>();
        _runShutdownHandlers = handlers.CreateDelegate<Action>();
    }

    /// <summary>
    ///     What an engine that this class started does when the process ends: it stops the Python call that is running, lets no
    ///     other one begin, and runs the registered shutdown handlers. It takes milliseconds as a rule, and never much more than
    ///     twice <see cref="_exitLimit" />.
    /// </summary>
    /// <param name="sender">Not used.</param>
    /// <param name="e">Not used.</param>
    private static void OnProcessExit(object? sender, EventArgs e)
    {
        // On a thread of its own, because it has to wait for the GIL and this one must not wait for ever. The GIL has to be free
        // afterwards: torch takes it once more when the C runtime destroys its global objects.
        var last = new Thread(() =>
        {
            try
            {
                PythonThread.Stop(_exitLimit);
                if (_runShutdownHandlers is { } run)
                    run();
                else if (PythonEngine.IsInitialized)
                    using (Py.GIL())
                        PythonEngine.Exec("import gc; gc.freeze()"); // nothing is left for pythonnet's 80 collections to look at
            }
            catch (Exception)
            {
                // The process ends either way, and an exception here would turn its exit code into a crash.
            }
        }) { IsBackground = true, Name = "OptunaSharp Python exit" };
        last.Start();
        last.Join(2 * _exitLimit);
    }

    /// <summary>
    ///     Run an action under the GIL on the Python thread (initializing the engine first if needed); the caller waits
    ///     for it.
    /// </summary>
    /// <param name="body">
    ///     The action to invoke while holding the GIL. Dispose temporary Python handles before it returns. It must not wait
    ///     for another thread that may itself be waiting for the Python thread (see <see cref="PythonThread" />).
    /// </param>
    /// <exception cref="PythonInteropException">The embedded interpreter cannot be initialized.</exception>
    /// <exception cref="Exception">The supplied action throws; its exception propagates unchanged, with its stack trace.</exception>
    /// <remarks>
    ///     Called on the Python thread (a nested call), it runs inline. A caller that holds the GIL releases it while it
    ///     waits. The caller's culture and <c>AsyncLocal</c> values flow into the body.
    /// </remarks>
    public static void Run(Action body)
    {
        Initialize();
        PythonThread.Invoke<object?>(() =>
        {
            body();
            return null;
        });
    }

    /// <summary>
    ///     Run a function under the GIL on the Python thread (initializing the engine first if needed) and return its
    ///     result; the caller waits for it.
    /// </summary>
    /// <typeparam name="T">The managed result type, whose use must not require the GIL after this call.</typeparam>
    /// <param name="body">
    ///     The function to invoke while holding the GIL. It must not wait for another thread that may itself be waiting
    ///     for the Python thread (see <see cref="PythonThread" />).
    /// </param>
    /// <returns>The function's result. Internal bridge callers may transfer an owned Python handle only to code that preserves GIL discipline.</returns>
    /// <exception cref="PythonInteropException">The embedded interpreter cannot be initialized.</exception>
    /// <exception cref="Exception">The supplied function throws; its exception propagates unchanged, with its stack trace.</exception>
    /// <remarks>
    ///     Called on the Python thread (a nested call), it runs inline. A caller that holds the GIL releases it while it
    ///     waits. The caller's culture and <c>AsyncLocal</c> values flow into the body.
    /// </remarks>
    public static T Run<T>(Func<T> body)
    {
        Initialize();
        return PythonThread.Invoke(body);
    }

    /// <summary>
    ///     Import (once) and cache an arbitrary Python module by name — e.g. <c>optuna</c>, <c>torch</c>,
    ///     <c>botorch.acquisition.logei</c>. The one generic module accessor every bridge shares. The
    ///     returned handle is process-scoped: use it as a plain local and <b>do not dispose it</b> (only
    ///     fresh <c>GetAttr</c>/<c>Invoke</c> results are disposable). Call under the GIL (from a
    ///     <see cref="Run(Action)" /> body).
    /// </summary>
    /// <exception cref="PythonInteropException">The module could not be imported.</exception>
    /// <param name="moduleName">The absolute Python import name.</param>
    /// <returns>A borrowed, process-scoped module handle; do not dispose it.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="moduleName" /> is null.</exception>
    public static PyObject Import(string moduleName)
    {
        if (_importCache.TryGetValue(moduleName, out PyObject? cached))
            return cached;

        PyObject module;
        try
        {
            module = Py.Import(moduleName);
        }
        catch (PythonException ex)
        {
            throw new PythonInteropException(
                $"Failed to `import {moduleName}` in the embedded interpreter. Install the package that " +
                "provides it into the Python that hosts this process.", ex);
        }

        // The GIL serializes callers, but guard the race anyway: dispose the loser, keep the winner.
        if (_importCache.TryAdd(moduleName, module))
            return module;
        module.Dispose();
        return _importCache[moduleName];
    }

    /// <summary>Cached <c>builtins</c> module (per process). Call under the GIL.</summary>
    public static PyObject Builtins => Import("builtins");

    /// <summary>
    ///     Point pythonnet at a libpython AND at the interpreter's site-packages. Honors
    ///     <c>PYTHONNET_PYDLL</c> when set (the user pinned the interpreter); otherwise probes a
    ///     <c>python</c> executable for its shared library and the directories it imports packages from,
    ///     which are then inserted into the embedded <c>sys.path</c> right after startup (see
    ///     <see cref="InjectSitePackages"/>) so it can import whatever that python can — venv /
    ///     <c>--user</c> site / conda included. Without that step, pythonnet can start from the base DLL
    ///     and miss where <c>pip install …</c> actually landed — the classic "Failed to import
    ///     &lt;pkg&gt; in the embedded interpreter" despite a successful install. (Setting <c>PYTHONPATH</c>
    ///     doesn't help: an embeddable-distribution base — a <c>python3xx._pth</c> — ignores it, so the
    ///     paths must be pushed onto <c>sys.path</c> from inside the running interpreter.)
    /// </summary>
    private static void ResolvePythonDll()
    {
        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("PYTHONNET_PYDLL")))
            return; // the user pinned the interpreter with PYTHONNET_PYDLL; honor it as-is.

        _probeNotes.Clear();
        string? named = Environment.GetEnvironmentVariable("PYTHON");
        foreach (string? exe in new[] { named, "python3", "python" })
        {
            if (string.IsNullOrEmpty(exe))
                continue;

            (string? dll, string? sitePackages) = ProbeEnvironment(exe!);
            if (dll is null || !File.Exists(dll))
            {
                string? note = dll is not null
                    // Debian and Ubuntu install the interpreter without it, so `python3` works and embedding does not.
                    ? $"{exe} is installed, but its shared library {dll} is not; on Debian and Ubuntu that is a package of its "
                      + "own (apt-get install libpython3.12t64, or libpython3.X for another version)."
                    : exe == named ? $"The environment variable PYTHON names {exe}, which cannot be run." : null;
                if (note is not null)
                    _probeNotes.Add(note);
                // The user chose this one. Taking the next Python on the PATH without a word would import other packages.
                if (exe == named)
                    _logger.Warning(note + " The next Python on the PATH is used instead.");
                continue;
            }

            Runtime.PythonDLL = dll;
            _sitePackages = sitePackages;   // pushed onto sys.path after Initialize (InjectSitePackages)
            return;
        }
        // Fall through: let PythonEngine.Initialize() try its own resolution.
    }

    /// <summary>
    ///     Push the probed interpreter's site-packages onto the LIVE <c>sys.path</c> (after
    ///     <see cref="PythonEngine.Initialize()"/>). This is what makes venv / <c>--user</c> / conda
    ///     packages importable when the loaded libpython is an embeddable base that ignores
    ///     <c>PYTHONPATH</c>. Best-effort and idempotent (skips entries already present).
    /// </summary>
    private static void InjectSitePackages()
    {
        if (string.IsNullOrEmpty(_sitePackages))
            return;
        try
        {
            using (Py.GIL())
            {
                using var sys = Py.Import("sys");
                using var sysPath = sys.GetAttr("path");
                string[] dirs = _sitePackages!.Split(Path.PathSeparator);
                // insert in reverse so the first probed dir ends up first (highest import priority)
                for (int i = dirs.Length - 1; i >= 0; i--)
                {
                    string dir = dirs[i];
                    if (string.IsNullOrEmpty(dir))
                        continue;
                    using var pyDir = new PyString(dir);
                    using var contains = sysPath.InvokeMethod("__contains__", pyDir);
                    if (contains.As<bool>())
                        continue; // already on sys.path — don't duplicate
                    using var zero = new PyInt(0);
                    using var _ = sysPath.InvokeMethod("insert", zero, pyDir);
                }
            }
        }
        catch
        {
            // best-effort — if we can't tweak sys.path, imports may still resolve from the base env.
        }
    }

    /// <summary>
    ///     Run <paramref name="exe"/> once to report (line 1) its libpython path and (line 2) its
    ///     site-packages directories joined by the platform path separator. Best-effort — a failure
    ///     just moves on to the next candidate.
    /// </summary>
    /// <param name="exe">The candidate interpreter executable or path.</param>
    /// <param name="timeoutMilliseconds">Total budget for the discovery process and its pipes.</param>
    /// <returns>The discovered shared-library path and import directories, or null entries when probing fails.</returns>
    internal static (string? Dll, string? SitePackages) ProbeEnvironment(string exe, int timeoutMilliseconds = 15000)
    {
        const string script =
            "import sys,sysconfig,os,site\n" +
            "if os.name=='nt':\n" +
            "    dll=os.path.join(sys.base_prefix,'python%d%d.dll'%sys.version_info[:2])\n" +
            "else:\n" +
            "    d=sysconfig.get_config_var('LIBDIR') or ''\n" +
            "    n=sysconfig.get_config_var('INSTSONAME') or sysconfig.get_config_var('LDLIBRARY') or ''\n" +
            "    dll=os.path.join(d,n)\n" +
            "paths=[]\n" +
            "try:\n" +
            "    paths+=list(site.getsitepackages())\n" +
            "except Exception:\n" +
            "    pass\n" +
            "try:\n" +
            "    if site.ENABLE_USER_SITE:\n" +
            "        paths.append(site.getusersitepackages())\n" +
            "except Exception:\n" +
            "    pass\n" +
            "uniq=[p for p in dict.fromkeys(paths) if p and os.path.isdir(p)]\n" +
            "print(dll)\n" +
            "print(os.pathsep.join(uniq))\n";

        try
        {
            var psi = new ProcessStartInfo(exe, "-c \"" + script.Replace("\"", "\\\"") + "\"")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(OutageWatch.CurrentStop);
            deadline.CancelAfter(timeoutMilliseconds);
            var token = deadline.Token;
            using Process? p = RetryWindow.Poll(() =>
            {
                token.ThrowIfCancellationRequested();
                return Process.Start(psi);
            }, static e => e is System.ComponentModel.Win32Exception w &&
                (OperatingSystem.IsWindows() ? w.NativeErrorCode == 32 : w.NativeErrorCode is 4 or 11 or 26),
                TimeSpan.FromMilliseconds(timeoutMilliseconds));
            if (p is null)
                return (null, null);
            string outp;
            try
            {
                // Both pipes must drain while the child is alive. Waiting for stdout alone
                // can deadlock when the interpreter fills stderr during initialization.
                var output = p.StandardOutput.ReadToEndAsync(token);
                var errors = p.StandardError.BaseStream.CopyToAsync(Stream.Null, token);
                Task.WhenAll(output, errors, p.WaitForExitAsync(token)).WaitAsync(token).GetAwaiter().GetResult();
                if (p.ExitCode != 0)
                    return (null, null);
                outp = output.GetAwaiter().GetResult();
            }
            finally
            {
                if (!p.HasExited)
                {
                    p.Kill(entireProcessTree: true);
                    p.WaitForExit(1000);
                }
            }

            string[] lines = outp.Replace("\r", "").Split('\n');
            string? dll = lines.Length > 0 && lines[0].Trim().Length > 0 ? lines[0].Trim() : null;
            string? sp = lines.Length > 1 && lines[1].Trim().Length > 0 ? lines[1].Trim() : null;
            return (dll, sp);
        }
        catch
        {
            return (null, null); // exe not found / not runnable — try the next candidate.
        }
    }
}

/// <summary>Raised when the embedded CPython engine cannot be initialized or a Python call fails.</summary>
public class PythonInteropException : Exception
{
    /// <summary>Creates an interop failure with a diagnostic message.</summary>
    /// <param name="message">The explanation of the failure.</param>
    public PythonInteropException(string message) : base(message) { }
    /// <summary>Creates an interop failure that preserves its underlying cause.</summary>
    /// <param name="message">The explanation of the failure.</param>
    /// <param name="inner">The exception raised by Python or interpreter initialization.</param>
    public PythonInteropException(string message, Exception inner) : base(message, inner) { }
}
