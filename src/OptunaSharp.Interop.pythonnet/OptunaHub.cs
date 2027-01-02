using System;
using System.Collections.Generic;
using System.IO;
using OptunaSharp.Internal;
using Python.Runtime;

namespace OptunaSharp.Interop.PythonNet;

/// <summary>
///     The .NET entry point to <b>OptunaHub</b> (https://hub.optuna.org/) — a faithful mirror of the
///     Python <c>optunahub.load_module</c> / <c>load_local_module</c> API. It imports a contributor
///     package from the OptunaHub registry (a GitHub repo; git sparse-checkout + a local cache, exactly
///     as the Python library does — this bridge just calls it) and returns an
///     <see cref="OptunaHubModule" /> whose samplers and benchmarks can be wrapped for use from an
///     OptunaSharp <see cref="Study" />.
///     <para>Requires a discoverable CPython with <c>pip install optuna optunahub</c>
///     (see <see cref="PythonRuntime" />).</para>
///     <example>
///     <code>
///     using var bbob = OptunaHub.LoadModule("benchmarks/bbob");
///     var problem = bbob.CreateProblem("Problem", new() { ["function_id"] = 1, ["dimension"] = 2 });
///     var study = Optuna.CreateStudy(directions: problem.Directions);
///     study.Optimize(problem.Objective, nTrials: 20);
///     </code>
///     </example>
/// </summary>
public static class OptunaHub
{
    /// <summary>
    ///     Import a package from the OptunaHub registry — mirrors
    ///     <c>optunahub.load_module(package, repo_owner=, repo_name=, ref=, force_reload=, base_url=)</c>.
    /// </summary>
    /// <param name="package">The package name, e.g. <c>"samplers/auto_sampler"</c> or <c>"benchmarks/bbob"</c>.</param>
    /// <param name="repoOwner">The registry repository owner (default <c>"optuna"</c>).</param>
    /// <param name="repoName">The registry repository name (default <c>"optunahub-registry"</c>).</param>
    /// <param name="gitRef">The git reference — branch, tag, or SHA (default <c>"main"</c>). Passed as Python <c>ref</c>.</param>
    /// <param name="forceReload">If <c>true</c>, re-download instead of using the local cache.</param>
    /// <param name="baseUrl">Optional base URL for a third-party registry (GitHub API/SSH/GHE/GitLab).</param>
    /// <returns>An owned module wrapper; dispose it when package access is no longer needed.</returns>
    /// <exception cref="ArgumentException"><paramref name="package" /> is empty or whitespace.</exception>
    /// <exception cref="PythonInteropException">CPython or a required module cannot be initialized.</exception>
    /// <exception cref="OptunaHubInteropException">The Python registry download or module load fails.</exception>
    public static OptunaHubModule LoadModule(
        string package,
        string repoOwner = "optuna",
        string repoName = "optunahub-registry",
        string gitRef = "main",
        bool forceReload = false,
        string? baseUrl = null)
    {
        if (string.IsNullOrWhiteSpace(package))
            throw new ArgumentException("package must be non-empty, e.g. \"samplers/auto_sampler\".", nameof(package));

        bool fetching = false;
        return RetryWindow.Poll(() => PythonRuntime.Run(() =>
        {
            fetching = false;
            PyObject module;
            try
            {
                module = Python.optunahub.load_module(package, repoOwner, repoName, gitRef, forceReload, baseUrl);
            }
            catch (PythonException ex)
            {
                fetching = IsTransientFetch(ex);
                throw new OptunaHubInteropException(
                    $"optunahub.load_module(\"{package}\") failed. Check the package name against " +
                    "https://hub.optuna.org/, that `git` is on PATH (the default download path), and that " +
                    "the package's own requirements are installed.", ex);
            }

            return new OptunaHubModule(package, module);
        }), error => fetching && error is OptunaHubInteropException);
    }

    /// <summary>
    ///     Distinguishes the registry download from executing package code. Inspect the direct
    ///     call from the installed loader under the GIL. Unknown loader implementations fail closed.
    /// </summary>
    /// <param name="error">The exception with its original Python traceback.</param>
    /// <returns>Whether the loader was in its fetch helper when a transient transport error occurred.</returns>
    private static bool IsTransientFetch(PythonException error)
    {
        if (error.Traceback is not { } trace || error.Value is not { } value)
            return false;
        try
        {
            using var loader = OptunaHubRuntime.OptunaHub.GetAttr("load_module");
            using var next = trace.GetAttr("tb_next");
            if (next.IsNone() || !Matches(trace, loader))
                return false;
            using var hub = Py.Import("optunahub.hub");
            using var git = hub.GetAttr("_download_via_git");
            using var api = hub.GetAttr("_download_via_github_api");
            if (!Matches(next, git) && !Matches(next, api))
                return false;

            using var name = error.Type.GetAttr("__name__");
            string kind = name.As<string>();
            if (kind is "TimeoutError" or "ConnectionResetError" or "ConnectionAbortedError" or
                "ConnectionRefusedError" or "ReadTimeout" or "ConnectTimeout")
                return true;
            if (kind == "GithubException" && value.HasAttr("status"))
            {
                using var status = value.GetAttr("status");
                return !status.IsNone() && RetryWindow.RetryableStatus(status.As<int>());
            }
            if (kind == "GitCommandError" && value.HasAttr("stderr"))
            {
                using var stderr = value.GetAttr("stderr");
                string detail = stderr.ToString() ?? "";
                return detail.Contains("Could not resolve host", StringComparison.OrdinalIgnoreCase)
                    || detail.Contains("Connection reset by peer", StringComparison.OrdinalIgnoreCase)
                    || detail.Contains("Connection timed out", StringComparison.OrdinalIgnoreCase)
                    || detail.Contains("Failed to connect to", StringComparison.OrdinalIgnoreCase);
            }
            return false;
        }
        catch (Exception e) when (e is PythonException or InvalidCastException or OverflowException)
        {
            return false;
        }

        static bool Matches(PyObject traceback, PyObject function)
        {
            using var frame = traceback.GetAttr("tb_frame");
            using var actual = frame.GetAttr("f_code");
            using var expected = function.GetAttr("__code__");
            return actual.Equals(expected);
        }
    }

    /// <summary>
    ///     Import a package from a LOCAL registry checkout — mirrors
    ///     <c>optunahub.load_local_module(package, registry_root=)</c>. Handy against the pinned
    ///     <c>refs/optunahub-registry</c> submodule (no network).
    /// </summary>
    /// <param name="package">The package name, e.g. <c>"samplers/simple"</c>.</param>
    /// <param name="registryRoot">
    ///     The checkout of the registry, or the <c>package</c> folder in it, which is what Python's function wants. Python's error
    ///     for the checkout itself is a missing <c>__init__.py</c>, so both are taken here.
    /// </param>
    /// <returns>An owned wrapper around the locally loaded Python module.</returns>
    /// <exception cref="ArgumentException"><paramref name="package" /> or <paramref name="registryRoot" /> is empty or whitespace.</exception>
    /// <exception cref="PythonInteropException">CPython or a required module cannot be initialized.</exception>
    /// <exception cref="OptunaHubInteropException">Python cannot load the requested local package.</exception>
    public static OptunaHubModule LoadLocalModule(string package, string registryRoot)
    {
        if (string.IsNullOrWhiteSpace(package))
            throw new ArgumentException("package must be non-empty.", nameof(package));
        if (string.IsNullOrWhiteSpace(registryRoot))
            throw new ArgumentException("registryRoot must be non-empty.", nameof(registryRoot));

        string packages = Path.Combine(registryRoot, "package");
        if (Directory.Exists(packages))
            registryRoot = packages;

        return PythonRuntime.Run(() =>
        {
            PyObject module;
            try
            {
                module = Python.optunahub.load_local_module(package, registryRoot);
            }
            catch (PythonException ex)
            {
                throw new OptunaHubInteropException(
                    $"optunahub.load_local_module(\"{package}\", registry_root=\"{registryRoot}\") failed.", ex);
            }

            return new OptunaHubModule(package, module);
        });
    }
}
