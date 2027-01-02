using System;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using OptunaSharp;
using OptunaSharp.Distributions;
using OptunaSharp.Samplers;
using OptunaSharp.Interop.PythonNet;
using Python.Runtime;

namespace OptunaSharp.Tests.Interop;

/// <summary>
///     Live end-to-end coverage for the OptunaHub bridge (<c>OptunaSharp.Interop.pythonnet</c>): it
///     loads real OptunaHub packages through the same <c>optunahub.load_local_module</c> path Python
///     uses and drives an OptunaSharp <see cref="Study" /> with them — a hub <c>BaseProblem</c> as an
///     objective (Float/Int/Categorical marshalling) and a hub sampler over the shadow study.
///     <para>Self-skips (Inconclusive) when Python / Optuna / OptunaHub or the pinned
///     <c>refs/optunahub-registry</c> submodule is unavailable, like the other RequiresPython tests.</para>
/// </summary>
[TestClass]
public class OptunaHubBridgeParityTests
{
    [TestMethod, DoNotParallelize, TestCategory("RequiresPython")]
    [DataRow("transport")]
    [DataRow("permanent")]
    [DataRow("module")]
    public void TransientRegistry_OnlyAnUnfinishedFetchCanRepeat(string phase)
    {
        RequireOptunaHubOrInconclusive();
        var root = Directory.CreateTempSubdirectory();
        try
        {
            PythonRuntime.Run(() =>
            {
                using var scope = Py.CreateScope();
                scope.Set("root", root.FullName);
                scope.Set("phase", phase);
                scope.Exec("""
                    import os, optunahub.hub as hub
                    old_git, old_api = hub._download_via_git, hub._download_via_github_api
                    old_home = hub._conf.cache_home
                    hub._conf.cache_home = lambda: root
                    calls = 0
                    def download(**args):
                        global calls
                        calls += 1
                        if phase == "permanent":
                            raise PermissionError("access denied")
                        if phase == "transport" and calls == 1:
                            raise TimeoutError("lost connection before publication")
                        path = os.path.join(args['cache_dir_prefix'], args['dir_path'])
                        os.makedirs(path, exist_ok=True)
                        with open(os.path.join(path, '__init__.py'), 'w') as f:
                            f.write("raise TimeoutError('module already ran')" if phase == "module" else "loaded = True")
                    hub._download_via_git = hub._download_via_github_api = download
                    """);
                try
                {
                    void Load()
                    {
                        using var module = OptunaHub.LoadModule("samplers/retry_fixture", gitRef: new string('a', 40), forceReload: true);
                    }

                    if (phase == "transport")
                        Load();
                    else
                        Assert.ThrowsExactly<OptunaHubInteropException>(Load);
                    Assert.AreEqual(phase == "transport" ? 2 : 1, scope.Get<int>("calls"));
                }
                finally
                {
                    scope.Exec("""
                        hub._download_via_git, hub._download_via_github_api = old_git, old_api
                        hub._conf.cache_home = old_home
                        """);
                }
            });
        }
        finally { root.Delete(recursive: true); }
    }

    [TestMethod]
    [TestCategory("RequiresPython")]
    public void BenchmarkBridge_ToyProblem_ExposesSpaceAndOptimizes()
    {
        RequireOptunaHubOrInconclusive();

        // A dependency-free BaseProblem written into a temp local registry, loaded via the real path.
        string root = WriteToyBenchmarkRegistry();
        try
        {
            using var module = OptunaHub.LoadLocalModule("benchmarks/toy", root);
            var problem = module.CreateProblem("Problem");

            // directions + search space marshal to OptunaSharp types, in declaration order.
            Assert.AreEqual(1, problem.Directions.Count);
            Assert.AreEqual(StudyDirection.Minimize, problem.Directions[0]);
            Assert.AreEqual(3, problem.SearchSpace.Count);
            Assert.IsInstanceOfType(problem.SearchSpace["x"], typeof(FloatDistribution));
            Assert.IsInstanceOfType(problem.SearchSpace["n"], typeof(IntDistribution));
            Assert.IsInstanceOfType(problem.SearchSpace["c"], typeof(CategoricalDistribution));

            // Seeded: an unseeded TPE study draws its seed from OS entropy, and 40 trials then end above the bound
            // below in a few percent of runs (one did on 2026-11-09, best 1.018; eight reruns passed). The test is about
            // the bridge, not TPE's luck, so the sampler is seeded and the outcome fixed.
            var study = Optuna.CreateStudy(directions: problem.Directions, sampler: new OptunaSharp.Samplers.TPESampler(seed: 0));
            study.Optimize(problem.SingleObjective, nTrials: 40);

            Assert.AreEqual(40, study.Trials.Count);
            Assert.IsFalse(double.IsNaN(study.BestValue));
            // Minimum is 0 at (x=2, n=0, c="b"); 40 TPE trials comfortably beat the trivial bound.
            Assert.IsTrue(study.BestValue < 1.0, $"best={study.BestValue}");
            problem.Dispose();
        }
        finally
        {
            TryDelete(root);
        }
    }

    [TestMethod]
    [TestCategory("RequiresPython")]
    public void SamplerBridge_HubRandomSampler_DrivesStudy()
    {
        RequireOptunaHubOrInconclusive();
        string registry = SubmoduleRegistryOrInconclusive();

        // samplers/random_search re-exports optuna.samplers.RandomSampler — a dependency-free hub sampler.
        using var module = OptunaHub.LoadLocalModule("samplers/random_search", registry);
        using var sampler = module.CreateSampler("RandomSampler", new() { ["seed"] = 0 });

        var study = Optuna.CreateStudy(sampler: sampler);
        study.Optimize(t => { var x = t.SuggestFloat("x", -10, 10); return (x - 2) * (x - 2); }, nTrials: 30);

        Assert.AreEqual(30, study.Trials.Count);
        Assert.IsFalse(double.IsNaN(study.BestValue));
        Assert.IsTrue(study.BestValue >= 0.0, "objective is a square, cannot be negative");
        // The suggestions came from the real Python sampler and stayed in-range.
        double best = Convert.ToDouble(study.BestParams["x"]);
        Assert.IsTrue(best is >= -10 and <= 10, $"x out of range: {best}");
    }

    /// <summary>
    ///     A hub sampler shared by eight <c>nJobs</c> workers completes every trial. The bridge took its shadow-study
    ///     lock while holding the GIL, and the interpreter could hand the GIL to another worker that then waited for
    ///     that lock, so <c>nJobs</c> above 1 deadlocked (CatCMA hung 7 of 7 runs on 2026-10-19). Every sampler call now
    ///     runs under the sampler's monitor, so two workers are never inside the bridge at once. The shadow study is
    ///     rebuilt from the whole history on each call, so later calls hold the GIL longest; 120 trials reach well
    ///     past the point where the old runs hung. A watchdog turns a regression into a failure instead of a hung run.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void SamplerBridge_SharedByNJobsWorkers_DoesNotDeadlock()
    {
        RequireOptunaHubOrInconclusive();
        string registry = SubmoduleRegistryOrInconclusive();

        using var module = OptunaHub.LoadLocalModule("samplers/random_search", registry);
        using var sampler = module.CreateSampler("RandomSampler", new() { ["seed"] = 0 });
        var study = Optuna.CreateStudy(sampler: sampler);

        Exception? failure = null;
        var worker = new System.Threading.Thread(() =>
        {
            try
            {
                study.Optimize(t =>
                {
                    double x = t.SuggestFloat("x", -10, 10);
                    double y = t.SuggestFloat("y", -10, 10);
                    return x * x + y * y;
                }, nTrials: 120, nJobs: 8);
            }
            catch (Exception e)
            {
                failure = e;
            }
        }) { IsBackground = true };
        worker.Start();

        Assert.IsTrue(worker.Join(TimeSpan.FromSeconds(180)), "Optimize(nJobs: 8) over a hub sampler deadlocked");
        Assert.IsNull(failure, failure?.ToString());
        Assert.AreEqual(120, study.Trials.Count);
        Assert.IsTrue(study.Trials.All(t => t.State == TrialState.Complete), "every trial must complete");
    }

    /// <summary>
    ///     A hub sampler still completes every trial when the objective itself holds the GIL around its suggest calls
    ///     (review item P3-1). The objective's thread used to block on the sampler's monitor with the GIL held, while the
    ///     monitor's holder, inside the bridge, waited for that GIL; the old runs hung after 6 trials. The bridge now
    ///     installs a <c>MonitorGate</c> hook that releases the GIL while a thread waits for the monitor.
    /// </summary>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void SamplerBridge_ObjectiveHoldsTheGil_NJobs4_DoesNotDeadlock()
    {
        RequireOptunaHubOrInconclusive();
        string registry = SubmoduleRegistryOrInconclusive();

        using var module = OptunaHub.LoadLocalModule("samplers/random_search", registry);
        using var sampler = module.CreateSampler("RandomSampler", new() { ["seed"] = 0 });
        var study = Optuna.CreateStudy(sampler: sampler);

        RunWithin(TimeSpan.FromSeconds(180), "Optimize(nJobs: 4) with a GIL-holding objective over a hub sampler", () =>
            study.Optimize(t =>
            {
                using (Py.GIL())
                {
                    PythonEngine.Exec("s = 0\nfor i in range(100000): s += i");
                    double x = t.SuggestFloat("x", -10, 10);
                    double y = t.SuggestFloat("y", -10, 10);
                    return x * x + y * y;
                }
            }, nTrials: 60, nJobs: 4));

        Assert.AreEqual(60, study.Trials.Count);
        Assert.IsTrue(study.Trials.All(t => t.State == TrialState.Complete), "every trial must complete");
    }

    /// <summary>
    ///     The hub median pruner completes a run whose objective reports and asks <c>ShouldPrune</c> while it holds the
    ///     GIL, at <c>nJobs = 4</c> (review item P3-1: the pruner's monitor deadlocked against its GIL the same way).
    /// </summary>
    /// <exception cref="TrialPruned">
    ///     Thrown only inside the objective, for a pruned trial; <c>Optimize</c> records it and never lets it escape.
    /// </exception>
    [TestMethod]
    [TestCategory("RequiresPython")]
    public void PrunerBridge_ObjectiveHoldsTheGil_NJobs4_DoesNotDeadlock()
    {
        RequireOptunaHubOrInconclusive();
        string registry = SubmoduleRegistryOrInconclusive();

        using var module = OptunaHub.LoadLocalModule("pruners/median", registry);
        using var pruner = module.CreatePruner("MedianPruner", new() { ["n_startup_trials"] = 3, ["n_warmup_steps"] = 1 });
        var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 0), pruner: pruner, direction: StudyDirection.Minimize);

        RunWithin(TimeSpan.FromSeconds(180), "Optimize(nJobs: 4) with a GIL-holding objective over the hub median pruner", () =>
            study.Optimize(t =>
            {
                using (Py.GIL())
                {
                    double x = t.SuggestFloat("x", -10, 10);
                    double target = (x - 2) * (x - 2);
                    double loss = 0;
                    for (int step = 0; step < 5; step++)
                    {
                        PythonEngine.Exec("s = 0\nfor i in range(20000): s += i");
                        loss = target + (50 - target) * Math.Exp(-0.5 * (step + 1));
                        t.Report(loss, step);
                        if (t.ShouldPrune())                        // the real Python MedianPruner, under its monitor
                            throw new TrialPruned();
                    }
                    return loss;
                }
            }, nTrials: 40, nJobs: 4));

        Assert.AreEqual(40, study.Trials.Count);
        Assert.IsTrue(study.Trials.All(t => t.State is TrialState.Complete or TrialState.Pruned),
            "every trial must finish as complete or pruned");
    }

    [TestMethod]
    [TestCategory("RequiresPython")]
    public void PrunerBridge_HubMedianPruner_PrunesLaggards()
    {
        RequireOptunaHubOrInconclusive();
        string registry = SubmoduleRegistryOrInconclusive();

        // pruners/median re-exports optuna.pruners.MedianPruner — bridged as an OptunaSharp BasePruner.
        using var module = OptunaHub.LoadLocalModule("pruners/median", registry);
        using var pruner = module.CreatePruner("MedianPruner", new() { ["n_startup_trials"] = 3, ["n_warmup_steps"] = 1 });

        var study = Optuna.CreateStudy(sampler: new TPESampler(seed: 0), pruner: pruner, direction: StudyDirection.Minimize);
        study.Optimize(t =>
        {
            double x = t.SuggestFloat("x", -10, 10);
            double target = (x - 2) * (x - 2);                       // laggards (large target) fall behind the median
            double loss = 0;
            for (int step = 0; step < 10; step++)
            {
                loss = target + (50 - target) * Math.Exp(-0.5 * (step + 1));
                t.Report(loss, step);
                if (t.ShouldPrune())                                // delegates to the real Python MedianPruner
                    throw new TrialPruned();
            }
            return loss;
        }, nTrials: 30);

        Assert.AreEqual(30, study.Trials.Count);
        int pruned = study.Trials.Count(t => t.State == TrialState.Pruned);
        Assert.IsTrue(pruned > 0, $"expected the hub MedianPruner to prune at least one trial, got {pruned}");
        Assert.IsTrue(study.BestValue >= 0.0, "the objective is a square, cannot be negative");
    }

    // ---- helpers --------------------------------------------------------------------------------

    /// <summary>
    ///     Runs <paramref name="run" /> on a background thread and fails the test if it is not done within
    ///     <paramref name="limit" />, so a deadlock fails instead of hanging the test run.
    /// </summary>
    /// <param name="limit">How long the run may take.</param>
    /// <param name="what">The scenario, for the failure message.</param>
    /// <param name="run">The run to watch.</param>
    /// <exception cref="AssertFailedException">The run threw, or did not finish in time.</exception>
    /// <remarks>
    ///     A deadlocked worker that holds the GIL cannot be released from outside, so later Python tests in the process
    ///     may hang as well; the failure message still names the scenario that started it.
    /// </remarks>
    private static void RunWithin(TimeSpan limit, string what, Action run)
    {
        Exception? failure = null;
        var worker = new System.Threading.Thread(() =>
        {
            try
            {
                run();
            }
            catch (Exception e)
            {
                failure = e;
            }
        }) { IsBackground = true };
        worker.Start();

        Assert.IsTrue(worker.Join(limit), $"{what}: deadlocked");
        Assert.IsNull(failure, $"{what}: threw {failure}");
    }

    private static void RequireOptunaHubOrInconclusive()
    {
        PythonSession.EnsureOrInconclusive();
        try
        {
            PythonRuntime.Run(() => { using var _ = Py.Import("optunahub"); });
        }
        catch (Exception ex)
        {
            Assert.Inconclusive($"optunahub not importable (`pip install optunahub`): {ex.Message}");
        }
    }

    private static string SubmoduleRegistryOrInconclusive()
    {
        string root = Path.Combine(RepoRoot(), "refs", "optunahub-registry", "package");
        if (!Directory.Exists(Path.Combine(root, "samplers", "random_search")))
            Assert.Inconclusive(
                "refs/optunahub-registry submodule not initialized " +
                "(`git submodule update --init refs/optunahub-registry`).");
        return root;
    }

    private static string WriteToyBenchmarkRegistry()
    {
        string root = Path.Combine(Path.GetTempPath(), "optunasharp_toy_registry_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, "benchmarks", "toy");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "__init__.py"),
            "from __future__ import annotations\n" +
            "from typing import Any\n" +
            "import optuna\n" +
            "import optunahub\n" +
            "\n" +
            "class Problem(optunahub.benchmarks.BaseProblem):\n" +
            "    @property\n" +
            "    def search_space(self) -> dict[str, optuna.distributions.BaseDistribution]:\n" +
            "        return {\n" +
            "            'x': optuna.distributions.FloatDistribution(-5.0, 5.0),\n" +
            "            'n': optuna.distributions.IntDistribution(0, 10),\n" +
            "            'c': optuna.distributions.CategoricalDistribution(['a', 'b', 'c']),\n" +
            "        }\n" +
            "    @property\n" +
            "    def directions(self) -> list[optuna.study.StudyDirection]:\n" +
            "        return [optuna.study.StudyDirection.MINIMIZE]\n" +
            "    def evaluate(self, params: dict[str, Any]) -> float:\n" +
            "        return (params['x'] - 2.0) ** 2 + 0.1 * params['n'] + (0.0 if params['c'] == 'b' else 1.0)\n");
        return root;
    }

    private static void TryDelete(string dir)
    {
        try { Directory.Delete(dir, recursive: true); } catch { /* best effort */ }
    }

    private static string RepoRoot([CallerFilePath] string? thisFile = null)
    {
        // thisFile = <repo>/test/OptunaSharp.Tests.Interop/OptunaHubBridgeParityTests.cs
        string dir = Path.GetDirectoryName(thisFile)!;
        return Path.GetFullPath(Path.Combine(dir, "..", ".."));
    }
}
