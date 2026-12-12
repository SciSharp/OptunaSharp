using System;
using System.Collections.Generic;
using System.Linq;
using OptunaSharp.Distributions;
using OptunaSharp.Samplers;

namespace OptunaSharp.Benchmark.VolleyEval;

/// <summary>
///     The v0 contender set: the eight competitive native samplers, each with paper-default
///     hyperparameters (v0 does <b>not</b> tune — that is the nested-hyperopt protocol of the full
///     plan). Every sampler is seeded through OptunaSharp's <see cref="LazyRandomState" /> so a round is
///     bit-reproducible. BoTorch / pyCMA interop are intentionally out of scope for v0 (Tier-0, no
///     Python).
///
///     <para>
///         <b>Trial caps.</b> <c>gp</c> and <c>tpe</c> carry caps because their per-trial cost is
///         superlinear: GP refits an O(n³) posterior every trial, and multi-objective TPE's density
///         estimate grows with the trial count. The caps bind only on the large-budget challenge (ZDT1,
///         budget 8000) — GP is held to 80 trials (also keeping it low-D/low-budget, where the plan says
///         it is viable) and TPE to 300; on the small challenges (Rosenbrock 300, NK 200) neither cap
///         binds. This is deliberate and reported: at a large budget the cheap evolutionary champion
///         converges and wins while the sample-efficient-but-expensive samplers are throttled — the
///         plan's two-leaderboards (per-trial vs per-wall-clock) tension made concrete.
///     </para>
/// </summary>
public static class ContenderRegistry
{
    /// <summary>GP's trial ceiling — its cubic refit makes a full 8000-trial run take hours.</summary>
    public const int GpTrialCap = 80;

    /// <summary>Multi-objective TPE's trial ceiling on large-budget challenges.</summary>
    public const int TpeTrialCap = 300;

    /// <summary>
    ///     The eight native contenders in profile-matrix order, each carrying its hyperparameter space
    ///     (the <c>tunedBuild</c> argument) for the nested-hyperopt protocol. The ranges are small,
    ///     well-known knob spaces per sampler; <c>random</c> has none. The <c>tunedBuild</c> suggests the
    ///     knobs and constructs the sampler, so replaying the winning recipe through a <see cref="FixedTrial" />
    ///     rebuilds exactly the tuned sampler.
    /// </summary>
    /// <remarks>
    ///     <c>cmaes</c> is Optuna's CMA-ES (<c>learnCategoricals: false</c> in both builds), not the port's default
    ///     <see cref="CmaEsSampler" />. Since <c>5db50cf</c> (2026-12-01) that default learns categorical parameters
    ///     with CatCMA with margin. The suite is built around Optuna's sampler, which hands every categorical
    ///     parameter to its independent sampler. On a purely categorical challenge it is then RandomSampler bit for
    ///     bit: the inertness test <c>CmaFamily_IsInert_OnCategorical_Nk</c> and the
    ///     <c>nk_landscape:home-wins-column</c> gate depend on that, and both failed while the contender followed the
    ///     default (QA-102, 2026-12-12). To score CatCMA, add a contender of its own under another name, so that
    ///     neither expectation silently changes meaning.
    /// </remarks>
    public static IReadOnlyList<Contender> All { get; } = new[]
    {
        new Contender("random", seed => new RandomSampler(seed)),

        new Contender("qmc", seed => new QMCSampler(seed: seed), tunedBuild: (t, seed) =>
            new QMCSampler(
                qmcType: (string)t.SuggestCategorical("qmc_type", new CategoricalChoice[] { "sobol", "halton" }).Value!,
                scramble: Bool(t, "scramble"),
                seed: seed)),

        new Contender("tpe", seed => new TPESampler(seed: seed), trialCap: TpeTrialCap, tunedBuild: (t, seed) =>
            new TPESampler(
                nStartupTrials: (int)t.SuggestInt("n_startup_trials", 5, 30),
                nEiCandidates: (int)t.SuggestInt("n_ei_candidates", 12, 48),
                multivariate: Bool(t, "multivariate"),
                constantLiar: Bool(t, "constant_liar"),
                seed: seed)),

        new Contender("gp", seed => new GPSampler(seed: seed), trialCap: GpTrialCap, tunedBuild: (t, seed) =>
            new GPSampler(
                seed: seed,
                nStartupTrials: (int)t.SuggestInt("n_startup_trials", 5, 20),
                deterministicObjective: Bool(t, "deterministic_objective"))),

        // Optuna's CMA-ES, pinned (QA-102): since 5db50cf the port's default CmaEsSampler is CatCMA, which learns
        // categoricals. VolleyEval's design measures Optuna's sampler, which is inert on categoricals and falls back to
        // its independent sampler there (the inertness test, the nk_landscape gate, BENCHMARK_VOLLEYEVAL_PLAN.md).
        new Contender("cmaes", seed => new CmaEsSampler(seed: seed, learnCategoricals: false), tunedBuild: (t, seed) =>
            new CmaEsSampler(
                sigma0: t.SuggestFloat("sigma0", 0.05, 2.0, log: true),
                nStartupTrials: (int)t.SuggestInt("n_startup_trials", 1, 5),
                useSeparableCma: Bool(t, "use_separable_cma"),
                seed: seed,
                learnCategoricals: false)),

        new Contender("lmcma", seed => new LmCmaSampler(seed: seed), tunedBuild: (t, seed) =>
            new LmCmaSampler(
                nStartupTrials: (int)t.SuggestInt("n_startup_trials", 1, 5),
                popsize: (int)t.SuggestInt("popsize", 8, 40),
                nVectors: (int)t.SuggestInt("n_vectors", 2, 12),
                seed: seed)),

        new Contender("nsga2", seed => new NSGAIISampler(seed: seed), tunedBuild: (t, seed) =>
            new NSGAIISampler(
                populationSize: (int)t.SuggestInt("population_size", 10, 100),
                crossoverProb: t.SuggestFloat("crossover_prob", 0.5, 1.0),
                swappingProb: t.SuggestFloat("swapping_prob", 0.0, 0.5),
                seed: seed)),

        new Contender("nsga3", seed => new NSGAIIISampler(seed: seed), tunedBuild: (t, seed) =>
            new NSGAIIISampler(
                populationSize: (int)t.SuggestInt("population_size", 10, 100),
                crossoverProb: t.SuggestFloat("crossover_prob", 0.5, 1.0),
                swappingProb: t.SuggestFloat("swapping_prob", 0.0, 0.5),
                seed: seed)),
    };

    // Suggest a boolean knob as a two-value categorical.
    private static bool Bool(BaseTrial t, string name)
        => (bool)t.SuggestCategorical(name, new CategoricalChoice[] { false, true }).Value!;

    /// <summary>
    ///     The cheap subset (everything except GP) — used by the smoke tests, which need the three-radical
    ///     invariants (all satisfied without GP) to run in a few seconds rather than minutes.
    /// </summary>
    public static IReadOnlyList<Contender> Cheap { get; } =
        All.Where(c => c.Name != "gp").ToArray();

    /// <summary>Look up contenders by name (case-insensitive); throws on an unknown name.</summary>
    public static IReadOnlyList<Contender> Select(IEnumerable<string> names)
    {
        var byName = All.ToDictionary(c => c.Name, StringComparer.OrdinalIgnoreCase);
        var result = new List<Contender>();
        foreach (var n in names)
        {
            if (!byName.TryGetValue(n, out var c))
                throw new ArgumentException(
                    $"Unknown contender '{n}'. Known: {string.Join(", ", byName.Keys)}.");
            result.Add(c);
        }
        return result;
    }
}
