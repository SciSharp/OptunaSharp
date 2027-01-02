---
title: "TuRBO (2019)"
description: "Bayesian optimization inside a trust region around the best point: a local Gaussian process, Thompson sampling, and a region that grows, shrinks and restarts"
---

# TuRBO (2019)

<p class="os-article-sub">Bayesian optimization inside a trust region around the best point: a local Gaussian process, Thompson sampling, and a region that grows, shrinks and restarts</p>

<p class="os-article-source">David Eriksson et al., <a href="https://arxiv.org/abs/1910.01739">Scalable Global Optimization via Local Bayesian Optimization</a>, NeurIPS 2019: §2, Appendices C–E</p>

<!-- from: examples/methods/turbo/TurboRuns.cs, examples/methods/turbo/draw_turbo.py; run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/turbo/TurboRuns.cs -- turbo-runs.csv && python -I examples/methods/turbo/draw_turbo.py turbo-runs-curves.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/turbo/turbo-appendix-a.png" title="Open the full-size picture"><img src="~/images/methods/turbo/turbo-appendix-a.png" alt="Median regret against trials of seven samplers on the 10-D Ackley, Levy and Rastrigin functions and the 6-D Hartmann function"></a><figcaption>The paper's Appendix A experiment rerun in a study: the median regret (the best value found minus the function's minimum) of 30 runs of 500 trials on the 10-D Ackley, Levy and Rastrigin functions and the 6-D Hartmann function, for TuRBO-1 (blue: the sampler's defaults; dashed: with the paper's noise-free centre), TuRBO-5 (purple) and four other OptunaSharp samplers (this page's runs, below).</figcaption></figure>

TuRBO gives up the single global Gaussian process of [Bayesian optimization](gp.md), which over-explores in high
dimension, for local ones. It fits a Gaussian process to the points of a trust region, a box around the best point
found, proposes the next point by Thompson sampling inside the box, doubles the box after a run of improvements, halves
it after a run of failures, and restarts it elsewhere when it has shrunk away. TuRBO-$m$ runs $m$ such regions at once
and lets a Thompson-sampling bandit decide which one spends each evaluation. It is meant for expensive objectives with
tens of continuous variables and hundreds to thousands of evaluations. `TurboSampler` runs both in Optuna's loop on
OptunaSharp's own Gaussian-process stack. Our rerun of the paper's synthetic experiment confirms TuRBO-1's fast start
but not its lead after 500 trials as the sampler ships: centred on the best posterior mean, its default, TuRBO-1 ends
behind CMA-ES on three of the four functions; centred on the best observation, the paper's rule for a noise-free
objective, it finishes first on Ackley and Rastrigin. TuRBO-5 ties TuRBO-1.

## The idea

Bayesian optimization fits one Gaussian process to the whole search space and picks each point with an acquisition
function. In high dimension that goes wrong in two ways (§1): one model with one length scale per variable and one
signal variance assumes the function behaves alike everywhere, which a function with flat regions and steep ones
does not; and the space grows so much faster than any budget that the posterior stays uncertain almost everywhere,
so the acquisition keeps exploring and never exploits. TuRBO gives up the global model. It runs local optimizations,
each with its own Gaussian process inside a trust region, and spends the budget across them as a bandit would.

**The trust region (§2).** The variables are scaled to $\Omega = [0, 1]^d$. A trust region is a box centred at
$x^\star$, the best observation so far, or for a noisy objective the observation with the smallest posterior mean.
It has a base side length $L$, and its side along variable $i$ follows the local model's length scale $\lambda_i$
while the box keeps the volume $L^d$:

$$
L_i = \frac{\lambda_i L}{\big(\prod_{j=1}^{d} \lambda_j\big)^{1/d}}.
$$

A *success* is a candidate that improves on $x^\star$, a *failure* one that does not. After $\tau_\text{succ}$
successes in a row the box doubles, $L \leftarrow \min(L_\text{max}, 2L)$; after $\tau_\text{fail}$ failures in a row
it halves, $L \leftarrow L/2$; both counters restart after a change. When $L$ falls below $L_\text{min}$ the region
is discarded and a new one starts at $L_\text{init}$: a local run that has converged gives way to a fresh one
elsewhere. A box large enough to hold the whole space would make TuRBO ordinary global Bayesian
optimization.

**Thompson sampling, within and across regions (§2, Appendices D–E).** Inside a region the next point is the
minimum of one sample of the local Gaussian process, taken jointly at a set of candidates: $\min(100d, 5000)$
scrambled Sobol points in the box, of which each coordinate takes the Sobol value with probability
$\min(1, 20/d)$ and keeps $x^\star$'s otherwise, so that in high dimension a candidate moves only a few coordinates
at once. TuRBO-$m$ keeps $m$ regions, each with its own Gaussian process and counters, and draws one sample from each
region's model for every candidate:

$$
x_i \in \operatorname*{arg\,min}_{\ell} \; \operatorname*{arg\,min}_{x \in TR_\ell} f^{(i)}_\ell,
\qquad f^{(i)}_\ell \sim \mathcal{GP}^{(t)}_\ell\big(\mu_\ell(x), k_\ell(x, x')\big),
$$

so a region whose model promises the lowest value gets the evaluation, and promising regions get more of the budget
without a separate allocation rule.

**The model and the settings (Appendices C and D).** The local Gaussian process has a Matérn-5/2 kernel with one
length scale per variable (ARD) and a constant mean; its hyperparameters are fitted before each batch by maximizing
the log marginal likelihood, with $\lambda_i \in [0.005, 2]$, the signal variance $s^2 \in [0.05, 20]$ and the noise
variance $\sigma^2 \in [0.0005, 0.1]$, on standardized values. TuRBO-1 uses $\tau_\text{succ} = 3$,
$\tau_\text{fail} = \lceil d/q \rceil$ for batches of $q$, $L_\text{min} = 2^{-7}$, $L_\text{max} = 1.6$ and
$L_\text{init} = 0.8$; a batch is a success if one of its points improves on $x^\star$. TuRBO-$m$ keeps the
tolerances of $q = 1$ and counts, for each region, the batch's points it proposed.

The paper's runs (§3, Appendices A and G) take batches of 50 or 100 on a 14-D robot-pushing problem, a 60-D rover
trajectory, a 12-D cosmological fit, a 12-D lunar lander and the 200-D Ackley function, with budgets of 1,500 to
20,000 evaluations, against ten other methods: TuRBO-1 or TuRBO-$m$ finds the best values on all five, BOBYQA and
CMA-ES usually come next, and the Bayesian optimizers with one global model trail. On four synthetic functions with 500 evaluations
(Appendix A, Figure 8) TuRBO-1 and TuRBO-5 do well on all four, TuRBO-5 best on Levy and Rastrigin, TuRBO-1 sometimes
caught on Levy, and CMA-ES finds good values "eventually ... albeit considerably slower". §3.6 shows the local models
predicting better than one global model (a log loss of 1.174 against 1.284 over 50 trials), §3.7 that the restarts
of TuRBO-1 end far apart, and §3.8 a near-linear speed-up from batches of up to 64.

## TuRBO in OptunaSharp

`TurboSampler` runs TuRBO in Optuna's ask-and-tell loop, one trial at a time ($q = 1$, so $\tau_\text{fail} = d$). It
keeps no optimizer state: on every trial it replays the values of the finished trials in order to recover the side
length, the two counters and where the current local run began (`TurboOptimizer.ReconstructState`), so a study
resumed from storage continues and parallel workers agree without sharing an object. The first `nInit` trials of each
local run (by default $2d$) are scrambled Sobol points of the unit box. After them, each trial fits the local Gaussian
process to that run's points (`TurboGpFit`: a copy of [GP-BO](gp.md)'s Matérn-5/2 ARD regressor, the beyond-core GP
stack TuRBO shares with REMBO and SAASBO, fitted by a bound-constrained L-BFGS-B inside Appendix C's box), centres the
box, draws the candidates and takes the best of one joint posterior
sample at them, computed densely (a Cholesky factor of the $n \times n$ posterior covariance, $n = 1000$ at $d = 10$).
Float and integer parameters live in the box; categorical ones go to the independent sampler, and so does a study's
first trial, whose search space is not known yet. Single-objective only.

It is checked by its behaviour, not bit for bit: the Gaussian process is OptunaSharp's own, and no reference
implementation draws the same numbers. `TurboOptimizerTests`, `TurboSamplerTests` and `TurboMOptimizerTests` check
the box's volume $L^d$, the expand, shrink and restart schedule, that only a strict improvement counts, that the
fitted hyperparameters stay inside Appendix C's box, the noisy-case centre, that the Thompson draw is the joint sample
$\mu + Lz$ reproduced from the seed, and that the sampler converges.

OptunaHub has a TuRBO by the Optuna team ([`samplers/turbo`](https://hub.optuna.org/samplers/turbo/),
`TuRBOSampler`). OptunaSharp ports the paper and does not follow it, so a study moved over gets other defaults and
other trials, even with the same seed:

| OptunaHub `TuRBOSampler` | OptunaSharp `TurboSampler` |
|---|---|
| `n_trust_region=5` | `numTrustRegions = 1` (TuRBO-1; pass 5 for TuRBO-5) |
| `n_startup_trials=4` | `nInit`: $2d$ Sobol points per (re)start |
| `failure_tolerance=5` | `failureTolerance`: the paper's $d$ |
| `success_tolerance=3`, `init_length=0.8`, `max_length=1.6`, `min_length=0.5**7` | `successTolerance = 3`, `lengthInit = 0.8`, `lengthMax = 1.6`, `lengthMin = 1/128`: the same values |
| `seed`, `independent_sampler`, `deterministic_objective`, `warn_independent_sampling` | the same names in C# casing; plus `numCandidates`, `successMargin`, `minimumNoise` |

The example runs TuRBO-1 with Appendix A's 20 initial points on its 10-D Ackley function, whose minimum is 0:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(
    sampler: new TurboSampler(seed: 0, nInit: 20));
study.Optimize(t =>
{
    var x = new double[10];
    for (int i = 0; i < 10; i++) x[i] = t.SuggestFloat($"x{i}", -5, 10);
    double sq = x.Sum(v => v * v) / 10;
    double cos = x.Sum(v => Math.Cos(2 * Math.PI * v)) / 10;
    return -20 * Math.Exp(-0.2 * Math.Sqrt(sq)) - Math.Exp(cos) + 20 + Math.E;
}, nTrials: 300);
Console.WriteLine($"best value after 300 trials: {study.BestValue:F4}");
```

<!-- from: examples/methods/turbo/TurboExample.cs; run: dotnet run -c Release examples/methods/turbo/TurboExample.cs -->
```text
best value after 300 trials: 1.8092
```

## TuRBO-m: m trust regions

`numTrustRegions = m > 1` runs TuRBO-$m$ (the paper's TuRBO-5 is `numTrustRegions: 5`); `m = 1` runs TuRBO-1's code
path untouched. Each region is a TuRBO-1 with its own local model, centre, side length and counters. Which region
proposed a trial cannot be recovered from the values alone, since it depends on the earlier competitions, so each
trial records its region in the system attribute `"turbo:tr"`, the only state TuRBO-$m$ keeps, and every region is
replayed from its own trials. A region still short of its initial points gets the next trial (the lowest such region
first), at the start and after each of its restarts. Once every region is ready, each fits its model, draws its
candidates and one joint sample; the samples are put back into objective units, since each region standardizes its
own values, and the best candidate over all regions wins the trial. The failure tolerance is $d$ in every region, the
paper's choice for $q = 1$.

The example runs the paper's TuRBO-5, with 10 initial points per region, on Appendix A's 10-D Rastrigin function and
counts the trials each region proposed:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new TurboSampler(
    seed: 0, nInit: 10, numTrustRegions: 5));
study.Optimize(t =>
{
    double s = 100;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -3, 4);
        s += x * x - 10 * Math.Cos(2 * Math.PI * x);
    }
    return s;
}, nTrials: 300);
var perRegion = study.Trials
    .GroupBy(t => t.SystemAttrs.TryGetValue("turbo:tr", out var r)
        ? $"{r}" : "none")
    .OrderBy(g => g.Key)
    .Select(g => $"{g.Key}: {g.Count()}");
Console.WriteLine($"best value after 300 trials: {study.BestValue:F4}");
Console.WriteLine($"trials per trust region: {string.Join(", ", perRegion)}");
```

<!-- from: examples/methods/turbo/TurboMExample.cs; run: dotnet run -c Release examples/methods/turbo/TurboMExample.cs -->
```text
best value after 300 trials: 34.1425
trials per trust region: 0: 131, 1: 72, 2: 17, 3: 27, 4: 52, none: 1
```

The bandit gave one region 131 of the 300 trials and another 17; the first trial ("none") went to the independent
sampler.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp (`TurboSampler`) | Note |
|---|---|---|---|
| Initial points per (re)start | 20 at $d = 10$ (Appendix A), 50 to 200 in §3; TuRBO-5: 10 per region | `nInit` = $2d$ | the authors' code recommends $2d$ |
| Initial design | a Latin hypercube (Appendix A) | scrambled Sobol points | BoTorch's tutorial's choice |
| Candidates | $\min(100d, 5000)$ (Appendix D) | `numCandidates` = $\min(100d, 5000)$ | the same |
| $L_\text{init}$, $L_\text{min}$, $L_\text{max}$ | 0.8, $2^{-7}$, 1.6 (Appendix D) | `lengthInit`, `lengthMin`, `lengthMax`: the same | |
| $\tau_\text{succ}$ | 3 (Appendix D) | `successTolerance` = 3 | BoTorch's tutorial: 10 |
| $\tau_\text{fail}$ | $\lceil d/q \rceil$ (Appendix D) | `failureTolerance` = $d$ (one trial at a time) | the authors' code: $\max(4, d)$, for TuRBO-$m$ $\max(5, d)$ |
| A success | a point that improves on $x^\star$ (§2) | `successMargin` = 0: any improvement | the authors' code and BoTorch's tutorial: by $10^{-3} \lvert f^\star \rvert$ |
| Hyperparameter bounds | $\lambda$ in [0.005, 2], $s^2$ in [0.05, 20], $\sigma^2$ in [0.0005, 0.1] (Appendix C) | the same; `minimumNoise` = 0.0005 | the authors' code lets $\sigma^2$ reach 0.2 |
| Hyperparameter fit | maximum marginal likelihood, a constant mean (Appendix C) | maximum a posteriori with Optuna's priors, zero mean on standardized values | a copy of GP-BO's regressor |
| Centre | the best observation; with noise, the smallest posterior mean (§2) | `deterministicObjective` = false: the best posterior mean | `true` for the best observation |
| Trust regions | TuRBO-1, or $m$ = 5 or 20 (§3) | `numTrustRegions` = 1 | |
| Batch size $q$ | 10 to 100 (§3, Appendix A) | one trial per ask | parallel workers ask at once |
| `independentSampler` | — | `RandomSampler` | categorical parameters and the first trial |
| `seed` | — | null | |

## What our runs show

We reran the paper's Appendix A experiment (Figure 8) in a study: the 10-D Ackley and Levy functions on
$[-5, 10]^{10}$, the 10-D Rastrigin function on $[-3, 4]^{10}$ and the 6-D Hartmann function on $[0, 1]^6$, 500 trials,
and like the paper 30 runs (seeds 0 to 29). TuRBO-1 takes the paper's 20 initial points, TuRBO-5 10 per region; a
second TuRBO-1 way passes `deterministicObjective: true`, the paper's centre for a noise-free objective. The others
are OptunaSharp's GP-BO (`GPSampler` with 20 initial points), CMA-ES, TPE and random search with their defaults. The
paper asked batches of 10 and plotted means with their standard errors; the tables give the median regret (the best
value found minus the function's minimum) and its interquartile range after 100, 250 and 500 trials, and mark a column
↑ (lower regret), ↓ (higher) or ≈ against TuRBO-1 by the rank-sum test at $\alpha = 0.05$.

<!-- from: examples/methods/turbo/TurboRuns.cs; run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/turbo/TurboRuns.cs -- turbo-runs.csv (about 3 h 15 min at 16 parallel runs; add --from-csv before the CSV to reprint the tables from an earlier run) -->
**Regret after 100 trials**, median (interquartile range) of 30 runs; lower is better. ↑ / ↓: better /
worse than TuRBO-1 by the rank-sum test (α = 0.05), ≈: no significant difference

| Problem | TuRBO-1 | TuRBO-1, best observation as centre | TuRBO-5 | GP-BO | CMA-ES | TPE | Random |
|---|---|---|---|---|---|---|---|
| Ackley, d = 10 | 2.78 (0.526) | 2.94 (0.95) ≈ | 5.36 (1.61) ↓ | 3.44 (0.58) ↓ | 5.51 (0.861) ↓ | 5.31 (1.22) ↓ | 10.2 (1.41) ↓ |
| Levy, d = 10 | 3.66 (2.48) | 2.78 (3.12) ≈ | 14.1 (5.22) ↓ | 2.55 (1.8) ≈ | 2.54 (1.24) ↑ | 7.76 (6.91) ↓ | 14.9 (5.93) ↓ |
| Rastrigin, d = 10 | 54 (15.6) | 33.3 (14.3) ↑ | 77.3 (15) ↓ | 76.2 (4.73) ↓ | 58.2 (10.4) ≈ | 74.3 (15.2) ↓ | 80.1 (10.1) ↓ |
| Hartmann, d = 6 | 3.49e−3 (0.119) | 1.85e−3 (0.119) ≈ | 0.125 (0.102) ↓ | 1.4e−4 (0.119) ↑ | 0.287 (0.151) ↓ | 0.129 (0.115) ↓ | 1.2 (0.469) ↓ |

<!-- from: examples/methods/turbo/TurboRuns.cs; run: as above -->
**Regret after 250 trials**, median (interquartile range) of 30 runs; lower is better. ↑ / ↓: better /
worse than TuRBO-1 by the rank-sum test (α = 0.05), ≈: no significant difference

| Problem | TuRBO-1 | TuRBO-1, best observation as centre | TuRBO-5 | GP-BO | CMA-ES | TPE | Random |
|---|---|---|---|---|---|---|---|
| Ackley, d = 10 | 1.64 (0.63) | 0.253 (0.138) ↑ | 1.68 (0.369) ≈ | 3.2 (0.304) ↓ | 3.08 (0.498) ↓ | 3.04 (0.969) ↓ | 9.34 (0.897) ↓ |
| Levy, d = 10 | 1.85 (1.72) | 1.95 (2.73) ≈ | 2.73 (3.36) ↓ | 0.953 (0.705) ↑ | 0.519 (0.396) ↑ | 5.82 (4.69) ↓ | 13.9 (5.05) ↓ |
| Rastrigin, d = 10 | 44.7 (9.06) | 24.1 (11.3) ↑ | 43.1 (18.9) ≈ | 73.6 (4.74) ↓ | 51.8 (12.4) ↓ | 56.3 (13.2) ↓ | 74.4 (10.4) ↓ |
| Hartmann, d = 6 | 9.46e−4 (1.17e−3) | 7.77e−4 (4.1e−4) ≈ | 1.03e−3 (0.0899) ≈ | 4.93e−5 (0.119) ≈ | 0.0116 (0.0239) ↓ | 0.0236 (0.0218) ↓ | 1.1 (0.416) ↓ |

<!-- from: examples/methods/turbo/TurboRuns.cs; run: as above -->
**Regret after 500 trials**, median (interquartile range) of 30 runs; lower is better. ↑ / ↓: better /
worse than TuRBO-1 by the rank-sum test (α = 0.05), ≈: no significant difference

| Problem | TuRBO-1 | TuRBO-1, best observation as centre | TuRBO-5 | GP-BO | CMA-ES | TPE | Random |
|---|---|---|---|---|---|---|---|
| Ackley, d = 10 | 1.24 (0.484) | 0.207 (0.108) ↑ | 1.45 (0.271) ≈ | 2.97 (0.316) ↓ | 0.475 (0.393) ↑ | 2.42 (0.325) ↓ | 8.97 (0.807) ↓ |
| Levy, d = 10 | 0.644 (1.55) | 1.52 (1.76) ≈ | 1.06 (1.62) ≈ | 0.397 (0.374) ↑ | 0.11 (0.196) ↑ | 4.24 (5.28) ↓ | 11.1 (4.32) ↓ |
| Rastrigin, d = 10 | 38.6 (10) | 19.6 (6.75) ↑ | 33.7 (11.8) ≈ | 72.9 (2.85) ↓ | 36.2 (19) ≈ | 47.8 (7.08) ↓ | 69.7 (7.94) ↓ |
| Hartmann, d = 6 | 4.89e−4 (2.89e−4) | 5.24e−4 (3.59e−4) ≈ | 6.31e−4 (4.55e−4) ≈ | 1.97e−5 (0.119) ≈ | 3.75e−5 (5.16e−5) ↑ | 0.0118 (0.0101) ↓ | 0.839 (0.366) ↓ |

**TuRBO-1 against the rest (Appendix A).** Confirmed for the start, in part for the finish. After 100 trials TuRBO-1
is ahead of every other way on Ackley, and of all but its own variant and CMA-ES on Rastrigin; only GP-BO (on
Hartmann) and CMA-ES (on Levy) are ahead of it. After 500 trials, as the sampler ships, CMA-ES has passed it on Ackley, Levy and Hartmann;
with the paper's noise-free centre TuRBO-1 finishes first on Ackley (0.207) and Rastrigin (19.6), which the paper's
Figure 8 shows TuRBO doing.

**TuRBO-5 (Appendix A).** Contradicted in a study. The paper finds TuRBO-5 "clearly" best on Levy and best on
Rastrigin; here TuRBO-5 ties TuRBO-1 after 500 trials on all four functions and trails it after 100 trials on all
four, the price of its 50 initial points, and on Levy CMA-ES (0.11) and GP-BO (0.397) lead both.

**CMA-ES (Appendix A).** In part. The paper finds CMA-ES "considerably slower" than TuRBO on Ackley, Rastrigin and
Hartmann and stuck on Levy. Slower at first, yes: after 100 trials it trails TuRBO-1 on Ackley and Hartmann. After 500
it leads TuRBO-1 as shipped on three functions, and on Levy it has the lowest median after 100, 250 and 500
trials.

**The global model.** GP-BO stalls on Ackley (2.97) and on Rastrigin, where its median (72.9) is no better than random
search's (69.7), as §1 predicts of a global model in ten dimensions; on Levy it beats TuRBO-1 (0.397 against 0.644).
On the 6-D Hartmann function its median is the lowest (1.97e−5), but its interquartile range of 0.119 shows a quarter
or more of its runs stopping about 0.12 above the minimum, where TuRBO's ranges stay below 0.0005.

## Differences from the paper

- **The centre (paper audit PA-48).** The paper centres the box on the best observation when the objective is noise
  free and on the smallest posterior mean when it is noisy (§2); `TurboSampler` uses the posterior mean unless
  `deterministicObjective: true`, and the default is `false`, so a noise-free objective gets the noisy rule. Effect on
  Appendix A's functions: after 500 trials the paper's rule lowers the median regret from 1.24 to 0.207 on Ackley and
  from 38.6 to 19.6 on Rastrigin, and ties on Levy and Hartmann. Pass `deterministicObjective: true` for a noise-free
  objective.
- **The local model (PA-49).** The paper fits the hyperparameters by maximum marginal likelihood with a constant mean
  (Appendix C); OptunaSharp's regressor is a copy of GP-BO's, so the fit is a maximum a posteriori estimate under Optuna's
  priors, inside the paper's bounds, with a zero mean on values standardized by their mean. The Thompson draw is the
  latent function's joint posterior (the authors' code adds the observation noise). Effect: not separated.
- **The initial points (PA-50).** Appendix A takes 20 points from a Latin hypercube; OptunaSharp draws `nInit`
  scrambled Sobol points per (re)start, $2d$ by default, as BoTorch's tutorial does. Effect: not separated; the runs
  above pass the paper's 20.
- **One trial at a time.** The paper evaluates batches of $q = 10$ to 100, with $\tau_\text{fail} = \lceil d/q \rceil$;
  a study asks one trial at a time, so $\tau_\text{fail} = d$ and every proposal sees every earlier result. Parallel
  workers ask concurrently, each trial a separate proposal.
- **The Thompson draw's cost.** The paper samples through GPyTorch's scalable solvers (Appendix C); OptunaSharp forms
  the dense $n \times n$ posterior covariance of the $n = \min(100d, 5000)$ candidates and factors it on every trial,
  $O(n^3)$, which at $d \ge 50$ means a 5,000 × 5,000 Cholesky per trial. Lower `numCandidates` when that dominates.
- **Categorical parameters and the first trial.** The trust region is continuous: categorical parameters, and the
  study's first trial, go to the independent sampler.

## Relationship to the lineage

- **From [GP-BO (2012)](gp.md):** the Gaussian process, a copy of GP-BO's (`GPRegressor`: the Matérn-5/2 ARD kernel,
  its gradient, the managed L-BFGS-B) kept apart so GP-BO's parity with Optuna is untouched, now fitted locally under
  the paper's bounds; the acquisition function becomes a Thompson sample inside a trust region.
- **Beside [CMA-ES (2001)](cma-es.md):** another local search that adapts its scale (a step size and a covariance,
  where TuRBO adapts a box and a model) and the paper's strongest non-Bayesian baseline.
- **Beside [REMBO (2016)](rembo.md) and [SAASBO (2021)](saasbo.md):** the other two answers to high-dimensional
  Bayesian optimization in OptunaSharp: a random low-dimensional embedding, and a sparse prior that switches most
  variables off; TuRBO assumes no structure and works locally instead.

## See also

[GP-BO (2012)](gp.md) · [CMA-ES (2001)](cma-es.md) · [REMBO (2016)](rembo.md) · [SAASBO (2021)](saasbo.md) ·
[Samplers](../samplers.md) · the [API reference](../../api/index.md)

> Based on David Eriksson, Michael Pearce, Jacob R. Gardner, Ryan Turner and Matthias Poloczek, “[Scalable Global Optimization via Local Bayesian Optimization](https://arxiv.org/abs/1910.01739)”, Advances in Neural Information Processing Systems 32 (NeurIPS 2019): the algorithm (§2), its Gaussian process, settings and Thompson sampling (Appendices C–E), and the experiments (§3, Appendix A).
