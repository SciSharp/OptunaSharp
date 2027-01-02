---
title: "SMS-EMOA (2007)"
description: "A steady-state evolutionary algorithm that discards, one offspring at a time, the solution adding the least hypervolume to the worst front"
---

# SMS-EMOA (2007)

<p class="os-article-sub">A steady-state evolutionary algorithm that discards, one offspring at a time, the solution adding the least hypervolume to the worst front</p>

<p class="os-article-source">Beume et al., <a href="https://doi.org/10.1016/j.ejor.2006.08.008">SMS-EMOA: Multiobjective selection based on dominated hypervolume</a>, European Journal of Operational Research 181(3) (2007): §2, Algorithms 1 and 2</p>

<!-- from: examples/methods/sms-emoa/SmsEmoaRuns.cs, examples/methods/sms-emoa/draw_sms_emoa.py; run: dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- sms-emoa-runs.csv && python -I examples/methods/sms-emoa/draw_sms_emoa.py sms-emoa-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/sms-emoa/sms-emoa-ebn.png" title="Open the full-size picture"><img src="~/images/methods/sms-emoa/sms-emoa-ebn.png" alt="SMS-EMOA's and NSGA-II's final populations on a convex front with a knee and on a concave front"></a><figcaption>The paper's §3.1 study redone: SMS-EMOA's final population of 100 (orange) and NSGA-II's (grey rings) after 20,000 trials on two EBN problems with 20 variables. On the convex front SMS-EMOA crowds its points around the knee and thins out the flanks, where NSGA-II spreads its points further (this page's runs, below).</figcaption></figure>

SMS-EMOA keeps [NSGA-II](nsga-ii.md)'s nondominated sorting but replaces both its generational loop and its
crowding distance. It is steady-state: one offspring per step, then the one solution of the worst front whose loss
costs the least hypervolume is discarded. Selecting by the indicator most comparisons are judged by steers the
population to a high-hypervolume front, and so the points gather where the front trades best, at its knees. In
OptunaSharp it is `SmsEmoaSampler`, which follows pymoo's implementation of the survival step. On our reruns of the
paper's ZDT table it converges closer than the paper reports and covers the front as well as the paper's runs did,
except on ZDT4, where only three of ten runs cover the whole front.

## The idea

The hypervolume, or S metric, of a set $B$ of objective vectors is the volume it dominates up to a reference point
(§1, Eq. 2):

$$
S(B, y_{ref}) = \Lambda\left( \bigcup_{y \in B} \{ y' \mid y \prec y' \prec y_{ref} \} \right)
$$

It rewards convergence and spread at once: a set of fixed size with the largest S consists of Pareto-optimal points,
and those points are well distributed. SMS-EMOA (§2) selects by it directly. Starting from a random population of
$\mu$, each step makes one offspring $q$ by variation (Algorithm 1) and removes one member of $P_t \cup \{q\}$
(Algorithm 2): sort the $\mu + 1$ solutions into fronts $R_1, \dots, R_v$, and from the worst front drop the $s$
with the smallest exclusive contribution

$$
\Delta_S(s, R_v) = S(R_v) - S(R_v \setminus \{s\}).
$$

A solution that dominates another is never dropped for it, so the population's hypervolume never decreases:
$S(P_t) \le S(P_{t+1})$ (Eq. 4). Removing one solution per step keeps the work at $\mu + 1$ contributions, where a
$(\mu + \lambda)$ selection would have to compare every subset. In two objectives the paper omits the reference point
and always keeps the two extreme solutions; with more objectives it sets the reference point to the worst objective
values plus 1.0, recomputed each generation (§2.1.3). Two objectives have a closed form, sorted by $f_1$:
$\Delta_S(s_i) = (f_1(s_{i+1}) - f_1(s_i)) (f_2(s_{i-1}) - f_2(s_i))$ (Eq. 6); three take an $O(\mu^3)$ grid method
(§2.3). A cheaper variant, "dp" (Algorithm 3), drops the dominated solution with the most dominators while the
population still holds dominated solutions.

On EBN problems with fronts of every curvature (§3.1, Fig. 2) the population gathers near knees and keeps fewer
points on the flanks. On ZDT1–4 and ZDT6 (Table 1, 20,000 evaluations) SMS-EMOA had the best S metric on every
problem but ZDT6, where SPEA2 led, and on DTLZ1–4 (Table 2) the best on all four, ahead of NSGA-II, C-NSGA-II,
SPEA2 and ε-MOEA. The paper counts only "successful" runs, those "distributed over the whole true Pareto front"
(§3.2), and reports the airfoil designs of §4 as the first runs that always dominated the baseline design.

## SMS-EMOA in OptunaSharp

`SmsEmoaSampler` runs the steady-state loop over Optuna's trials: the first `populationSize` trials are the initial
population, and every later trial is one offspring, made by the same child generation as `NSGAIISampler` (binary
tournaments, `SBXCrossover` and `PolynomialMutation` by default). When an offspring completes, the survival step of
pymoo's `SMSEMOA` removes one solution: the least contributor of the worst front, with the objectives normalized to
the survivors' ideal and nadir points and the reference point at $1 + 10$ in that box. The survivors are rebuilt by
replaying the survival step over the study's complete trials in trial order, so a study resumed in a new process
rebuilds the same population; a failed trial, however, stops that replay (see "What our runs show").
Categorical and single-valued parameters go to the independent sampler. SMS-EMOA has no Optuna counterpart; it is
validated by convergence and the hypervolume it reaches. The example runs ZDT1 at the paper's population and budget:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Visualization;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(
    directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
    sampler: new SmsEmoaSampler(populationSize: 100, seed: 42));
study.Optimize(t =>
{
    var x = new double[30];
    for (int i = 0; i < 30; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = 1 + 9 * x.Skip(1).Sum() / 29;
    return new[] { x[0], g * (1 - Math.Sqrt(x[0] / g)) };
}, nTrials: 20000);
var history = HypervolumeHistory.GetInfo(study, new[] { 1.0, 1.0 });
Console.WriteLine($"Pareto-optimal trials: {study.BestTrials.Count}");
Console.WriteLine($"Hypervolume: {history.Values[^1]:F4} (the true front: 0.6667)");
```

<!-- from: examples/methods/sms-emoa/SmsEmoaExample.cs; run: dotnet run -c Release examples/methods/sms-emoa/SmsEmoaExample.cs -->
```text
Pareto-optimal trials: 1319
Hypervolume: 0.6653 (the true front: 0.6667)
```

The constructor also takes `crossover`, `mutation`, `crossoverProb`, `mutationProb` and `swappingProb`, as
`NSGAIISampler` does, and `hvReferenceEps`, the reference point's offset in the normalized box.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Population $\mu$ | 100 in the benchmarks (§3.2); a lower bound recommended (§2.1.2) | `populationSize: 50` | |
| Variation | SBX and polynomial mutation with ε-MOEA's parameters (§3.2, footnote 1) | `SBXCrossover` ($\eta = 20$ in a multi-objective study), `crossoverProb: 0.9`; `PolynomialMutation` ($\eta = 20$), probability $1/n$ | the paper defers the values to its references [9, 10] |
| Parent selection | not specified ("generate($P_t$)") | `NSGAIISampler`'s binary tournament on dominance | see the [NSGA-II](nsga-ii.md) page |
| Survival | the least $\Delta_S$ in the worst front (Algorithm 2) | the same | |
| Reference point | 2-D: none, extremes kept; more objectives: worst values + 1.0 (§2.1.3) | $1 +$ `hvReferenceEps` ($= 10$) in the survivors' normalized box | see "Differences" |
| Variant | basic or "dp" (Algorithm 3) | basic only | |
| Budget | 20,000 evaluations on ZDT, 30,000 on DTLZ (100,000 on DTLZ3) | the study's `nTrials` | |

## What our runs show

We reran the paper's Table 1: ZDT1–4 and ZDT6, population 100, 20,000 evaluations, ten runs (seeds 0 to 9; the
paper made five), measured on the final population. Table 1's NSGA-II row is matched by `NSGAIISampler` with its
paper's settings. The convergence measure is the mean distance from each member to the nearest point of the true
front; the S metric uses the reference point (1.1, 1.1), which the paper does not state but which every value of its
table stays just below. Like the paper, the tables give the mean and, in parentheses, the standard deviation.

<!-- from: examples/methods/sms-emoa/SmsEmoaRuns.cs; run: dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- sms-emoa-runs.csv -->
**Convergence measure**, 20,000 evaluations, final population of 100: mean (standard deviation); lower is better

| Run | ZDT1 | ZDT2 | ZDT3 | ZDT4 | ZDT6 |
|---|---|---|---|---|---|
| The paper: SMS‑EMOA | 4.44e−4 (2.88e−5) | 4.1e−4 (2.34e−5) | 5.72e−4 (5.81e−5) | 2.52e−3 (1.4e−3) | 0.0504 (0.0217) |
| The paper: NSGA‑II | 5.49e−4 (6.62e−5) | 3.79e−4 (1.88e−5) | 2.32e−3 (1.4e−4) | 6.39e−3 (4.3e−3) | 0.079 (6.7e−3) |
| SmsEmoaSampler | 1.97e−4 (4.83e−5) | 2.12e−4 (7.3e−5) | 1.46e−4 (3.86e−5) | 3.17e−3 (2.17e−3) | 0.016 (3.92e−4) |
| NSGAIISampler, paper settings | 1.95e−3 (3.32e−4) | 1.98e−3 (5.09e−4) | 1.03e−3 (1.78e−4) | 3.93e−3 (1.42e−3) | 0.0233 (1.57e−3) |

**S metric** (reference point (1.1, 1.1)), 20,000 evaluations, final population of 100: mean (standard deviation); higher is better

| Run | ZDT1 | ZDT2 | ZDT3 | ZDT4 | ZDT6 |
|---|---|---|---|---|---|
| The paper: SMS‑EMOA | 0.872 (2.26e−5) | 0.539 (3.6e−5) | 1.33 (2.11e−5) | 0.868 (2.58e−3) | 0.435 (0.0296) |
| The paper: NSGA‑II | 0.87 (3.85e−4) | 0.537 (3.01e−4) | 1.33 (1.72e−4) | 0.861 (6.4e−3) | 0.396 (8.94e−3) |
| SmsEmoaSampler | 0.872 (8.47e−5) | 0.537 (1.76e−3) | 1.31 (0.0352) | 0.845 (0.0254) | 0.483 (6.71e−4) |
| NSGAIISampler, paper settings | 0.868 (6.03e−4) | 0.533 (3.18e−3) | 1.32 (0.0264) | 0.839 (0.0218) | 0.472 (2.17e−3) |
| The true front | 0.877 | 0.543 | 1.33 | 0.877 | 0.508 |

**Runs that cover the front** (every point of the true front within 0.05 of the final population): count, and their mean S metric

| Run | ZDT1 | ZDT2 | ZDT3 | ZDT4 | ZDT6 |
|---|---|---|---|---|---|
| SmsEmoaSampler | 10 of 10: 0.872 | 9 of 10: 0.538 | 8 of 10: 1.33 | 3 of 10: 0.866 | 10 of 10: 0.483 |
| NSGAIISampler, paper settings | 10 of 10: 0.868 | 8 of 10: 0.534 | 9 of 10: 1.32 | 2 of 10: 0.866 | 8 of 10: 0.473 |

<!-- from: examples/methods/sms-emoa/SmsEmoaRuns.cs (the three tables above); run: dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- --from-csv sms-emoa-runs.csv -->
**Convergence.** Confirmed: `SmsEmoaSampler` ends 2 to 4 times closer to the true front than the paper's SMS-EMOA on
ZDT1, ZDT2, ZDT3 and ZDT6, and on ZDT4 within the runs' spread of it (3.17e−3 against 2.52e−3). It also ends closer
than `NSGAIISampler` with the same operators: 7 to 10 times on ZDT1 to ZDT3, 1.5 times on ZDT6, and about as close on
ZDT4 (the paper found SMS-EMOA ahead of NSGA-II on four of the five).

**The S metric.** Confirmed, once runs are counted as the paper counts them. Averaged over all ten runs, ZDT3 and ZDT4
fall short (1.31 and 0.845) because some runs miss part of the front; the paper averages only the runs that cover
it. Counting only those, our S metric matches the paper's to within 0.002 on ZDT1 to ZDT4 (0.872, 0.538, 1.33,
0.866) and beats it on ZDT6 (0.483 against 0.435), and it is at least `NSGAIISampler`'s on every problem. ZDT4 is the exception the paper
did not meet: its local fronts hold seven of our ten SMS-EMOA runs and eight of the NSGA-II ones away from part of the
global front, where the paper assumed every algorithm "jumped across" them.

**Where the points go.** The picture at the top repeats §3.1 on EBN with 20 variables: on the convex front SMS-EMOA
packs its points around the knee and leaves the flanks thinner than NSGA-II does, as the paper describes. Neither
reaches the flanks' far ends in 20,000 trials, where every variable must be exactly 0 or 1.

**A failed trial.** Not a claim of the paper, but found while checking the sampler: its replay of the population
walks the trial numbers and stops at the first one that is not complete. ZDT1 with one NaN value (a failed trial),
`populationSize: 100`, seed 0, hypervolume of all trials up to (1, 10), where the true front's is 9.67:

<!-- from: examples/methods/sms-emoa/SmsEmoaFailedTrial.cs; run: dotnet run -c Release examples/methods/sms-emoa/SmsEmoaFailedTrial.cs -->
| Failed trial | 500 trials | 1,000 trials | 5,000 trials |
|---|---|---|---|
| none | 7.5218 | 8.3676 | 9.5694 |
| trial 50 | 6.9396 | 7.1012 | 7.2661 |
| trial 500 | 7.5218 | 7.9371 | 8.0907 |

A failure among the first 100 trials keeps the initial population from ever forming, so every later trial is drawn
at random; a failure after it freezes the population, and the study improves only through the offspring of that
frozen set ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-23). Until it
is fixed, keep the objective of an `SmsEmoaSampler` study from failing, for example by returning a large finite
penalty instead of NaN.

## Differences from the paper

- **The reference point.** OptunaSharp follows pymoo: objectives normalized to the survivors' ideal and nadir points,
  the reference point at $1 + 10$. In two objectives that far point gives the two extremes the largest contributions,
  so they survive, as the paper's rule keeps them; with three or more objectives the boundary solutions weigh more
  than under the paper's worst-plus-1.0 point
  ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-21).
- **Parent selection.** Parents come from `NSGAIISampler`'s binary tournaments on dominance alone (the paper leaves
  selection unspecified); each trial is one offspring, as in the paper.
- **The general hypervolume routine.** Contributions come from leave-one-out hypervolumes rather than the paper's
  two- and three-objective formulas; the result is the same.
- **No "dp" variant.** Only the basic $\Delta_S$ selection of Algorithm 2 is implemented (PA-22).
- **Failed trials.** The paper's loop has no failed evaluations. Here a failed trial stops the population's replay,
  which disables the algorithm for the rest of the study (above; PA-23).

## Relationship to the lineage

- **To [NSGA-II](nsga-ii.md):** the same nondominated sorting; the crowding distance becomes the hypervolume
  contribution, and the generational $(\mu + \mu)$ step becomes a steady $(\mu + 1)$ one.
- **To [NSGA-III](nsga-iii.md), [AGE-MOEA](age-moea.md) and [AGE-MOEA-2](age-moea-2.md):** the other ways to
  replace NSGA-II's crowding distance: reference points, and a survival score fitted to the front's geometry.
- **To [JANUS-SMS-EMOA-CMIX](janus-sms-emoa-cmix.md):** an OptunaSharp sampler that keeps this survival step and adds
  JANUS's geometry-guided offspring.

## See also

[NSGA-II (2002)](nsga-ii.md) · [NSGA-III (2014)](nsga-iii.md) · [AGE-MOEA-2 (2022)](age-moea-2.md) ·
[Hypervolume](hypervolume.md) · [Samplers](../samplers.md) · [Multi-objective optimization](../multi-objective.md) ·
the [API reference](../../api/index.md)

> Based on Nicola Beume, Boris Naujoks and Michael Emmerich,
> “[SMS-EMOA: Multiobjective selection based on dominated hypervolume](https://doi.org/10.1016/j.ejor.2006.08.008)”,
> European Journal of Operational Research 181(3) (2007) 1653–1669: the S metric (§1), the steady-state loop and
> Reduce (§2.1, Algorithms 1 and 2), the "dp" variant (§2.2), the contribution formulas (§2.3) and the benchmarks
> (§3, Tables 1 and 2).
