---
title: "NSGA-II (2002)"
description: "Fast nondominated sorting, a crowding distance and an elitist parents-plus-offspring loop: the multi-objective genetic algorithm most later ones build on"
---

# NSGA-II (2002)

<p class="os-article-sub">Fast nondominated sorting, a crowding distance and an elitist parents-plus-offspring loop: the multi-objective genetic algorithm most later ones build on</p>

<p class="os-article-source">Deb et al., <a href="https://doi.org/10.1109/4235.996017">A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II</a>, IEEE Transactions on Evolutionary Computation 6(2) (2002): §III</p>

<!-- from: examples/methods/nsga-ii/NsgaiiRuns.cs, examples/methods/nsga-ii/draw_nsga_ii.py; run: dotnet run -c Release examples/methods/nsga-ii/NsgaiiRuns.cs -- nsga-ii-runs.csv && python -I examples/methods/nsga-ii/draw_nsga_ii.py nsga-ii-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/nsga-ii/nsga-ii-fronts.png" title="Open the full-size picture"><img src="~/images/methods/nsga-ii/nsga-ii-fronts.png" alt="NSGA-II's final populations on ZDT1, ZDT3 and ZDT6 with the paper's settings and with Optuna's defaults"></a><figcaption>The population NSGA-II ends with after 25,000 evaluations on three problems of the paper's Table I (seed 0): with the paper's settings (blue) it lies on the true front, ZDT3's five pieces included; with Optuna's defaults (grey rings) it is coarser, and on ZDT6 it has not reached the front (this page's runs, below).</figcaption></figure>

NSGA-II is the elitist multi-objective genetic algorithm that most later ones build on, including
[NSGA-III](nsga-iii.md), [AGE-MOEA](age-moea.md), [AGE-MOEA-2](age-moea-2.md) and [SMS-EMOA](sms-emoa.md). It ranks
a population by Pareto dominance, prefers the less crowded of equally ranked solutions, and keeps the best of parents
and offspring together, with no parameter for diversity. In OptunaSharp it is `NSGAIISampler`, Optuna's NSGA-II
ported bit for bit. With the paper's settings it reproduces the paper's claims with room to spare; with Optuna's
defaults, which also serve categorical spaces, it converges far less closely on the paper's continuous problems.

## The idea

The paper fixes three faults of the original NSGA (§I): an $O(MN^3)$ sort ($M$ objectives, $N$ solutions), no
elitism, and a sharing parameter $\sigma_{share}$ that had to be tuned.

**Fast nondominated sort (§III-A).** For every solution $p$, count the solutions that dominate it, $n_p$, and list the
solutions it dominates, $S_p$. The first front holds the $p$ with $n_p = 0$. Visiting each member of the current front
and decrementing $n_q$ for every $q$ in its $S_p$ releases the next front, the $q$ whose count reaches 0. The sort
costs $O(MN^2)$ comparisons and $O(N^2)$ memory.

**Crowding distance (§III-B).** Within a front, sort by each objective $m$ in turn; the two boundary solutions get an
infinite distance, and every other solution $i$ adds the normalized gap between its neighbours,

$$
d_i \mathrel{+}= \frac{f_m^{(i+1)} - f_m^{(i-1)}}{f_m^{\max} - f_m^{\min}},
$$

the average side length of the cuboid whose corners are $i$'s nearest neighbours, so a larger distance means a less
crowded solution. The crowded-comparison operator prefers the lower front rank and, within a front, the larger
distance:

$$
i \prec_n j \iff i_{rank} < j_{rank} \ \text{ or } \ \left( i_{rank} = j_{rank} \ \text{ and } \ i_{distance} > j_{distance} \right)
$$

**The elitist loop (§III-C).** Merge the parents and their offspring, $R_t = P_t \cup Q_t$ (size $2N$), sort $R_t$
into fronts, and fill $P_{t+1}$ front by front. The front that does not fit is sorted by $\prec_n$, and its first
members fill the remaining places. $Q_{t+1}$ comes from binary tournaments on $\prec_n$, crossover and mutation: for
real variables, simulated binary crossover (SBX) and polynomial mutation. One generation costs $O(MN^2)$.

**Constraints (§VI).** A solution constrained-dominates another if it is feasible and the other is not, if both are
infeasible and its total constraint violation is smaller, or if both are feasible and it dominates. Every feasible
solution then outranks every infeasible one, without a penalty parameter.

On nine test problems (§IV, Tables II and III), NSGA-II spread its solutions better than PAES and SPEA on all of
them and converged closer on all but ZDT3 and ZDT6, where PAES converged closer. On a problem with rotated,
interacting variables (§V) it came closest of the three, though all three struggled. Its constraint handling beat Ray,
Tai and Seow's method on four constrained problems (§VI-C).

## NSGA-II in OptunaSharp

`NSGAIISampler` is a bit-for-bit port of Optuna's `NSGAIISampler`, checked against live Optuna
(`NsgaiiSamplerParityTests`). Each trial is one child: two parents from binary tournaments, a crossover with
probability 0.9 (otherwise a copy of a random parent), then each parameter mutated with probability $1/n$.
Categorical parameters cross over uniformly; numerical ones go through the chosen crossover. The survival step is the
paper's: fronts, then the crowding distance on the front that does not fit. The generation of every trial and the
selected parents are kept in the study's attributes, so a study resumes from its storage. Constraints come from
`constraintsFunc` and follow the paper's constrained-domination. The crossovers are `UniformCrossover` (the default),
`BLXAlphaCrossover`, `SBXCrossover`, `VSBXCrossover`, `SPXCrossover` and `UNDXCrossover`; the mutation is
`PolynomialMutation`, or, by default, a redraw by the independent sampler. The example below runs the paper's
real-coded settings on ZDT1, the paper's budget of 25,000 evaluations:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;
using OptunaSharp.Visualization;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new NSGAIISampler(
    populationSize: 100,
    crossover: new SBXCrossover(eta: 20),
    mutation: new PolynomialMutation(eta: 20),
    seed: 42);
var study = Optuna.CreateStudy(
    directions: new[] { StudyDirection.Minimize, StudyDirection.Minimize },
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[30];
    for (int i = 0; i < 30; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = 1 + 9 * x.Skip(1).Sum() / 29;
    return new[] { x[0], g * (1 - Math.Sqrt(x[0] / g)) };
}, nTrials: 25000);
var history = HypervolumeHistory.GetInfo(study, new[] { 1.0, 1.0 });
Console.WriteLine($"Pareto-optimal trials: {study.BestTrials.Count}");
Console.WriteLine($"Hypervolume: {history.Values[^1]:F4} (the true front: 0.6667)");
```

<!-- from: examples/methods/nsga-ii/NsgaiiExample.cs; run: dotnet run -c Release examples/methods/nsga-ii/NsgaiiExample.cs -->
```text
Pareto-optimal trials: 1161
Hypervolume: 0.6645 (the true front: 0.6667)
```

The constructor also takes `mutationProb` (`null`: $1/n$), `crossoverProb`, `swappingProb` (for uniform crossover and
categorical parameters), `constraintsFunc`, and the three strategies a subclass may replace: elite selection, child
generation and the after-trial hook.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Population $N$ | 100 (§IV-A) | `populationSize: 50` | Optuna's default |
| Budget | 250 generations, 25,000 evaluations (§IV-A) | the study's `nTrials` | |
| Crossover | SBX with $\eta_c = 20$, probability 0.9 (real-coded, §IV-A) | `UniformCrossover` (`swappingProb: 0.5`), `crossoverProb: 0.9` | `SBXCrossover(eta: 20)` is the paper's |
| Mutation | polynomial with $\eta_m = 20$, probability $1/n$ | each parameter redrawn by the independent sampler with probability $1/n$ (`mutationProb: null`) | `PolynomialMutation(eta: 20)` is the paper's |
| Parent selection | binary tournament on $\prec_n$ | binary tournament on dominance alone | see "Differences" |
| Survival | fronts, crowding distance on the last | the same | |
| Constraints | constrained-domination (§VI-A) | `constraintsFunc`, the same rule | |

## What our runs show

The paper measures convergence with $\Upsilon$, the mean distance from each member of the final population to the
nearest of 500 points spread over the true Pareto front, and spread with
$\Delta = \frac{d_f + d_l + \sum_i |d_i - \bar d|}{d_f + d_l + (N - 1)\bar d}$, over the final nondominated set sorted
by $f_1$, where $d_i$ are the gaps between neighbours, $\bar d$ their mean, and $d_f, d_l$ the distances from the
front's two extreme points to the set's ends (§IV-B). We reran its Tables II and III: the five ZDT problems of Table
I, 25,000 evaluations, ten runs (seeds 0 to 9), measured on the population after the last elite selection, as the
paper does. Like the paper, the tables give the mean and, in parentheses, the variance over the ten runs.

<!-- from: examples/methods/nsga-ii/NsgaiiRuns.cs; run: dotnet run -c Release examples/methods/nsga-ii/NsgaiiRuns.cs -->
**Convergence metric Υ**, 25,000 evaluations, 10 runs: mean (variance); lower is better

| Run | ZDT1 | ZDT2 | ZDT3 | ZDT4 | ZDT6 |
|---|---|---|---|---|---|
| The paper (real-coded) | 0.0335 (4.75e−3) | 0.0724 (0.0317) | 0.115 (7.94e−3) | 0.513 (0.118) | 0.297 (0.0131) |
| NSGAIISampler, paper settings | 1.67e−3 (1.7e−8) | 1.28e−3 (2.21e−8) | 1.47e−3 (1.62e−8) | 2.67e−3 (9.86e−7) | 0.0189 (6.55e−8) |
| NSGAIISampler, paper settings, ηm = 10 | — | — | — | 7.29e−3 (1.29e−5) | — |
| NSGAIISampler, defaults | 0.0197 (1.07e−5) | 0.0363 (3.22e−5) | 6.99e−3 (9.92e−7) | 0.196 (9.76e−3) | 1.57 (0.0152) |
| NSGAIISampler, defaults, population 100 | 0.0315 (2.5e−5) | 0.0581 (6.2e−5) | 9.67e−3 (1.71e−6) | 0.215 (6.97e−3) | 1.65 (0.0195) |

**Diversity metric Δ**, 25,000 evaluations, 10 runs: mean (variance); lower is better

| Run | ZDT1 | ZDT2 | ZDT3 | ZDT4 | ZDT6 |
|---|---|---|---|---|---|
| The paper (real-coded) | 0.39 (1.88e−3) | 0.431 (4.72e−3) | 0.739 (0.0197) | 0.703 (0.0646) | 0.668 (9.92e−3) |
| NSGAIISampler, paper settings | 0.372 (1.28e−3) | 0.369 (3.54e−4) | 0.563 (1.24e−3) | 0.405 (7.98e−4) | 0.344 (6.93e−4) |
| NSGAIISampler, paper settings, ηm = 10 | — | — | — | 0.382 (1.13e−3) | — |
| NSGAIISampler, defaults | 0.739 (4.21e−3) | 0.784 (6.52e−3) | 0.762 (3.33e−3) | 0.886 (1.95e−3) | 1.04 (2e−3) |
| NSGAIISampler, defaults, population 100 | 0.613 (2.49e−3) | 0.795 (4.49e−3) | 0.94 (3.1e−3) | 0.938 (8.19e−3) | 1.06 (4.73e−4) |

<!-- from: examples/methods/nsga-ii/NsgaiiRuns.cs (the two tables above); run: dotnet run -c Release examples/methods/nsga-ii/NsgaiiRuns.cs -->
**Convergence and spread.** Confirmed, by a wider margin than the paper reports. With the paper's settings
`NSGAIISampler` ends 10 to 200 times closer to the true front than Table II's NSGA-II ($\Upsilon$ between 1.28e−3 and
0.0189, against 0.0335 to 0.513), with a tenth of a percent of its variance, and spreads at least as evenly
($\Delta$ 0.344 to 0.563, against 0.39 to 0.739). The paper's text does not let us tell why its 2002 runs ended
farther away; its operators are specified in its reference [6].

**A smaller mutation index on ZDT4.** Not reproduced. §IV-D reports that $\eta_m = 10$ frees NSGA-II from ZDT4's
local fronts ($\Upsilon$ 0.0295 instead of 0.513). Here $\eta_m = 20$ already reaches the global front (2.67e−3), and
$\eta_m = 10$ ends slightly farther from it (7.29e−3).

**Optuna's defaults.** On these continuous problems they converge 5 to 80 times less closely than the paper's
settings and spread worse; on ZDT6 they do not reach the front at all ($\Upsilon$ = 1.57). Giving them the paper's
population of 100 does not help (fewer generations within the same budget), so the difference is the operators:
uniform crossover only recombines the parents' coordinates, and a mutation that redraws a coordinate at random cannot
refine one. For a continuous problem pass `SBXCrossover` and `PolynomialMutation`.

## Differences from the paper

- **The defaults.** `NSGAIISampler` keeps Optuna's defaults (population 50, uniform crossover, mutation by redrawing),
  chosen to serve every kind of parameter; the paper's real-coded settings are one constructor call away (above;
  [paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-18).
- **Parent selection.** The paper's tournament compares rank, then crowding distance. Optuna's (and so OptunaSharp's)
  compares dominance alone: it returns the first candidate only if it dominates the second, and the second otherwise,
  including when neither dominates; Optuna's code marks the missing crowding distance as a to-do. When no crossover
  happens, the child copies a uniformly random parent instead of a tournament winner (PA-17).
- **One child per trial.** A crossover yields one child, the trial; the paper's SBX yields two per pair.
- **Out-of-bounds children.** When a crossover's child leaves the search space, the parents are drawn again and the
  crossover is redone, as in Optuna.
- **Mixed spaces.** Integer and stepped parameters are snapped to their grids, and categorical parameters take part
  through uniform crossover; the paper's real-coded NSGA-II has only real variables (its binary-coded version handles
  discrete ones).

## Relationship to the lineage

- **To NSGA:** NSGA-II replaces NSGA's $O(MN^3)$ sort and its sharing parameter with the fast sort and the crowding
  distance, and adds elitism.
- **To [NSGA-III](nsga-iii.md):** the same loop, with the crowding distance replaced by niching around reference
  points, for many objectives.
- **To [AGE-MOEA](age-moea.md) and [AGE-MOEA-2](age-moea-2.md):** the same loop, with a survival score that adapts to
  the estimated shape of the front.
- **To [SMS-EMOA](sms-emoa.md):** the same nondominated sorting, with the last front trimmed by hypervolume
  contribution, one offspring at a time.

## See also

[NSGA-III (2014)](nsga-iii.md) · [AGE-MOEA (2019)](age-moea.md) · [AGE-MOEA-2 (2022)](age-moea-2.md) ·
[SMS-EMOA (2007)](sms-emoa.md) · [Samplers](../samplers.md) · [Multi-objective optimization](../multi-objective.md) ·
the [API reference](../../api/index.md)

> Based on Kalyanmoy Deb, Amrit Pratap, Sameer Agarwal and T. Meyarivan,
> “[A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II](https://doi.org/10.1109/4235.996017)”, IEEE
> Transactions on Evolutionary Computation 6(2) (2002) 182–197: the fast nondominated sort, the crowding distance
> and the main loop (§III), the experiments and their parameters (§IV, Tables I–IV), rotated problems (§V) and the
> constrained-domination principle (§VI).
