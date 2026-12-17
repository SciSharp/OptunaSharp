---
title: "NSGA-III (2014)"
description: "NSGA-II's elitist loop with the crowding distance replaced by niching around structured reference points: a multi-objective algorithm built for many objectives"
---

# NSGA-III (2014)

<p class="os-article-sub">NSGA-II's elitist loop with the crowding distance replaced by niching around structured reference points: a multi-objective algorithm built for many objectives</p>

<p class="os-article-source">Deb and Jain, <a href="https://doi.org/10.1109/TEVC.2013.2281535">An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I</a>, IEEE Transactions on Evolutionary Computation 18(4) (2014): §IV, Algorithms 1–4</p>

<!-- from: examples/methods/nsga-iii/NsgaiiiRuns.cs, examples/methods/nsga-iii/draw_nsga_iii.py; run: dotnet run -c Release examples/methods/nsga-iii/NsgaiiiRuns.cs -- nsga-iii-runs.csv && python -I examples/methods/nsga-iii/draw_nsga_iii.py nsga-iii-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/nsga-iii/nsga-iii-fronts.png" title="Open the full-size picture"><img src="~/images/methods/nsga-iii/nsga-iii-fronts.png" alt="NSGA-III's final populations on DTLZ1 and DTLZ2 with three objectives, with the paper's settings and with Optuna's defaults"></a><figcaption>NSGA-III's final population on DTLZ1 and DTLZ2 with three objectives (seed 0), as in the paper's Figs. 5 and 8: with the paper's settings (green, 92 members for 91 reference points) it lies on the true front in the reference points' regular pattern; with Optuna's defaults (grey rings, 50 members for 10 reference points) it is sparse and uneven (this page's runs, below).</figcaption></figure>

NSGA-III keeps [NSGA-II](nsga-ii.md)'s elitist loop and nondominated sorting, and replaces the crowding distance,
which cannot tell good spread from bad once most of a population is nondominated, with niching around reference
points placed evenly on a normalized hyperplane. Each reference point asks for a solution near its direction, so the
population spreads over the whole front however many objectives there are; the paper solves problems with up to 15.
In OptunaSharp it is `NSGAIIISampler`, Optuna's NSGA-III ported bit for bit. With the paper's settings its best runs
on DTLZ1 and DTLZ2 come close to the paper's, but its median runs end 1.6 to 4 times farther from the front.

## The idea

With four or more objectives almost every member of a random population is nondominated (§II), so NSGA-II's
crowding distance decides nearly everything, and it measures local density, not coverage. NSGA-III (§IV) keeps
$R_t = P_t \cup Q_t$, the fast nondominated sort and the front-by-front filling, and changes how the last front that
does not fit, $F_l$, is cut (Algorithm 1).

**Reference points (§IV-B).** Das and Dennis's method places points on the unit simplex with $p$ divisions per
objective,

$$
H = \binom{M + p - 1}{p},
$$

91 points for $M = 3$ and $p = 12$. For eight objectives and more the paper uses two layers with small $p$
(Table I), and a user may supply preferred points instead. The population size is set to $N \approx H$.

**Normalization (§IV-C, Algorithm 2).** Translate the objectives by the ideal point $z^{\min}$; take, for each axis,
the solution minimizing the achievement scalarizing function
$\mathrm{ASF}(x, w) = \max_i f'_i(x) / w_i$ (with $w$ the axis direction and $10^{-6}$ for the other weights); fit
the hyperplane through these $M$ extreme points; and divide each translated objective by its axis intercept $a_i$,
so the front lies near $\sum_i f^n_i = 1$. Because this is redone every generation, differently scaled objectives
are handled without a parameter.

**Association and niching (§IV-D, IV-E, Algorithms 3 and 4).** Each solution joins the reference point whose line
from the origin is nearest (perpendicular distance). The niche count $\rho_j$ counts the members of
$P_{t+1} \setminus F_l$ joined to point $j$. To fill the $K$ remaining places, repeat: take a reference point with
the smallest $\rho_j$ (ties at random); if $F_l$ has members joined to it, add the nearest one when $\rho_j = 0$, a
random one otherwise, and increment $\rho_j$; if it has none, drop the point for this generation.

**Offspring (§IV-F).** No tournament: parents are picked at random and recombined by SBX with a large distribution
index ($\eta_c = 30$, Table II) and polynomial mutation. A generation costs $O(N^2 \log^{M-2} N)$ or $O(N^2 M)$,
whichever is larger (§IV-G).

On DTLZ1–4 with 3 to 15 objectives (Table III) NSGA-III beat MOEA/D-PBI on some problems and lost on others, and
beat MOEA/D-TCH everywhere; on DTLZ4's biased density only NSGA-III kept a good spread. On differently scaled
problems (§V-C, Tables VII and VIII) MOEA/D failed and NSGA-III kept its quality, and it also handled convex fronts
(§V-D), a few preferred reference points, small populations, nadir-point estimation (§VI) and two engineering
problems (§VII).

## NSGA-III in OptunaSharp

`NSGAIIISampler` is a bit-for-bit port of Optuna's `NSGAIIISampler`, checked against live Optuna
(`NsgaiiiSamplerParityTests`), the hyperplane solve included (OpenBLAS's LAPACK, as NumPy). It shares
`NSGAIISampler`'s offspring generation (binary tournaments on dominance, a crossover with probability 0.9, mutation
with probability $1/n$) and replaces the elite selection with the paper's normalization, association and niching.
The reference points are Das and Dennis's with `dividingParameter` divisions, or the `referencePoints` you pass. The
example runs DTLZ2 with three objectives at the paper's settings and budget:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new NSGAIIISampler(
    populationSize: 92,
    dividingParameter: 12,
    crossover: new SBXCrossover(eta: 30),
    crossoverProb: 1.0,
    mutation: new PolynomialMutation(eta: 20),
    seed: 42);
var study = Optuna.CreateStudy(
    directions: Enumerable.Repeat(StudyDirection.Minimize, 3).ToArray(),
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[12];
    for (int i = 0; i < 12; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = x.Skip(2).Sum(v => (v - 0.5) * (v - 0.5));
    double a = x[0] * Math.PI / 2, b = x[1] * Math.PI / 2;
    return new[]
    {
        (1 + g) * Math.Cos(a) * Math.Cos(b),
        (1 + g) * Math.Cos(a) * Math.Sin(b),
        (1 + g) * Math.Sin(a),
    };
}, nTrials: 92 * 250);
var final = sampler.GetParentPopulation(study, 250);
double gap = final.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Final population: {final.Count} trials");
Console.WriteLine($"Mean distance from the unit sphere: {gap:G3}");
```

<!-- from: examples/methods/nsga-iii/NsgaiiiExample.cs; run: dotnet run -c Release examples/methods/nsga-iii/NsgaiiiExample.cs -->
```text
Final population: 92 trials
Mean distance from the unit sphere: 0.000764
```

DTLZ2's Pareto front is the unit sphere's positive octant, so the final population lies within a thousandth of it.
The constructor also takes `referencePoints`, `mutationProb`, `swappingProb`, `constraintsFunc` and the three
strategies `NSGAIISampler` takes.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Reference points | $p = 12$ for 3 objectives (91), $p = 6$ for 5 (210), two layers from 8 objectives on (Table I) | `dividingParameter: 3` for every number of objectives (10 points for 3, 35 for 5), or `referencePoints` | Optuna's default |
| Population $N$ | the smallest multiple of 4 above $H$: 92, 212, … (Table I) | `populationSize: 50` | the paper's $N \approx H$ is left to you |
| Parent selection | none: random parents (§IV-F) | binary tournaments on dominance | see "Differences" |
| Crossover | SBX, $\eta_c = 30$, probability 1 (Table II) | `UniformCrossover`, `crossoverProb: 0.9` | `SBXCrossover(eta: 30)` with `crossoverProb: 1.0` is the paper's |
| Mutation | polynomial, $\eta_m = 20$, probability $1/n$ (Table II) | a mutated parameter redrawn by the independent sampler, probability $1/n$ | `PolynomialMutation(eta: 20)` is the paper's |
| Normalization, association, niching | Algorithms 2–4 | the same, with the ideal and extreme points from the current population | see "Differences" |

## What our runs show

We reran part of the paper's Table III (DTLZ1 and DTLZ2 with 3 and 5 objectives) and of Table VII (DTLZ1 with
objective $i$ multiplied by $10^i$), at the paper's budgets and, like the paper, over 20 runs (seeds 0 to 19). The
metric is the paper's IGD (Eq. 6): the mean distance from each targeted point, the paper's reference points placed on
the true front, to the nearest nondominated member of the final population. Like Table III, the cells give the best,
median and worst of the 20 runs.

<!-- from: examples/methods/nsga-iii/NsgaiiiRuns.cs; run: dotnet run -c Release examples/methods/nsga-iii/NsgaiiiRuns.cs -->
**IGD**, the paper's budgets, 20 runs: best, median and worst; lower is better

| Case | Generations | The paper (NSGA-III) | NSGAIIISampler, paper settings | NSGAIIISampler, defaults |
|---|---|---|---|---|
| DTLZ1, M = 3 | 400 × 92 | 4.88e−4, 1.31e−3, 4.88e−3 | 3.82e−4, 2.06e−3, 0.0151 | 0.0506, 0.0792, 0.169 |
| DTLZ1, M = 5 | 600 × 212 | 5.12e−4, 9.8e−4, 1.98e−3 | 6.82e−4, 4.07e−3, 0.0508 | 0.0945, 0.1, 0.128 |
| DTLZ2, M = 3 | 250 × 92 | 1.26e−3, 1.36e−3, 2.11e−3 | 1.31e−3, 2.19e−3, 7.55e−3 | 0.102, 0.112, 0.122 |
| DTLZ2, M = 5 | 350 × 212 | 4.25e−3, 4.98e−3, 5.86e−3 | 9.37e−3, 0.0113, 0.0216 | 0.258, 0.265, 0.271 |
| Scaled DTLZ1, M = 3 | 400 × 92 | 3.85e−4, 1.21e−3, 0.011 | 8.02e−4, 2.76e−3, 0.0165 | 0.0534, 0.0867, 0.239 |

<!-- from: examples/methods/nsga-iii/NsgaiiiRuns.cs (the table above); run: dotnet run -c Release examples/methods/nsga-iii/NsgaiiiRuns.cs -->
**Convergence and spread.** Confirmed in the best runs, not in the typical one. With the paper's settings the best of
20 runs matches the paper's best on the three-objective problems (3.82e−4 against 4.88e−4 on DTLZ1, 1.31e−3
against 1.26e−3 on DTLZ2) and comes within 1.3 to 2.2 times of it on the others. The medians are 1.6 to 4 times the
paper's, and the worst runs up to 25 times (DTLZ1 with five objectives: 0.0508 against 1.98e−3). The two places
where the sampler departs from the paper's algorithm, below, are the likely causes; we have not separated them
([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-29).

**Scaled objectives.** Confirmed in part. With objectives scaled by 1, 10 and 100 the normalization still finds the
front, but the median rises from 2.06e−3 to 2.76e−3, where the paper's runs lost nothing (1.31e−3 unscaled, 1.21e−3
scaled, Tables III and VII).

**Optuna's defaults.** Their 50 members aimed at 10 reference points cannot cover the paper's 91 or 210 targets, so
their IGD is 25 to 50 times the paper settings' median; on many-objective problems, set `populationSize` and
`dividingParameter` from the paper's Table I.

## Differences from the paper

- **Parent selection.** The paper picks parents at random and relies on the niching for diversity (§IV-F).
  `NSGAIISampler`'s offspring generation, which NSGA-III reuses, runs binary tournaments on dominance (PA-26).
- **The ideal and extreme points.** §IV-C's text takes the ideal point over every generation so far and keeps the
  extreme points "ever found from the start of the simulation"; its Algorithm 2 takes both from the current
  population, and so does Optuna's (and so OptunaSharp's) code. When the extreme points do not span a hyperplane, the
  current population's maxima serve as the intercepts (PA-27).
- **The defaults.** Optuna's defaults (50 members, `dividingParameter: 3` for any number of objectives, uniform
  crossover) replace Table I and Table II's settings; there is no built-in two-layer set of reference points, but
  `referencePoints` accepts one (PA-28).
- **Infinite values** are clipped to three times the population's range beyond its extremes before the
  normalization.

## Relationship to the lineage

- **To [NSGA-II](nsga-ii.md):** the same loop; the crowding distance becomes niching around reference points.
- **To [AGE-MOEA](age-moea.md) and [AGE-MOEA-2](age-moea-2.md):** they keep NSGA-III's normalization and replace
  the reference points with a survival score fitted to the front's estimated geometry.
- **To [NSGA-III-CPT](../our-methods/nsga-iii-cpt.md):** an OptunaSharp sampler built on this one's selection,
  for search spaces with conditional parameters.

## See also

[NSGA-II (2002)](nsga-ii.md) · [AGE-MOEA (2019)](age-moea.md) · [AGE-MOEA-2 (2022)](age-moea-2.md) ·
[SMS-EMOA (2007)](sms-emoa.md) · [Samplers](../samplers.md) · [Multi-objective optimization](../multi-objective.md) ·
the [API reference](../../api/index.md)

> Based on Kalyanmoy Deb and Himanshu Jain, “[An Evolutionary Many-Objective Optimization Algorithm Using
> Reference-Point-Based Nondominated Sorting Approach, Part I: Solving Problems With Box
> Constraints](https://doi.org/10.1109/TEVC.2013.2281535)”, IEEE Transactions on Evolutionary Computation 18(4)
> (2014) 577–601: the reference points, normalization, association and niching (§IV, Algorithms 1–4), the
> parameters (Tables I and II) and the experiments (§V–VII, Tables III and VII).
