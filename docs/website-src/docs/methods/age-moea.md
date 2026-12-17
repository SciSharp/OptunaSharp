---
title: "AGE-MOEA (2019)"
description: "NSGA-II's elitist loop with the crowding distance replaced by a survival score measured in the Lp norm that fits the first front's estimated curvature"
---

# AGE-MOEA (2019)

<p class="os-article-sub">NSGA-II's elitist loop with the crowding distance replaced by a survival score measured in the Lp norm that fits the first front's estimated curvature</p>

<p class="os-article-source">Annibale Panichella, <a href="https://doi.org/10.1145/3321707.3321839">An Adaptive Evolutionary Algorithm based on Non-Euclidean Geometry for Many-objective Optimization</a>, GECCO 2019: §3, Algorithms 1–2, Eqs. 3–11</p>

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs, examples/methods/age-moea/draw_age_moea.py; run: dotnet run -c Release examples/methods/age-moea/AgeMoeaRuns.cs -- age-moea-runs.csv && python -I examples/methods/age-moea/draw_age_moea.py age-moea-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/age-moea/age-moea-fronts.png" title="Open the full-size picture"><img src="~/images/methods/age-moea/age-moea-fronts.png" alt="AGE-MOEA's and NSGA-III's final populations on MaF1, MaF2 and MaF3 with three objectives"></a><figcaption>AGE-MOEA as the paper defines it (blue: its survival with the original SBX, run in this page's code) and OptunaSharp's NSGAIIISampler (grey rings) on MaF1 (an inverted linear front), MaF2 (concave) and MaF3 (convex) with three objectives, 300 generations of 91, each the median of its runs that reached the true front; the titles give the exponent p that AGE-MOEA estimated in its last generation (this page's runs, below).</figcaption></figure>

AGE-MOEA keeps [NSGA-II](nsga-ii.md)'s elitist loop and replaces the crowding distance with a survival score fitted to
the shape of the front. Every generation it estimates the exponent $p$ of the $L_p$ norm whose unit surface passes
through the first front (below 1 for a convex front, 1 for a flat one, above 1 for a concave one), and scores each
member by its distance to its nearest neighbours over its distance to the ideal point, both in that norm. It needs no
reference points, so the population size is free. In OptunaSharp the survival is the internal base of
[AGE-MOEA-2](age-moea-2.md), a bit-for-bit port of pymoo's; a study runs AGE-MOEA itself only through the pymoo bridge,
and its successor natively. Our runs reproduce the paper's results with the paper's algorithm, and find pymoo's
survival, so OptunaSharp's, departing from the paper in two places and doing worse for it.

## The idea

With four or more objectives most of a population is nondominated, and the methods that keep it spread assume a
geometry: NSGA-III's and AR-MOEA's reference points lie on a flat hyperplane, GrEA's grid cells are all one size
(§1). On a convex front, reference points on a hyperplane meet the front mostly near its middle. AGE-MOEA keeps
[NSGA-II](nsga-ii.md)'s framework and estimates the geometry instead, every generation (Algorithm 1).

**$L_p$ norms (§2.1).** The points at distance 1 from the origin in the norm

$$
\|v\|_p = \Big(\sum_{i=1}^{M} v_i^{\,p}\Big)^{1/p} \qquad \text{(Eq. 3)}
$$

form a flat simplex for $p = 1$, a sphere for $p = 2$ (a concave front, seen from the ideal point), and a surface
bulging toward the origin, a convex front, for $p < 1$. Fitting the front means finding the $p$ whose unit surface
passes through it.

**Normalization (§3.2, Eq. 4).** As in [NSGA-III](nsga-iii.md), the first front $F_1$ is translated by its ideal
point and divided by the intercepts $a_i$ of the hyperplane through its extreme points,

$$
f^n_i(S) = \frac{f_i(S) - z^{\min}_i}{a_i},
$$

with each objective's range instead when that hyperplane cannot be found; the later fronts reuse $z^{\min}$ and
$a$. Every extreme point then lies at distance 1 from the origin, whatever $p$ is.

**The geometry (§3.3).** Fitting $p$ to every point of $F_1$ is a system of nonlinear equations (Eq. 5) that the
paper finds too costly to solve every generation, so it fits one point: the central point $C$, the member of $F_1$
nearest the diagonal from the ideal point to $(1, \dots, 1)$ (Eq. 6). A central point on the diagonal would give
$p = -\log M / \log C_1$ (Eq. 7); for one off it, the paper uses

$$
p = \frac{\log M}{\log M - \log \sum_{i=1}^{M} C_i} \qquad \text{(Eq. 8)},
$$

which costs $O(M \times N)$.

**The survival score (§3.4, Eqs. 9–11, Algorithm 2).** A member's proximity is its distance to the ideal point,
$\|f^n(S)\|_p$ (Eq. 9), 1 on the fitted surface; its diversity is its distance to the nearest other member (Eq. 10);
and

$$
\mathrm{score}(S) = \frac{\mathrm{diversity}(S, F_1)}{\mathrm{proximity}(S)} \qquad \text{(Eq. 11)}.
$$

Algorithm 2 computes it greedily. The extreme points score $+\infty$ and form the scored set $\Omega$; then each
remaining member's diversity is the sum of its two smallest $L_p$ distances to $\Omega$, the member with the largest
diversity / proximity joins $\Omega$ with that value as its score, and the rest are scored again. A later front
scores $1 / \mathrm{proximity}$ (lines 19–21). The first front costs $O(M N^2) + O(N^3)$.

**Selection (§3.1, Algorithm 1).** Fronts join the next population whole while they fit, and the front that does not
fit is cut by descending score. Parents come from binary tournaments on rank, then score; offspring from SBX and
polynomial mutation.

On the 15 MaF problems of the CEC 2017 suite with 3, 5 and 10 objectives, 50 runs each (§4, Table 1's settings),
AGE-MOEA's IGD was significantly lower than NSGA-III's on 13, 14 and 15 of the 15 problems, and lower than MOEA/D's,
GrEA's, θ-DEA's and AR-MOEA's on 10 to 14 (Tables 2 and 3). On the convex MaF3 the reference-point methods put most
of their solutions in the middle of the front, where AGE-MOEA covers it to the corners (Fig. 2).

## AGE-MOEA in OptunaSharp

OptunaSharp has no AGE-MOEA sampler. The 2019 survival is `AgeMoeaSurvival`, an internal port of pymoo 0.6.1.3's
`AGEMOEASurvival`, whose code follows the author's own in PlatEMO; [AGE-MOEA-2](age-moea-2.md)'s survival derives
from it and replaces Eq. 8 and the distances, and the internal `AgeMoea2Optimizer` runs pymoo's generational loop with
either. Whole runs with the 2019 survival match pymoo's `AGEMOEA` bit for bit:

<!-- from: examples/methods/age-moea/age_moea_pymoo_reference.py, examples/methods/age-moea/AgeMoeaPymooCheck.cs; run: python -I examples/methods/age-moea/age_moea_pymoo_reference.py age-moea-pymoo.json && dotnet run -c Release examples/methods/age-moea/AgeMoeaPymooCheck.cs -- age-moea-pymoo.json -->
```text
seed 0, M = 2, n = 6, population 20: 30 of 30 generations bit-identical
seed 1, M = 3, n = 6, population 24: 30 of 30 generations bit-identical
seed 2, M = 3, n = 10, population 40: 40 of 40 generations bit-identical
AGE-MOEA matches pymoo's AGEMOEA
```

The repository's own tests check the 2019 survival score against a pymoo fixture
(`AgeMoea2OperatorParityTests.SurvivalScore_Age1_IsBitExact`) and AGE-MOEA-2's whole runs against live pymoo
(`AgeMoea2ParityTests`); the check above, on the parity suite's box problem, is kept with this page.

A study reaches AGE-MOEA through the pymoo bridge: `PymooSampler(PymooAlgorithm.AgeMoea)`, from
`OptunaSharp.Interop.Pymoo`, runs pymoo's `AGEMOEA` in-process, so it needs a Python with
[pymoo](https://pymoo.org) (whose AGE-MOEA imports numba). The example runs DTLZ2 with three objectives and Table 1's
population of 91 for 10 generations:

```csharp
using OptunaSharp;
using OptunaSharp.Interop.Pymoo;
using OptunaSharp.Logging;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new PymooSampler(
    PymooAlgorithm.AgeMoea, populationSize: 91, seed: 0);
var study = Optuna.CreateStudy(
    directions: Enumerable.Repeat(StudyDirection.Minimize, 3).ToArray(),
    sampler: sampler);
study.Optimize(t =>
{
    var x = new double[12];
    for (int i = 0; i < 12; i++) x[i] = t.SuggestFloat($"x{i}", 0, 1);
    double g = x.Skip(2).Sum(v => (v - 0.5) * (v - 0.5));
    double a = x[0] * Math.PI / 2, b = x[1] * Math.PI / 2;
    return new[] { (1 + g) * Math.Cos(a) * Math.Cos(b),
                   (1 + g) * Math.Cos(a) * Math.Sin(b),
                   (1 + g) * Math.Sin(a) };
}, nTrials: 91 * 10);
var front = study.BestTrials;
double gap = front.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Pareto-optimal trials: {front.Count}");
Console.WriteLine($"mean distance from the unit sphere: {gap:F4}");
```

<!-- from: examples/methods/age-moea/AgeMoeaExample.cs; run: dotnet run -c Release examples/methods/age-moea/AgeMoeaExample.cs -->
```text
Pareto-optimal trials: 82
mean distance from the unit sphere: 0.1911
```

DTLZ2's Pareto front is the unit sphere's positive octant; after 10 generations the front's trials are still about
0.19 outside it. The bridge keeps nothing between trials: on each one it rebuilds pymoo and replays every finished
generation, so each generation takes longer than the one before. The same study for 20 generations, timed:

<!-- from: examples/methods/age-moea/AgeMoeaBridgeCost.cs; run: dotnet run -c Release examples/methods/age-moea/AgeMoeaBridgeCost.cs -->
```text
seconds per generation of 91 trials:
 1:   0.0   2:   1.0   3:   1.2   4:   1.7   5:   2.4
 6:   3.0   7:   3.7   8:   4.4   9:   4.9  10:   6.2
11:   6.3  12:   7.7  13:   8.6  14:  10.6  15:  11.9
16:  13.4  17:  14.5  18:  16.0  19:  15.8  20:  18.6
20 generations: 152 s
```

The seconds depend on the machine; the growth does not: generation 20 takes about 19 times as long as generation 2,
so a study's time grows with the square of its generations, and at this rate Table 1's 300 generations would take
about half a day. For more than a few dozen generations, use [AGE-MOEA-2](age-moea-2.md)'s native `AgeMoea2Sampler`:
AGE-MOEA-2's survival in Optuna's own generational loop (paper audit PA-36).

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp (`PymooSampler`, pymoo's `AGEMOEA`) | Note |
|---|---|---|---|
| Population $N$ | 91 for 3 objectives, 210 for 5, 275 for 10, to match the reference-point baselines; AGE-MOEA itself takes any size (§4.1, Table 1) | `populationSize: 50` | pymoo's own default is 100 |
| Budget | 300 generations (Table 1) | the study's `nTrials` | |
| Crossover | the original SBX, $\eta_c = 30$, probability 1 (Table 1), which PlatEMO clips to the box | pymoo's bounded SBX: $\eta_c = 15$, probability 0.9 | `PymooAlgorithmOptions { CrossoverEta = 30, CrossoverProbability = 1.0 }` gives Table 1's numbers, not the original operator (see "Differences") |
| Mutation | polynomial, $\eta_m = 20$, each variable with probability $1/n$ (Table 1) | pymoo's PM: $\eta_m = 20$; 90% of the offspring mutated, each variable with probability $1/n$ | `MutationProbability = 1.0` mutates every offspring, as the paper; the option is the per-offspring chance, not a per-variable one |
| Parent selection | binary tournament: rank, then score (§3.1) | the same | |
| Duplicate offspring | not mentioned | removed (`EliminateDuplicates = true`) | pymoo's default |
| The exponent $p$ | Eq. 8, unbounded (the paper argues its denominator is positive) | Eq. 8, with NaN or $p \le 0.1$ set to 1 and $p > 20$ to 20 | pymoo's guards; PlatEMO has the first only |

## What our runs show

We reran part of the paper's Table 3: MaF1 (an inverted linear front), MaF2 (concave) and MaF3 (convex, with a
multimodal distance function) from the CEC 2017 suite, with 3 and 5 objectives and $n = M + 9$ variables, Table 1's
populations (91 and 210) and operators (SBX with $\eta_c = 30$ always applied, polynomial mutation with $\eta_m = 20$
and probability $1/n$), 300 generations, and like the paper 50 runs (seeds 0 to 49). The metric is the paper's IGD
against the reference fronts of [PlatEMO](https://github.com/BIMK/PlatEMO), the paper's platform: the mean distance
from each of up to 10,000 points on the true front to the nearest nondominated member of the final population.

AGE-MOEA runs OptunaSharp's 2019 survival in pymoo's generational loop (the program checks its copy against
`AgeMoea2Optimizer` bit for bit first): as shipped, and with the two corrections of "Differences" below, alone and
together ("as the paper", which is also what PlatEMO does). A last AGE-MOEA way runs the paper's survival in
PlatEMO's loop with PlatEMO's operator, the original SBX clipped to the box, for the same number of evaluations.
NSGA-III is `NSGAIIISampler` with the same population, operators and budget and Das and Dennis's reference points (91
and 210). Like Table 3, the tables give the mean and standard deviation of the 50 runs and mark a column ↑ (better),
↓ (worse) or ≈ against AGE-MOEA as shipped by the rank-sum test at α = 0.05.

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs; run: dotnet run -c Release examples/methods/age-moea/AgeMoeaRuns.cs -- age-moea-runs.csv (about 22 minutes; add --from-csv before the CSV to reprint the tables from an earlier run) -->
**AGE-MOEA's IGD**, mean (standard deviation) of 50 runs, 300 generations; lower is better.
↑ / ↓: better / worse than AGE-MOEA as shipped by the rank-sum test (α = 0.05), ≈: no significant difference

| Case | The paper | AGE-MOEA | As the paper | As the paper, PlatEMO's operator |
|---|---|---|---|---|
| MaF1, M = 3 | 0.0431 (4.25e−4) | 0.0436 (4.52e−4) | 0.043 (3.84e−4) ↑ | 0.0431 (4.39e−4) ↑ |
| MaF2, M = 3 | 0.031 (6.56e−4) | 0.0368 (1.52e−3) | 0.0309 (6.8e−4) ↑ | 0.0312 (6.24e−4) ↑ |
| MaF3, M = 3 | 0.515 (1.41) | 6.16 (10.9) | 2.75 (3.84) ≈ | 0.233 (0.557) ↑ |
| MaF1, M = 5 | 0.11 (1.61e−3) | 0.116 (1.78e−3) | 0.108 (1.42e−3) ↑ | 0.11 (1.26e−3) ↑ |
| MaF2, M = 5 | 0.093 (1.1e−3) | 0.11 (1.81e−3) | 0.0929 (1.19e−3) ↑ | 0.0938 (1.23e−3) ↑ |
| MaF3, M = 5 | 0.0546 (8.97e−4) | 96.2 (83.2) | 11.3 (8.83) ↑ | 0.0607 (2.55e−3) ↑ |

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs; run: as above -->
**NSGA-III's IGD**, mean (standard deviation), and how it compares with AGE-MOEA as shipped and as the paper
(both in pymoo's loop with a bounded SBX, as NSGAIIISampler's)

| Case | The paper | NSGA-III | Against AGE-MOEA | Against AGE-MOEA as the paper |
|---|---|---|---|---|
| MaF1, M = 3 | 0.062 (2.14e−3) | 0.0603 (1.49e−3) | ↓ | ↓ |
| MaF2, M = 3 | 0.0362 (8.14e−4) | 0.0351 (6.99e−4) | ↑ | ↓ |
| MaF3, M = 3 | 2.38 (3.59) | 2.09 (2.91) | ↑ | ≈ |
| MaF1, M = 5 | 0.184 (9.92e−3) | 0.16 (8.9e−3) | ↓ | ↓ |
| MaF2, M = 5 | 0.113 (3.08e−3) | 0.108 (2.93e−3) | ↑ | ↓ |
| MaF3, M = 5 | 1.37 (2.89) | 10 (14.9) | ↑ | ↑ |

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs; run: as above -->
**Medians** of the survival's variants (pymoo's loop and operators), with AGE-MOEA's exponent p in its last
generation (Eq. 8) and its generations, of 300, whose survival cut a front after the first (medians too)

| Case | AGE-MOEA | Cut front scored | Own proximity | As the paper | p | Cut after the first front |
|---|---|---|---|---|---|---|
| MaF1, M = 3 | 0.0436 | 0.0436 | 0.0431 | 0.043 | 1 | 9 |
| MaF2, M = 3 | 0.0369 | 0.0369 | 0.0308 | 0.0308 | 1.19 | 1 |
| MaF3, M = 3 | 2.59 | 0.33 | 0.573 | 0.937 | 0.651 | 275 |
| MaF1, M = 5 | 0.116 | 0.116 | 0.108 | 0.108 | 1 | 8 |
| MaF2, M = 5 | 0.11 | 0.11 | 0.0925 | 0.0927 | 1.1 | 1 |
| MaF3, M = 5 | 77.6 | 67.5 | 9.45 | 9.65 | 0.496 | 7 |

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs; run: as above -->
**MaF3: runs that reached the true front** (IGD below 1), of 50, and the median IGD of those runs: how
well a population that got there covers the front

| Case | AGE-MOEA | As the paper | As the paper, PlatEMO's operator | NSGA-III |
|---|---|---|---|---|
| MaF3, M = 3 | 23 (0.17) | 25 (0.105) | 46 (0.0482) | 24 (0.13) |
| MaF3, M = 5 | 0 | 6 (0.627) | 50 (0.0606) | 20 (0.221) |

An IGD below 1 separates the runs that reached MaF3's true front from those held on a local one: the nearest local
front has $g = 1$, which multiplies the objectives by up to 16.

<!-- from: examples/methods/age-moea/AgeMoeaRuns.cs (the tables above); run: as above -->
**The paper's results (Table 3).** Confirmed with the paper's algorithm, not with OptunaSharp's survival as shipped.
With the paper's survival in PlatEMO's loop and operator, the means land within 1% of Table 3's on MaF1 and MaF2
(0.0431 against 0.0431, 0.0312 against 0.031, 0.11 against 0.11, 0.0938 against 0.093), and 46 and 50 of the 50 runs
reach MaF3's front, for means of 0.233 and 0.0607 against the paper's 0.515 and 0.0546. The survival as shipped,
pymoo's, is 1 to 5% worse on MaF1 and 18 to 19% worse on MaF2 (0.0368 against 0.031, 0.11 against 0.093); in pymoo's
loop with its bounded SBX, 23 of 50 runs reach MaF3's front with three objectives and none with five.

**Against NSGA-III (Tables 2 and 3).** Confirmed in part. With a bounded SBX on both sides, AGE-MOEA as the paper beats
NSGA-III on MaF1 and MaF2 with three and five objectives; on MaF3 it ties with three objectives and loses with five,
where 6 of its 50 runs reach the front against NSGA-III's 20. AGE-MOEA as shipped beats NSGA-III on MaF1 only, and
loses on MaF2 (0.0368 against 0.0351 with three objectives). Our NSGA-III is within 13% of the paper's NSGA-III, or
better, in five of the six cases; on MaF3 with five objectives it averages 10 against the paper's 1.37.

**The geometry estimate (Eq. 8).** Confirmed: in the last generation the exponent is 1 on the flat MaF1, 1.1 to 1.2 on
the concave MaF2 and 0.5 to 0.65 on the convex MaF3, the front's curvature as §2.1 describes it.

**pymoo's two departures (paper audit PA-32, PA-33).** The proximity correction alone brings MaF2's median from 0.0369
to 0.0308 with three objectives and from 0.11 to 0.0925 with five, the paper's values. The cut-front correction
changes nothing on MaF1 and MaF2, where the cut front is a later one in only 1 to 9 of 300 generations; on MaF3 with
three objectives it is a later one in 275 of 300, and scoring it moves the median from 2.59 to 0.33. MaF3's medians
fall between runs that reach the front and runs that do not, so they move in large steps; the counts of the last
table are the steadier measure.

**The crossover (PA-40).** With the paper's survival on both sides, PlatEMO's operator reaches MaF3's front in 46 and
50 of 50 runs where pymoo's bounded SBX reaches it in 25 and 6, and the runs that get there cover the front better
(median IGD 0.0482 against 0.105 with three objectives; the picture above shows one). We have not separated which part
of PlatEMO's way does it: the original SBX with its clipping, the tournament drawn with replacement, or keeping
duplicate offspring.

## Differences from the paper

OptunaSharp's survival is pymoo's, ported bit for bit, and pymoo's is a translation of the author's own code in
[PlatEMO](https://github.com/BIMK/PlatEMO) (its comments quote the MATLAB). Where pymoo departs from the paper,
OptunaSharp does too; the first two departures are pymoo's alone, and PlatEMO follows the paper there.

- **The front that is cut.** Algorithm 2 scores every front, a later one by $1 / \mathrm{proximity}$ (lines 19–21),
  and the front that does not fit is cut by those scores. pymoo scores the later fronts with
  `for i in range(1, max_f_no)`, one front short, where PlatEMO has `for i=2:MaxFNo`. So when the cut front is not the
  first, its members keep a score of 0 and survive in reverse population order, the newest offspring first. AGE-MOEA-2
  inherits the code, and with it `AgeMoea2Sampler` and the samplers built on it (paper audit PA-32).
- **The proximity in the greedy score.** Algorithm 2 divides a candidate's two nearest distances by the candidate's
  own proximity (lines 13–14), as PlatEMO does. pymoo's `np.meshgrid(selected, remaining)` reads the distance matrix
  transposed, so each distance is divided by the already-scored neighbour's norm, and the candidate's own distance to
  the ideal point never counts. AGE-MOEA-2 inherits this too (PA-33).
- **The later fronts' proximity.** §3.2 normalizes the later fronts with the first front's $z^{\min}$ and $a$, which
  gives $\|(f - z^{\min}) / a\|_p$; pymoo and PlatEMO compute $\|f / a - z^{\min}\|_p$. The two agree when the ideal
  point is the origin (PA-34).
- **Extreme and central points, and guards.** The extreme points are, for each axis, the member nearest that axis
  (tilted by $10^{-6}$), where §3.2's formula names the per-objective maxima; the central point is searched among the
  other members. $p$ is set to 1 when Eq. 8 gives NaN or at most 0.1, and to 20 above 20. The paper argues that Eq. 8's
  denominator is always positive because the central point is not the nadir point, but that needs its coordinates
  below 1 on average; after the intercept normalization a central point whose coordinates exceed 1 on average (when the
  extreme points do not bound the front) makes Eq. 8 negative. A first front with fewer members than objectives gets
  $p = 1$ and scores of 0, the front is rounded to 12 decimals, and duplicate offspring are removed (PA-35).
- **The crossover.** Table 1 cites the original SBX, and PlatEMO runs it as such: children drawn from the parents'
  spread distribution and clipped to the box. pymoo's SBX, like Optuna's `SBXCrossover` that OptunaSharp's GA samplers
  use, is Deb's bounded variant, whose spread shrinks near the bounds. On the multimodal MaF3 this decides the outcome:
  with the paper's survival on both sides, PlatEMO's operator reaches the front in 46 and 50 of 50 runs with three and
  five objectives, pymoo's in 25 and 6 (PA-40).
- **No sampler of its own.** The algorithm runs in a study only through the pymoo bridge, whose replay makes long
  studies slow (PA-31, PA-36); the bridge's operators default to pymoo's, not Table 1's (see the defaults above).

## Relationship to the lineage

- **From [NSGA-II (2002)](nsga-ii.md):** the loop, the fast nondominated sort, the front-by-front filling and the
  binary tournament; the crowding distance becomes the survival score.
- **Beside [NSGA-III (2014)](nsga-iii.md):** the same normalization (Eq. 4); instead of reference points on a flat
  hyperplane, a norm fitted to the front, so nothing ties the population size to a number of reference points.
- **To [AGE-MOEA-2 (2022)](age-moea-2.md):** $p$ solved exactly by Newton–Raphson for one member instead of
  approximated by Eq. 8, and distances along the fitted surface instead of straight $L_p$ ones; the selection code
  stays the same, pymoo's two departures (PA-32, PA-33) included.

## See also

[AGE-MOEA-2 (2022)](age-moea-2.md) · [NSGA-II (2002)](nsga-ii.md) · [NSGA-III (2014)](nsga-iii.md) ·
[SMS-EMOA (2007)](sms-emoa.md) · [Samplers](../samplers.md) · [Multi-objective optimization](../multi-objective.md) ·
the [API reference](../../api/index.md)

> Based on Annibale Panichella, “[An Adaptive Evolutionary Algorithm based on Non-Euclidean Geometry for
> Many-objective Optimization](https://doi.org/10.1145/3321707.3321839)”, Proceedings of the Genetic and
> Evolutionary Computation Conference (GECCO 2019) 595–603: the geometry estimate and the survival score (§3,
> Algorithms 1–2, Eqs. 3–11), the parameters (Table 1) and the experiments (§4, Tables 2–3, Fig. 2).
