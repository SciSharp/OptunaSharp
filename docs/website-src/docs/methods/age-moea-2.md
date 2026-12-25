---
title: "AGE-MOEA-2 (2022)"
description: "AGE-MOEA with the front's curvature solved by Newton-Raphson and the distances between members measured along the fitted surface"
---

# AGE-MOEA-2 (2022)

<p class="os-article-sub">AGE-MOEA with the front's curvature solved by Newton-Raphson and the distances between members measured along the fitted surface</p>

<p class="os-article-source">Annibale Panichella, <a href="https://doi.org/10.1145/3512290.3528732">An Improved Pareto Front Modeling Algorithm for Large-scale Many-Objective Optimization</a>, GECCO 2022: §3, Algorithm 2, Eqs. 6–15</p>

<!-- from: examples/methods/age-moea-2/AgeMoea2Geometry.cs, examples/methods/age-moea-2/AgeMoea2Runs.cs, examples/methods/age-moea-2/draw_age_moea_2.py; run: dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Geometry.cs -- curves.csv && dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- age-moea-2-runs.csv && python -I examples/methods/age-moea-2/draw_age_moea_2.py curves.csv age-moea-2-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/age-moea-2/age-moea-2-geometry-hv.png" title="Open the full-size picture"><img src="~/images/methods/age-moea-2/age-moea-2-geometry-hv.png" alt="The exponent p that Eq. 4 and Newton-Raphson find along four unit curves, and the hypervolume of four samplers on WFG1-9 relative to the paper's AGE-MOEA-II"></a><figcaption>(a) The exponent <i>p</i> that AGE-MOEA's Eq. 4 (grey, dashed) and AGE-MOEA-2's Newton-Raphson (blue) find at each point of the unit curves ‖<i>a</i>‖<sub><i>p</i></sub> = 1 for <i>p</i> = 0.5, 1, 2 and 4, by the point's angle; the paper's Figure 1 points A, B and C are marked on the circle. (b) The hypervolume of the final populations on WFG1–9 with three objectives and 100 variables: each way's median of 30 runs over the paper's median for AGE-MOEA-II, the bar spanning the interquartile range (this page's runs, below).</figcaption></figure>

AGE-MOEA-2 is [AGE-MOEA](age-moea.md) with two of its kernels replaced. The exponent $p$ of the $L_p$ norm whose unit
surface fits the first front is solved by Newton-Raphson, where AGE-MOEA approximates it with a formula that is exact
only on the bisector, and the distance between two members is measured along that surface, through the projection of
their midpoint, where AGE-MOEA measures it straight in the $L_p$ norm. Everything else is AGE-MOEA's:
[NSGA-II](nsga-ii.md)'s elitist loop, the normalization and the greedy survival score, so it needs no reference points
and follows the front's curvature, flat, concave or convex. In OptunaSharp `AgeMoea2Sampler` runs it natively in
Optuna's loop, on a bit-for-bit port of pymoo's survival. Our runs reproduce the paper's three-objective WFG results
with the paper's survival and confirm its lead over AGE-MOEA and NSGA-III, but find that the lead over AGE-MOEA comes
from the new distances, not from the new estimate of $p$. The survival as shipped inherits pymoo's two departures from
the paper and scores 1 to 18% below the paper's medians, and the public sampler beats `NSGAIIISampler` on four of the
nine problems and loses on five.

## The idea

AGE-MOEA ([2019](age-moea.md)) fits the first front with the unit surface of an $L_p$ norm,

$$
\Big(\sum_{i=1}^{M} a_i^{\,p}\Big)^{1/p} = 1 \qquad \text{(Eq. 2)},
$$

after normalizing it as [NSGA-III](nsga-iii.md) does: the ideal point moved to the origin and each objective divided
by the intercept of the hyperplane through the extreme points. $p = 1$ is a flat front, $p = 2$ a sphere (concave,
seen from the ideal point), $p < 1$ a convex front. AGE-MOEA reads $p$ off one member, the one nearest the bisector,
$C$, by

$$
p = \frac{\log M}{\log M - \log \sum_{i=1}^{M} C_i} \qquad \text{(Eq. 4)},
$$

and measures diversity with the $L_p$ distance between members (Eq. 5). The paper finds two limits in this (§2.2).
Eq. 4 is exact only when $C$ lies on the bisector: for points of the unit circle, where the true $p$ is 2, it gives
1.628 at B (22.5° from the axis) and 1.305 at C (11.25°), and 0.495 at a point A that Figure 1 prints outside the
quadrant ($\theta = (\pi - 4)/2$; the figure draws A at $(\pi - 0.4)/2$, where Eq. 4 gives 1.311). And an $L_p$
distance measures the straight segment between two members, not the path along the front: on a sphere the shortest
path is an arc of a great circle, and on a flat front ($p = 1$) AGE-MOEA measures the Manhattan distance where the
straight line is Euclidean.

**$p$ by Newton-Raphson (§3.1, Eqs. 6–9).** With the ideal point at the origin, the $p$ of the surface through a
normalized member $a$ solves $\sum_i a_i^{\,p} = 1$ (Eq. 7), the root of $f(p) = \log \sum_i a_i^{\,p}$ (Eq. 8).
Newton's iteration from $p_0 = 1$, the flat front, is

$$
p_{n+1} = p_n - \frac{f(p_n)}{f'(p_n)}
        = p_n - \log\Big(\sum_i a_i^{\,p_n}\Big) \frac{\sum_i a_i^{\,p_n}}{\sum_i a_i^{\,p_n} \log a_i},
$$

with $a_i^{\,p} \log a_i$ taken as 0 when $a_i = 0$, until two iterates differ by at most 0.001 (§3.1). The paper
prints Eq. 9 as $p_n + \log(\sum_i a_i^{\,p_n}) / \sum_i a_i^{\,p_n} \log a_i$, the correction's sign reversed and
the factor $\sum_i a_i^{\,p_n}$ missing; its worked numbers (§3.1.1) come from the step above, and so does the code.
Every point of the surface gives the surface's $p$, so the estimate no longer depends on which member is used: four
iterations bring A, B and C to 1.99998, 2.00000 and 1.99998 (§3.1.1). The cost is $O(M \times G)$ for $G$
iterations (§3.1.2).

**Distances along the surface (§3.2, Eqs. 10–15).** The distance between two members on a curved front is the length
of the shortest path between them on it, a geodesic (Eq. 10). AGE-MOEA-2 approximates that path with two straight
segments through the middle: the midpoint $C$ of $A$ and $B$ (Eq. 11), projected onto the unit surface as
$C_p = C / \|C\|_p$ (Eq. 12), and

$$
\mathrm{gd}(A, B) = \|A - C_p\|_2 + \|B - C_p\|_2 \qquad \text{(Eq. 13)}.
$$

For $(0, 1)$ and $(1, 0)$ on the unit circle this gives 1.531, against the arc's $\pi/2 \approx 1.571$ and the
straight line's $\sqrt{2} \approx 1.414$ (§3.2.2; Figure 2's captions for $p = 1$ and $p = 2$ are swapped). Every
member of the front is projected onto the surface first (Eq. 14), and a member's diversity is its smallest geodesic
distance to another projected member (Eq. 15). The cost is $O(M \times N^2)$ (§3.2.4).

**The rest is AGE-MOEA's (Algorithm 2).** Each generation makes offspring as AGE-MOEA does (parents by binary
tournament on front rank, then survival score; SBX and polynomial mutation), sorts parents and offspring into
nondominated fronts and normalizes them. It solves $p$ on the first front (line 7), scores the first front with
AGE-MOEA's greedy diversity over proximity (the sum of a member's two smallest geodesic distances to the members
already scored, over its own norm $\|a\|_p$, extreme members first with $+\infty$) and every later front with
$1 / \text{proximity}$, keeps whole fronts while they fit and cuts the front that does not by descending score.

The paper's runs (§4.1, Table 1): WFG1–9 and SMOP1–8 with 3, 6 and 9 objectives and $D = 100$ variables, populations
of 200, 300 and 400 for 200 generations, SBX always applied with $\eta_c = 30$, polynomial mutation with
$\eta_m = 20$ and probability $1/n$, 30 runs per problem in [PlatEMO](https://github.com/BIMK/PlatEMO), the hypervolume
(HV) of the final populations compared by the Wilcoxon rank-sum test at $\alpha = 0.05$. AGE-MOEA-II's HV was
significantly higher than AGE-MOEA's on 13, 15 and 13 of the 17 problems, and than NSGA-III's on 15, 15 and 16, with
AGE-MOEA ahead only on SMOP5 (with 3 and 9 objectives) and NSGA-III never (Table 3). On the nine WFG problems with
three objectives, Table 2's marks give AGE-MOEA-II 7 wins and 2 ties against AGE-MOEA, and 8 wins and 1 tie against
NSGA-III.

## AGE-MOEA-2 in OptunaSharp

`AgeMoea2Sampler` runs AGE-MOEA-2 natively in Optuna's ask-and-tell loop. Like `NSGAIISampler` it is a
`BaseGASampler`: it groups a study's trials into generations of `populationSize`, and a generation's parents are the
survivors of AGE-MOEA-2's selection over the previous generation and its parents
(`AgeMoea2ElitePopulationSelectionStrategy`, with maximized objectives negated). Each trial is one child, made by
Optuna's NSGA-II child generation: two parents from a binary tournament on domination, `SBXCrossover` and
`PolynomialMutation` over Optuna's transformed search space, so float, int and categorical parameters all work
(categorical ones are crossed uniformly). Its state is the study, so a study resumed from storage continues. It
handles no constraints; conditional parameters go to [AGE-MOEA-2-CPT](../our-methods/age-moea-2-cpt.md).

The survival is `AgeMoea2Survival`, an internal port of pymoo 0.6.1.3's `AGEMOEA2Survival`. It derives from the
[AGE-MOEA](age-moea.md) survival and, as pymoo's does, replaces two of its methods, the geometry (Newton-Raphson) and
the pairwise distances (Eq. 13); the rest of the selection is AGE-MOEA's port, with its two departures from the paper
(below). The internal `AgeMoea2Optimizer` runs it in pymoo's loop with pymoo's operators; whole runs match live pymoo
generation by generation, bit for bit (`AgeMoea2ParityTests`, in the interop suite), and each kernel matches a
committed pymoo oracle with no Python at test time (`AgeMoea2OperatorParityTests`). The sampler draws with Optuna's operators and random stream, so it is
checked by its behaviour (`AgeMoea2SamplerTests`: the generations, the front reached, the same trials under the same
seed).

The example sets Table 1's population and operators, which are not the sampler's defaults, and minimizes
[DTLZ2](https://pymoo.org/problems/many/dtlz.html) with three objectives and 12 variables for 50 generations. DTLZ2's
Pareto front is the positive part of the unit sphere:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;
using OptunaSharp.Samplers.Nsgaii;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new AgeMoea2Sampler(
    populationSize: 200, crossover: new SBXCrossover(eta: 30),
    crossoverProb: 1.0, mutation: new PolynomialMutation(eta: 20),
    seed: 0);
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
}, nTrials: 200 * 50);
var front = study.BestTrials;
double gap = front.Average(t =>
    Math.Abs(Math.Sqrt(t.Values!.Sum(v => v * v)) - 1));
Console.WriteLine($"Pareto-optimal trials: {front.Count}");
Console.WriteLine($"mean distance from the unit sphere: {gap:F4}");
```

<!-- from: examples/methods/age-moea-2/AgeMoea2Example.cs; run: dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Example.cs -->
```text
Pareto-optimal trials: 1886
mean distance from the unit sphere: 0.0163
```

`study.BestTrials` holds the nondominated trials of all 10,000, not only the last generation's 200.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp (`AgeMoea2Sampler`) | Note |
|---|---|---|---|
| Population | 200, 300 and 400 for 3, 6 and 9 objectives (Table 1) | `populationSize` = 50 | Optuna's NSGA-II default; pymoo's `AGEMOEA2` uses 100 |
| Generations | 200 (Table 1) | the study's `nTrials` / `populationSize` | the sampler never stops a study |
| Parent selection | binary tournament on front rank, then score (AGE-MOEA, §3.1 of the 2019 paper) | Optuna's binary tournament on domination | not configurable |
| Crossover | SBX, $\eta_c = 30$ (Table 1) | `crossover` = `SBXCrossover(eta: 15)` | Optuna's bounded SBX; pymoo's default $\eta_c$ |
| Crossover probability | 1 (Table 1) | `crossoverProb` = 0.9 | pymoo's and Optuna's default |
| Categorical crossover | — (continuous problems) | `swappingProb` = 0.5 | Optuna's uniform crossover of categorical parameters |
| Mutation | polynomial, $\eta_m = 20$ (Table 1) | `mutation` = `PolynomialMutation(eta: 20)` | the same |
| Mutation probability | $1/n$ per variable (Table 1) | `mutationProb` = null: 1 / the number of parameters | the same |
| Newton-Raphson | from $p_0 = 1$ until two iterates differ by at most 0.001 (§3.1) | from $p_0 = 1$, precision 0.001, at most 100 iterations, stopping only within 0.001 of 1 | pymoo's stopping test (Differences) |
| The member $p$ is solved on | not stated | the member nearest the origin, extremes excluded | pymoo's and PlatEMO's choice |
| Bounds on $p$ | none | NaN or $\le 0.1$ becomes 1, above 20 becomes 20 | pymoo's |
| `seed` | — | null | |

## What our runs show

**The worked examples (§2.2, §3.1.1, §3.2.2).** The library's own kernels, `AgeMoea2Survival.FindZero` and
`PairwiseDistances` (reached through the friend assembly), on the paper's points:

<!-- from: examples/methods/age-moea-2/AgeMoea2Geometry.cs; run: dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Geometry.cs -->
```text
1. Eq. 4, p = log M / (log M − log Σ a_i), on the unit circle (the true p is 2)
   A as printed  angle (π − 4)/2  (0.909, -0.416): p = 0.495074054167603
   A as drawn    angle (π − 0.4)/2 (0.199, 0.980): p = 1.311029271480906
   B             angle π/8        (0.924, 0.383): p = 1.628072268133888
   C             angle π/16       (0.981, 0.195): p = 1.305032304384445

2. Newton-Raphson from p0 = 1, four steps p − log(Σ a^p) · Σ a^p / Σ a^p log a,
   and four steps as Eq. 9 prints them, p + log(Σ a^p) / Σ a^p log a
   A as drawn    p4 = 1.999983149170659; as printed: 0.517, 0.028, -0.401, -0.745
   B             p4 = 1.999999999879299; as printed: 0.393, -0.292, -0.923, -1.442
   C             p4 = 1.999979682971426; as printed: 0.520, 0.034, -0.391, -0.733

3. To the precision 0.001: pymoo's find_zero (AgeMoea2Survival.FindZero) stops only
   when an iterate is within 0.001 of 1, PlatEMO's NewtonRaphsonMethod when two are
   A as drawn    pymoo 100 iterations: 1.9999999999999993; PlatEMO 5: 1.9999999998350724
   B             pymoo 100 iterations: 2; PlatEMO 4: 1.9999999998792992
   C             pymoo 100 iterations: 1.9999999999999984; PlatEMO 5: 1.9999999997563105

4. (0, 1) to (1, 0) on the unit circle:
   geodesic (Eq. 13) 1.5307, arc π/2 = 1.5708, straight line √2 = 1.4142
```

Confirmed, with the paper's slips located (paper audit PA-41). Eq. 4 gives §2.2's three values to every printed digit,
its 0.495 at A as Figure 1 prints it, outside the quadrant. The correct Newton step gives §3.1.1's three values to every
printed digit but B's last (…299 against …300), at A as Figure 1 draws it; the step as Eq. 9 prints it runs away from 2.
PlatEMO's stopping test ends after 4 or 5 iterations; pymoo's `find_zero`, so OptunaSharp's, runs all 100 and lands on
the same root within $2.5 \times 10^{-10}$ (PA-42). The geodesic is 1.5307, between the straight line and the arc (the
paper adds the two halves rounded, 0.7653 + 0.7653, and prints 1.5306).

**Table 2, three objectives.** We reran the three-objective WFG part of the paper's Table 2: WFG1–9 as PlatEMO defines
them, with $D = 100$ variables of which $K = 2$ are position variables (PlatEMO's default), Table 1's population of 200
and operators (SBX always applied with $\eta_c = 30$, polynomial mutation with $\eta_m = 20$ and probability $1/n$), 200
generations (40,000 evaluations), and like the paper 30 runs (seeds 0 to 29). The metric is the hypervolume as PlatEMO
computes it: the final population's nondominated members, normalized by 1.1 times the true front's nadir point, with
$(1, 1, 1)$ as the reference point, exact for three objectives (Table 2's values are higher than the nadir itself as
the reference point allows, PA-41). The WFG port is checked against pymoo's WFG, written apart from PlatEMO's:

<!-- from: examples/methods/age-moea-2/wfg_pymoo_reference.py, examples/methods/age-moea-2/AgeMoea2Runs.cs; run: python -I examples/methods/age-moea-2/wfg_pymoo_reference.py wfg-pymoo.json && dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- --check-wfg wfg-pymoo.json -->
```text
WFG1: largest relative difference 6.15e−5 on 200 random points, 1 on 50 at the optimum
WFG2: largest relative difference 4.12e−16 on 200 random points, 0 on 50 at the optimum
WFG3: largest relative difference 4.69e−16 on 200 random points, 0 on 50 at the optimum
WFG4: largest relative difference 7.26e−16 on 200 random points, 4.76e−16 on 50 at the optimum
WFG5: largest relative difference 5.02e−16 on 200 random points, 0 on 50 at the optimum
WFG6: largest relative difference 5.94e−15 on 200 random points, 7.7e−16 on 50 at the optimum
WFG7: largest relative difference 1.57e−14 on 200 random points, 5.03e−15 on 50 at the optimum
WFG8: largest relative difference 1.19e−15 on 200 random points, 4.72e−16 on 50 at the optimum
WFG9: largest relative difference 7.56e−13 on 200 random points, 6.01e−13 on 50 at the optimum
```

WFG1 differs by design: PlatEMO rounds one of its transformations ($b_\text{flat}$) to four decimals and pymoo does
not, which at the optimum leaves pymoo's WFG1 off its own true front.

AGE-MOEA-2 runs OptunaSharp's survival in pymoo's loop (the program first checks its copy against `AgeMoea2Optimizer`
bit for bit): as shipped; with the two corrections of the [AGE-MOEA page](age-moea.md#differences-from-the-paper),
which PlatEMO's AGE-MOEA-II also makes ("as the paper"); and with both in PlatEMO's loop with PlatEMO's operator, the
original SBX clipped to the box. `AgeMoea2Sampler` runs in a study with Table 1's population and operators. The
baselines are AGE-MOEA, as shipped and as the paper with PlatEMO's operator, and NSGA-III, `NSGAIIISampler` with
Table 1's population and operators and 190 reference points (§4.1.4). Two more ways take the paper's AGE-MOEA-2 apart
(below). Like Table 2, the tables give the median and interquartile range of the 30 runs and mark a column ↑ (higher
HV), ↓ (lower) or ≈ by the rank-sum test at $\alpha = 0.05$.

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- age-moea-2-runs.csv (about 33 minutes; add --from-csv before the CSV to reprint the tables from an earlier run) -->
**AGE-MOEA-2's HV**, median (interquartile range) of 30 runs, WFG1-9 with three objectives, 200
generations of 200; higher is better. ↑ / ↓: better / worse than AGE-MOEA-2 as shipped by the rank-sum test
(α = 0.05), ≈: no significant difference

| Problem | The paper | AGE-MOEA-2 | As the paper | As the paper, PlatEMO's operator | AgeMoea2Sampler |
|---|---|---|---|---|---|
| WFG1 | 0.47 (0.0127) | 0.385 (0.0259) | 0.423 (0.0139) ↑ | 0.482 (0.0141) ↑ | 0.405 (0.0175) ↑ |
| WFG2 | 0.883 (9.8e−3) | 0.872 (5.84e−3) | 0.885 (6.23e−3) ↑ | 0.884 (8.57e−3) ↑ | 0.874 (5.66e−3) ≈ |
| WFG3 | 0.331 (7.55e−3) | 0.31 (7.65e−3) | 0.335 (4.51e−3) ↑ | 0.332 (5.8e−3) ↑ | 0.311 (7.99e−3) ≈ |
| WFG4 | 0.518 (2.82e−3) | 0.511 (4.31e−3) | 0.522 (2.76e−3) ↑ | 0.523 (3.62e−3) ↑ | 0.5 (3.8e−3) ↓ |
| WFG5 | 0.507 (2.95e−3) | 0.487 (3.18e−3) | 0.499 (2.64e−3) ↑ | 0.51 (2.45e−3) ↑ | 0.478 (4.34e−3) ↓ |
| WFG6 | 0.499 (5.31e−3) | 0.491 (5.28e−3) | 0.509 (4.08e−3) ↑ | 0.508 (3.11e−3) ↑ | 0.483 (2.72e−3) ↓ |
| WFG7 | 0.535 (3.91e−3) | 0.51 (4.83e−3) | 0.533 (3.97e−3) ↑ | 0.534 (3.7e−3) ↑ | 0.506 (4.87e−3) ↓ |
| WFG8 | 0.486 (6.75e−3) | 0.478 (6.27e−3) | 0.487 (5.75e−3) ↑ | 0.487 (3.56e−3) ↑ | 0.469 (3.85e−3) ↓ |
| WFG9 | 0.483 (9.85e−3) | 0.463 (0.0134) | 0.487 (0.0132) ↑ | 0.485 (0.0118) ↑ | 0.463 (0.0115) ≈ |

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: as above -->
**The baselines' HV**, median (interquartile range); AGE-MOEA and NSGA-III marked against AGE-MOEA-2 as shipped,
AGE-MOEA as the paper against AGE-MOEA-2 as the paper (both with PlatEMO's operator)

| Problem | The paper: AGE-MOEA | AGE-MOEA | As the paper, PlatEMO's operator | The paper: NSGA-III | NSGA-III |
|---|---|---|---|---|---|
| WFG1 | 0.444 (0.0156) | 0.382 (0.0165) ≈ | 0.451 (0.0489) ↓ | 0.39 (0.012) | 0.385 (0.0201) ≈ |
| WFG2 | 0.878 (6.75e−3) | 0.863 (6.83e−3) ↓ | 0.876 (8.04e−3) ↓ | 0.854 (6.59e−3) | 0.865 (8.43e−3) ↓ |
| WFG3 | 0.328 (4.03e−3) | 0.311 (7.16e−3) ≈ | 0.328 (5.48e−3) ↓ | 0.329 (7.75e−3) | 0.324 (0.012) ↑ |
| WFG4 | 0.514 (4.19e−3) | 0.503 (2.81e−3) ↓ | 0.521 (3.05e−3) ↓ | 0.487 (2.88e−3) | 0.505 (2.55e−3) ↓ |
| WFG5 | 0.504 (2.7e−3) | 0.481 (2.32e−3) ↓ | 0.507 (3.51e−3) ↓ | 0.473 (5.02e−3) | 0.483 (2.86e−3) ↓ |
| WFG6 | 0.494 (5.54e−3) | 0.483 (5.42e−3) ↓ | 0.504 (3.96e−3) ↓ | 0.456 (7.1e−3) | 0.491 (4.99e−3) ≈ |
| WFG7 | 0.527 (4.16e−3) | 0.495 (6.61e−3) ↓ | 0.525 (6.41e−3) ↓ | 0.492 (8.22e−3) | 0.504 (6.83e−3) ↓ |
| WFG8 | 0.485 (4.81e−3) | 0.47 (4.89e−3) ↓ | 0.485 (3.79e−3) ↓ | 0.457 (4.49e−3) | 0.472 (3.69e−3) ↓ |
| WFG9 | 0.469 (0.0148) | 0.436 (0.0148) ↓ | 0.472 (9.57e−3) ↓ | 0.442 (0.0114) | 0.453 (0.0109) ↓ |

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: as above -->
**Median HV over the paper's median** for the same algorithm (Table 2), the lowest and the highest of WFG1-9

| Way | Against | Lowest | Highest |
|---|---|---|---|
| AGE-MOEA-2 | AGE-MOEA-II | 0.82 (WFG1) | 0.988 (WFG2) |
| AGE-MOEA-2 as the paper | AGE-MOEA-II | 0.901 (WFG1) | 1.02 (WFG6) |
| AGE-MOEA-2 as the paper, PlatEMO's operator | AGE-MOEA-II | 0.998 (WFG7) | 1.03 (WFG1) |
| AgeMoea2Sampler | AGE-MOEA-II | 0.862 (WFG1) | 0.99 (WFG2) |
| AGE-MOEA | AGE-MOEA | 0.861 (WFG1) | 0.982 (WFG2) |
| AGE-MOEA as the paper, PlatEMO's operator | AGE-MOEA | 0.996 (WFG7) | 1.02 (WFG6) |
| NSGA-III | NSGA-III | 0.983 (WFG3) | 1.08 (WFG6) |

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: as above -->
**Significant wins, ties and losses on WFG1-9** by the rank-sum test (α = 0.05), and the paper's (Table 2's
marks for these nine problems with three objectives)

| Comparison | Wins | Ties | Losses | The paper |
|---|---|---|---|---|
| AGE-MOEA-2 vs AGE-MOEA, both as shipped | 7 | 2 | 0 | 7, 2, 0 |
| AGE-MOEA-2 vs AGE-MOEA, both as the paper with PlatEMO's operator | 9 | 0 | 0 | 7, 2, 0 |
| AGE-MOEA-2 as shipped vs NSGA-III | 6 | 2 | 1 | 8, 1, 0 |
| AGE-MOEA-2 as the paper with PlatEMO's operator vs NSGA-III | 9 | 0 | 0 | 8, 1, 0 |
| AgeMoea2Sampler vs NSGA-III, both in Optuna's loop | 4 | 0 | 5 | — |

**AGE-MOEA-2's results (Table 2).** Reproduced with the paper's survival. In PlatEMO's loop with its operator the
medians are 0.998 to 1.03 times Table 2's on all nine problems, and AGE-MOEA as the paper is 0.996 to 1.02 times the
paper's AGE-MOEA. In pymoo's loop the corrected survival comes within 2% too, except on WFG1 (0.901 times), where the
operator matters, as on [AGE-MOEA's MaF3](age-moea.md#what-our-runs-show). The survival as shipped scores below the
corrected one on all nine problems, 0.82 (WFG1) to 0.988 (WFG2) times the paper's.

**Against AGE-MOEA (Tables 2 and 3).** Confirmed. As shipped, AGE-MOEA-2 beats AGE-MOEA on 7 problems and ties on 2,
Table 2's count (our ties fall on WFG1 and WFG3, the paper's on WFG3 and WFG8); as the paper, it beats it on all nine.

**Against NSGA-III (Tables 2 and 3).** Confirmed for the paper's algorithm, in part for the shipped one. AGE-MOEA-2 as
the paper with PlatEMO's operator beats `NSGAIIISampler` on all nine problems (the paper: 8 wins and a tie); as shipped,
on 6, with 2 ties and a loss on WFG3 (0.31 against 0.324). Our NSGA-III is 0.983 to 1.08 times the paper's.

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: as above -->
**Where the gain over AGE-MOEA comes from**: the survival as the paper with PlatEMO's operator, HV median
(interquartile range), from AGE-MOEA's estimate and distances to AGE-MOEA-2's one change at a time, marked
against AGE-MOEA-2 (the last column)

| Problem | AGE-MOEA: Eq. 4, Lp distances | Eq. 4, geodesic distances | Newton-Raphson at the bisector, geodesic | AGE-MOEA-2: Newton-Raphson nearest the origin, geodesic |
|---|---|---|---|---|
| WFG1 | 0.451 (0.0489) ↓ | 0.477 (0.0435) ≈ | 0.483 (0.0238) ≈ | 0.482 (0.0141) |
| WFG2 | 0.876 (8.04e−3) ↓ | 0.882 (9.59e−3) ≈ | 0.883 (8.81e−3) ≈ | 0.884 (8.57e−3) |
| WFG3 | 0.328 (5.48e−3) ↓ | 0.328 (8.34e−3) ↓ | 0.328 (8.94e−3) ↓ | 0.332 (5.8e−3) |
| WFG4 | 0.521 (3.05e−3) ↓ | 0.524 (2.48e−3) ≈ | 0.524 (4.57e−3) ≈ | 0.523 (3.62e−3) |
| WFG5 | 0.507 (3.51e−3) ↓ | 0.51 (2.91e−3) ≈ | 0.511 (2.14e−3) ≈ | 0.51 (2.45e−3) |
| WFG6 | 0.504 (3.96e−3) ↓ | 0.51 (3.94e−3) ≈ | 0.511 (4.96e−3) ↑ | 0.508 (3.11e−3) |
| WFG7 | 0.525 (6.41e−3) ↓ | 0.534 (5.28e−3) ≈ | 0.535 (5.21e−3) ≈ | 0.534 (3.7e−3) |
| WFG8 | 0.485 (3.79e−3) ↓ | 0.488 (4.88e−3) ≈ | 0.488 (3.09e−3) ≈ | 0.487 (3.56e−3) |
| WFG9 | 0.472 (9.57e−3) ↓ | 0.48 (0.0125) ≈ | 0.484 (8.96e−3) ≈ | 0.485 (0.0118) |

**Where the gain comes from.** The paper credits both changes. Measured one at a time, the distances carry it: with
AGE-MOEA's Eq. 4 and AGE-MOEA-2's geodesic distances, the survival ties AGE-MOEA-2 on eight problems and trails it only
on WFG3, whose front is a line rather than a surface, while AGE-MOEA trails it on all nine.

<!-- from: examples/methods/age-moea-2/AgeMoea2Runs.cs; run: as above -->
**The exponent p** estimated in the last generation, median (interquartile range) of the runs. WFG1 and WFG2
are convex, WFG3's front is a line, and WFG4-9's true front is the unit sphere after normalization: p = 2

| Problem | AGE-MOEA-2 | As the paper, PlatEMO's operator | Newton-Raphson at the bisector | AGE-MOEA as the paper (Eq. 4) |
|---|---|---|---|---|
| WFG1 | 0.849 (0.058) | 0.703 (9.02e−3) | 0.714 (0.0221) | 0.706 (0.0313) |
| WFG2 | 0.702 (6.69e−3) | 0.696 (6.67e−3) | 0.697 (6.89e−3) | 0.694 (6.3e−3) |
| WFG3 | 0.921 (7.29e−3) | 0.928 (6.14e−3) | 1.1 (0.0131) | 1.1 (0.0131) |
| WFG4 | 1.9 (0.0835) | 1.95 (0.0935) | 2 (0.0105) | 2 (0.0137) |
| WFG5 | 1.93 (0.171) | 1.95 (0.0837) | 2 (0.0121) | 1.99 (0.0131) |
| WFG6 | 1.94 (0.0692) | 1.93 (0.266) | 2 (0.0124) | 2 (0.011) |
| WFG7 | 1.9 (0.112) | 1.95 (0.23) | 2.01 (8.07e−3) | 2.01 (0.0186) |
| WFG8 | 1.82 (0.196) | 1.78 (0.232) | 1.99 (0.0131) | 1.99 (0.0122) |
| WFG9 | 1.29 (0.234) | 1.31 (0.31) | 1.89 (0.0344) | 1.9 (0.0383) |

**Newton-Raphson against Eq. 4 (§2.2, §3.1).** On the unit curves, confirmed (picture (a)): Newton-Raphson finds a
curve's $p$ at every point of it, and Eq. 4 only on the bisector. In the runs, contradicted for the member the code
solves it on. On WFG4–9, whose normalized true front has $p = 2$, Newton-Raphson on the member nearest the origin
gives medians of 1.78 to 1.95 on WFG4–8 and 1.29 and 1.31 on WFG9, with interquartile ranges up to 0.31; Eq. 4 on the
member nearest the bisector gives 1.9 to 2.01, with ranges of 0.04 at most, and Newton-Raphson on that same member
gives the same (1.89 to 2.01). Of members scattered around a surface, the one nearest the origin is the one with the
smallest $p$: along a ray from the origin, $\sum_i a_i^{\,p}$ falls as the point nears it. The choice biases the
estimate low (PA-43), but moves the HV little: solved at the bisector, Newton-Raphson ties AGE-MOEA-2 on seven
problems, beats it on WFG6 and trails it on WFG3.

**The public sampler.** With Table 1's settings, `AgeMoea2Sampler` is 0.862 to 0.99 times the paper's AGE-MOEA-II,
below AGE-MOEA-2 as shipped on WFG4–8 and above it on WFG1. In the same Optuna loop as `NSGAIIISampler`, it wins on four
problems and loses on five; its medians are below NSGA-III's on WFG3–6 and WFG8. Its parents come from Optuna's
tournament on domination alone, where the paper's come from AGE-MOEA's tournament on front rank and score, and it keeps
pymoo's two departures (PA-45, PA-46); which of these costs the HV is not separated.

## Differences from the paper

- **The cut front and the proximity (paper audit PA-45).** AGE-MOEA's paper, whose survival AGE-MOEA-2 keeps, scores
  the front being cut and divides a candidate's diversity by its own proximity, and PlatEMO's AGE-MOEA-II does both.
  pymoo's port, OptunaSharp's, scores a cut front after the first with 0 and divides by the scored neighbour's
  proximity ([AGE-MOEA](age-moea.md#differences-from-the-paper), PA-32 and PA-33), and so do `AgeMoea2Sampler`,
  `AgeMoea2CptSampler` and the two JANUS-AGE-MOEA-2 samplers. Effect on WFG1–9: correcting both raises the median HV
  on all nine problems, from 0.82–0.988 to 0.901–1.02 times the paper's in pymoo's loop. Changing it would move seeded
  trajectories and leave pymoo's bit parity; it is the owner's decision.
- **Newton-Raphson's stopping test (PA-42).** The paper stops when two iterates differ by at most the threshold
  (§3.1). pymoo's `find_zero` compares each iterate with the seed 1 (its `paste_value = x` misspells `past_value`), so
  it runs all 100 iterations unless $p$ is within 0.001 of 1; OptunaSharp keeps that for bit parity. Effect: 100
  iterations of $O(M)$ work instead of 4 or 5, and the same root within $2.5 \times 10^{-10}$.
- **The member Newton-Raphson is solved on (PA-43).** The paper does not say; pymoo and PlatEMO take the non-extreme
  member nearest the origin. Effect: an estimate that is low and scattered whenever the members do not lie on one
  surface (above), with little effect on the HV here.
- **Guards (PA-44).** $p$ becomes 1 when it is NaN or at most 0.1, and 20 above 20; between projected members with
  $0.95 < p < 1.05$ the distance is the straight one, which equals Eq. 13's at $p = 1$, where the projected midpoint
  already lies on the flat surface. The paper has neither; both are pymoo's (PlatEMO has only the guard on $p$, at 0
  instead of 0.1 and with no upper bound).
- **The sampler's parents and defaults (PA-46).** The paper keeps AGE-MOEA's tournament on front rank and score.
  `AgeMoea2Sampler` takes Optuna's tournament on domination alone, so the score decides who survives but not who mates,
  and it defaults to a population of 50, $\eta_c = 15$ and a crossover probability of 0.9 (Table 1: 200, 30 and 1).
  Effect with Table 1's settings: above, four wins and five losses against `NSGAIIISampler`.
- **The operator (PA-40, PA-41).** pymoo's and Optuna's SBX are Deb's bounded variant; the paper's runs used
  PlatEMO's original SBX, clipped to the box, and PlatEMO's AGE-MOEA-II calls it with its default $\eta_c = 20$, not
  Table 1's 30 (the page's runs use 30). Effect on WFG: WFG1 depends on it most (0.423 in pymoo's loop, 0.482 with
  PlatEMO's operator, the paper 0.47), WFG5 a little (0.499 and 0.51, the paper 0.507), the other seven not.

## Relationship to the lineage

- **From [AGE-MOEA (2019)](age-moea.md):** the whole survival (the normalization, the extreme members, the greedy
  diversity over proximity on the first front, $1 / \text{proximity}$ on the later ones, the cut by score) and the
  loop; Eq. 4 becomes Newton-Raphson and the $L_p$ distances become Eq. 13's. In OptunaSharp `AgeMoea2Survival`
  derives from `AgeMoeaSurvival` and overrides exactly those two methods, so it inherits pymoo's two departures
  from the paper too.
- **From [NSGA-II (2002)](nsga-ii.md):** the elitist loop (parents and offspring merged, sorted into nondominated
  fronts, the last front that fits cut by a second criterion) and the operators, SBX and polynomial mutation.
- **Beside [NSGA-III (2014)](nsga-iii.md):** the same normalization of the first front; NSGA-III spreads the
  population over reference points on a flat hyperplane, AGE-MOEA-2 by distances on the surface it fits, so no
  reference points tie its population size.
- **To [JANUS-AGE-MOEA-2-CMIX (2026)](janus-age-moea-2-cmix.md):** JANUS's Jacobian-aligned infill on an AGE-MOEA-2
  host, the JANUS paper's JANUS-AGE2.
- **To [AGE-MOEA-2-CPT](../our-methods/age-moea-2-cpt.md):** this survival with NSGA-III-CPT's conditional child
  generation, an OptunaSharp original.

## See also

[AGE-MOEA (2019)](age-moea.md) · [NSGA-III (2014)](nsga-iii.md) · [NSGA-II (2002)](nsga-ii.md) ·
[SMS-EMOA (2007)](sms-emoa.md) · [JANUS-AGE-MOEA-2-CMIX (2026)](janus-age-moea-2-cmix.md) ·
[Samplers](../samplers.md) · [Multi-objective optimization](../multi-objective.md) · the
[API reference](../../api/index.md)

> Based on Annibale Panichella, “[An Improved Pareto Front Modeling Algorithm for Large-scale Many-Objective Optimization](https://doi.org/10.1145/3512290.3528732)”, Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2022) 565–573: §2.2, §3 (Algorithm 2, Eqs. 6–15), §4 (Tables 1–3).
