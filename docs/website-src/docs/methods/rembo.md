---
title: "REMBO (2016)"
description: "Bayesian optimization in a random low-dimensional subspace: a Gaussian matrix maps a few latent coordinates onto all the parameters, and a Gaussian process searches only those"
---

# REMBO (2016)

<p class="os-article-sub">Bayesian optimization in a random low-dimensional subspace: a Gaussian matrix maps a few latent coordinates onto all the parameters, and a Gaussian process searches only those</p>

<p class="os-article-source">Ziyu Wang et al., <a href="https://doi.org/10.1613/jair.4806">Bayesian Optimization in a Billion Dimensions via Random Embeddings</a>, JAIR 55 (2016): §3, Algorithms 2 and 3, §4.2</p>

<!-- from: examples/methods/rembo/RemboRuns.cs, examples/methods/rembo/RemboProjection.cs, examples/methods/rembo/draw_rembo.py; run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboRuns.cs -- rembo-runs.csv && OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- rembo-projection.csv && python -I examples/methods/rembo/draw_rembo.py rembo-runs.csv rembo-projection.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/rembo/rembo-branin.png" title="Open the full-size picture"><img src="~/images/methods/rembo/rembo-branin.png" alt="Median optimality gap against evaluations: REMBO, GP-BO and random search on Branin hidden in 25 parameters, plain and rotated, and REMBO's optimizer with a 4-D embedding on Branin with and without the box projection"></a><figcaption>The paper's Branin experiment (§4.2) rerun: the median optimality gap (the best value found minus Branin's minimum) against evaluations. Left and middle: Figure 4 in a study, Branin hidden at two of 25 parameters, plain and rotated, 10 runs each of REMBO (<i>d</i> = 2 with <i>k</i> = 4 interleaved embeddings, and <i>d</i> = 4 with one), GP-BO and random search. Right: REMBO's own optimizer with one 4-D embedding, 50 runs each with Branin read at the unclipped <i>Ay</i> (as the authors' code reads it), at the clipped point plus a slope outside the box, and at the clipped point (as a study reads it) (this page's runs, below).</figcaption></figure>

REMBO (random embedding Bayesian optimization) is [Bayesian optimization](gp.md) for problems with many parameters of
which only a few matter, when nobody knows which. It draws a random Gaussian matrix $A$ once, maps each point $y$ of a
small $d$-dimensional box onto all $D$ parameters through $x = Ay$, and fits its Gaussian process to the latent points
$y$ alone. If the objective changes along only $d_e \le d$ directions, its effective dimension, some $y$ reaches the
optimum wherever those directions point, so the model works in $d$ dimensions however large $D$ is.
`RandomEmbeddingSampler` runs it in Optuna's loop with the paper's own Gaussian process, acquisition and length-scale
rule. Our rerun of the paper's Branin experiment confirms REMBO with an embedding of the effective dimension: with
$d = 2$ and four interleaved embeddings it ends within 0.01 of Branin's minimum, hidden among 25 parameters, in 9 of 10
runs, rotated or not. It does not confirm larger embeddings in a study. A parameter must stay within its range, so
REMBO clips $Ay$ into the box, and with $d = 4$ or $6$ the search spends most of its evaluations on the box's flat faces
and stalls; read at the unclipped $Ay$, as the authors' code reads Branin, the same optimizer comes close to the paper's
Table 1 for $d = 4$. Use $d$ equal to your guess of the effective dimension, and interleaved embeddings for
reliability.

## The idea

Bayesian optimization fits a Gaussian process to the objective and picks each point by maximizing an acquisition
function. The paper notes that it degrades "above a tipping point of about 15-20 dimensions" (§4.2). REMBO's premise
is that many problems with more parameters than that have a low *effective dimensionality* (Definition 1): a subspace
$\mathcal T$ of dimension $d_e \ll D$ with $f(x_\top + x_\perp) = f(x_\top)$ for every $x_\top \in \mathcal T$ and
every $x_\perp$ orthogonal to it. The objective changes only along $\mathcal T$, whose directions need not be
coordinate axes.

**The embedding (Theorem 2, Algorithm 2).** Draw $A \in \mathbb R^{D \times d}$ with independent standard normal
entries, $d \ge d_e$. With probability 1, every $x$ has a $y \in \mathbb R^d$ with $f(x) = f(Ay)$ (Theorem 2), so it
suffices to run Bayesian optimization on

$$
g(y) = f(Ay), \qquad y \in \mathcal Y \subset \mathbb R^d
$$

over a bounded box $\mathcal Y$ (Algorithm 2). The parameters' box $\mathcal X$ is rescaled to $[-1, 1]^D$, and since
$f$ "can often not be evaluated outside of $\mathcal X$", REMBO projects $Ay$ onto it before evaluating (§3, Figure 3):

$$
g(y) = f\big(p_{\mathcal X}(Ay)\big), \qquad p_{\mathcal X}(z) = \operatorname*{arg\,min}_{u \in \mathcal X} \lVert u - z \rVert_2,
$$

which for a box clips each coordinate into $[-1, 1]$.

**The latent box (Theorem 3, p. 9).** $\mathcal Y$ must hold a preimage of the optimum yet stay small enough to search.
Theorem 3 bounds the preimage's length with probability $1 - \epsilon$; a simulation with 10,000 Gaussian matrices
found $\lVert B^{-1}x \rVert_\infty < \frac{1}{\epsilon}\max\{\log d_e, 1\}$, and with $\epsilon = \log(d)/\sqrt d$ the
paper takes

$$
\mathcal Y = [-\sqrt d, \sqrt d\,]^d.
$$

The box still misses the optimum with some probability $\delta$. Two remedies (§3.1): $k$ independent embeddings run
interleaved, which all miss with probability $\delta^k$, or a larger $d$, which holds more $d_e$-dimensional embeddings
but gives the Gaussian process more dimensions to learn.

**The Gaussian process (§3.2).** The kernel is squared exponential with one length scale $\ell$ (Definition 7). The
*low-dimensional kernel* compares latent points,

$$
k^{d}_{\ell}\big(y^{(1)}, y^{(2)}\big) = \exp\!\Big(-\frac{\lVert y^{(1)} - y^{(2)} \rVert^2}{2\ell^2}\Big),
$$

the *high-dimensional kernel* the points they project to, $p_{\mathcal X}(Ay^{(1)})$ and $p_{\mathcal X}(Ay^{(2)})$, so
it fits the Gaussian process in $D$ dimensions; it also takes categorical parameters, through
$\exp\!\big(-\frac{\lambda}{2}h^2\big)$ with $h$ the Hamming distance between the rounded projections. The
low-dimensional kernel is the cheaper, but it "may waste time exploring" where far-apart $y$ project onto nearby
points of the box's boundary; the high-dimensional one measures distances in $\mathcal X$ and "is not affected by this
problem".

**The acquisition and the length scale (§2, §3.3, Algorithm 3).** The acquisition is expected improvement, maximized
over $\mathcal Y$ by both DIRECT and CMA-ES, the better result taken. The length scale maximizes the marginal
likelihood within $[L, U] = [0.01, 50]$ and is refitted every 20 steps. When the posterior standard deviation at the
chosen point stays below $t_\sigma = 0.002$ for five steps in a row, the search is taken to exploit too much, and the
upper bound shrinks before the refit:

$$
U \leftarrow \max(0.9\,\ell, L).
$$

A shorter length scale keeps expected improvement's convergence guarantee (Bull 2011); the rule errs on that side.

**Invariances (Theorems 4 and 6).** Parameters that do nothing change nothing (Theorem 4: their rows of $A$ never
reach $f$), and rotating the objective changes nothing in distribution (Lemma 5, Theorem 6: $RA$ is again a Gaussian
matrix), so REMBO needs the important directions to be neither few among $D$ nor aligned with the axes.

The paper's experiments (§4) hide the Branin function ($d_e = 2$) among $D = 25$ parameters (Table 1:
$d \in \{2, 4, 6\}$ and $k$ from 1 to 10, 500 evaluations, 50 runs; $d = 2$ with $k = 4$ ends best, at a mean gap of
0.0001, and 13 of 50 single $d = 2$ embeddings missed the optimum) and among $D = 10^9$ (Figure 4: standard Bayesian
optimization "merely tying with random search" with 25 parameters, REMBO unaffected by rotating the objective or by a
billion parameters); then a discrete Branin (§4.3), lpsolve's 47 discrete parameters (§4.4: REMBO with $d = 5$ and SMAC
best), and a 14-parameter random forest (§4.5: standard Bayesian optimization ahead of REMBO there).

## REMBO in OptunaSharp

`RandomEmbeddingSampler` runs REMBO in Optuna's ask-and-tell loop, one trial at a time. On a trial's first parameter
it picks the trial's embedding (the trial number mod $k$, so the $k$ embeddings take turns), proposes one latent point
$y$ for it, and maps every float and integer parameter from that point: the parameter's coordinate $A_i \cdot y$,
clipped into $[-1, 1]$ and mapped onto the parameter's range with its step and log scale. A parameter's row $A_i$ is
$d$ standard normal draws from a stream seeded by the sampler's seed, the embedding and the parameter's name, so the
matrix is never stored and grows as parameters appear. The latent point is saved in the trial's system attribute
`"rembo:latent"`, and each proposal fits the Gaussian process to its embedding's finished trials read back from the
study, so a study resumed from storage continues; Algorithm 3's bound and counters live in memory and start again
(at $U = 50$) in a new process. Trials of the same embedding still running join the Gaussian process at the worst
value seen (a constant liar), so parallel workers get different points.

<!-- from: examples/methods/rembo/RemboAllocations.cs (the time and memory of a 500-trial run); run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboAllocations.cs -->
The default optimizer is the paper's (`RemboGpProposer`): 10 uniform latent points per embedding, then a
squared-exponential Gaussian process with one length scale, expected improvement maximized by DIRECT and CMA-ES (1,500
evaluations each), and Algorithm 3 with the paper's constants. `kernel: RandomEmbeddingKernel.HighDimensional` switches
to the high-dimensional kernel, which also embeds categorical parameters; under the default kernel they, and
single-valued parameters, go to the independent sampler. An `innerSampler` replaces the paper's optimizer with any
sampler that rebuilds its state from a study's trials, run over a private in-memory study of the latent points.
Single-objective only. A study of 500 trials with one 4-D embedding takes about two minutes on one core, and on the
way it allocates about 55 GB of short-lived memory and runs over 4,000 full garbage collections (paper audit PA-62).

It is checked by its behaviour: REMBO is not in Optuna, and no reference implementation draws the same numbers.
`RandomEmbeddingProjectionTests` checks the matrix (seeded, standard normal, stable by name), the box and the clipping,
the mapping onto each parameter and the round robin; `RandomEmbeddingSamplerTests` checks convergence, bounds, mixed
parameter kinds, both kernels and reproducibility; `RandomEmbeddingClaimsTests` checks the paper's results on this
code: the embedded optimum reachable (Theorem 2), the box catching it more often as $d$ grows (Theorem 3) and as $k$
grows (§3.1), an identical trajectory for 2 and 30 parameters (Theorem 4, exact here because rows are seeded by name),
the rotation identity (Lemma 5), and two latent points that clip to one point being one point to the
high-dimensional kernel (§3.2). Two `[OpenBugs]` tests record that the optimizer can propose a point already evaluated
(Differences, below).

The example hides the Branin function at two of 25 parameters, `x3` and `x17`, each on $[-1, 1]$ and rescaled to
Branin's box as the authors' code does, and runs REMBO with Table 1's best setting, $d = 2$ and four embeddings:

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var sampler = new RandomEmbeddingSampler(
    nEmbeddingDims: 2, nEmbeddings: 4, seed: 0);
var study = Optuna.CreateStudy(sampler: sampler);
study.Optimize(t =>
{
    var x = new double[25];
    for (int i = 0; i < 25; i++) x[i] = t.SuggestFloat($"x{i}", -1, 1);
    // Branin at x3 and x17, rescaled to [-5, 10] x [0, 15]
    double a = -5 + (x[3] + 1) / 2 * 15, b = (x[17] + 1) / 2 * 15;
    double s = b - 5.1 / (4 * Math.PI * Math.PI) * a * a + 5 / Math.PI * a - 6;
    return s * s + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(a) + 10;
}, nTrials: 200);
Console.WriteLine($"best value after 200 trials: {study.BestValue:F4}");
Console.WriteLine("Branin's minimum: 0.3979");
```

<!-- from: examples/methods/rembo/RemboExample.cs; run: dotnet run -c Release examples/methods/rembo/RemboExample.cs -->
```text
best value after 200 trials: 0.3989
Branin's minimum: 0.3979
```

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp (`RandomEmbeddingSampler`) | Note |
|---|---|---|---|
| Embedding dimension $d$ | at least $d_e$ (Theorem 2); 2, 4 and 6 in Table 1, 5 for lpsolve (§4.4), 3 for the random forest (§4.5) | `nEmbeddingDims`: required | a guess of $d_e$; there is no default |
| Interleaved embeddings $k$ | 1 to 10 (Table 1), 4 in §4.4 and §4.5 | `nEmbeddings` = 1 | Table 1's best is $d = 2$ with $k = 4$ |
| Latent box $\mathcal Y$ | $[-\sqrt d, \sqrt d\,]^d$ (p. 9) | the same | the authors' code: $[-s, s]^d$ with $s = \max(1.5 \log d, 1)$ in the Branin demo |
| Embedding matrix $A$ | $D \times d$, independent $N(0, 1)$ entries (Theorem 2) | the same, one row per parameter from a stream seeded by its name | |
| What is evaluated | $f(Ay)$ (Algorithm 2); $f(p_{\mathcal X}(Ay))$ when $f$ cannot be evaluated outside the box (§3) | always $f(p_{\mathcal X}(Ay))$ | a parameter stays within its range; the authors' Branin demo evaluates $f(Ay)$ |
| Kernel | squared exponential, one length scale (Definition 7), low- or high-dimensional (§3.2) | `kernel` = `LowDimensional` | §4.3 to §4.5 use the high-dimensional one |
| Acquisition | expected improvement (§2), maximized by DIRECT and CMA-ES, the better taken (§3.3) | log expected improvement, by DIRECT and CMA-ES with 1,500 evaluations each | the authors' code: UCB, by DIRECT (500 evaluations) and a bounded Nelder–Mead (800) |
| Length scale | maximum marginal likelihood on $[0.01, 50]$ by DIRECT and CMA-ES, refitted every 20 steps; $U \leftarrow \max(0.9\ell, L)$ after 5 steps with $\sigma < 0.002$ (Algorithm 3) | the same; DIRECT and CMA-ES with 200 evaluations each | the authors' code: DIRECT alone (400), and a step counts as exploiting when $\sigma \le 2 \times 10^{-5}$ |
| Mean, amplitude, noise | a zero mean (§2); the rest not given | a zero mean on standardized values, the amplitude profiled out for each $\ell$, a nugget of $10^{-6}$ (raised until the Cholesky factorization succeeds) | the authors' code: raw values, amplitude 1, noise $10^{-10}$ |
| Initial design | none: $\mathcal D_0 = \emptyset$ (Algorithm 2) | `nStartupTrials` = 10 uniform latent points per embedding | the authors' Branin demo starts from the centre, one point |
| Categorical scale $\lambda$ | in $\exp(-\frac{\lambda}{2}h^2)$ (§3.2), not given | fitted on $[0.01, 50]$ with $\ell$ | the high-dimensional kernel only |
| `innerSampler` | — | null: the paper's optimizer | any sampler that rebuilds its state from trials |
| `independentSampler` | — | `RandomSampler` | categorical and single-valued parameters under the default kernel |
| `seed` | — | null | |

## What our runs show

We reran the paper's Branin experiment (§4.2) twice. **In a study** (`RemboRuns.cs`): 25 parameters on $[-1, 1]$, the
box the paper rescales every problem to; the objective is Branin at two of them, chosen per run by a random
permutation as in the paper and rescaled to Branin's box $[-5, 10] \times [0, 15]$ as the authors' code rescales it;
the other 23 do nothing. The rotated problem first rotates the 25 values by a random orthogonal matrix and reads
Branin at two coordinates of the result. 500 trials, 10 runs (seeds 0 to 9), against OptunaSharp's GP-BO
(`GPSampler`, its defaults) and random search. **On REMBO's own optimizer** (`RemboProjection.cs`): the paper's whole
Table 1, $d \in \{2, 4, 6\}$ and $k \in \{1, 2, 4, 5, 10\}$, with the paper's 50 runs. The program drives
`RemboGpProposer` trial by trial as the sampler does, so with the projection its runs are the study's runs (the 150
runs both programs made agree at every 10th evaluation, exactly), and it reads the objective three ways over the same
embeddings: at the clipped $p_{\mathcal X}(Ay)$, as every study reads it; at the unclipped $Ay$, as the authors' Branin
demo reads it (`testBranin.m`, `branin.m`); and at $p_{\mathcal X}(Ay)$ plus 100 times the squared distance of $Ay$'s
two coordinates outside the box, which keeps the clipped problem's minimizers and removes only its flat faces (the
unclipped Branin has more minimizers: its minimum recurs at $x_1 = -3\pi$ and $5\pi$, outside its box). The optimality
gap is the best value found minus Branin's minimum, 0.397887.

<!-- from: examples/methods/rembo/RemboProjection.cs; run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- rembo-projection.csv (about 2 h 30 min as 16 single-worker processes, --shard; add --from-csv before the CSV to reprint the tables) -->
**Table 1 on REMBO's own optimizer: the optimality gap after 500 evaluations**, mean ± standard
deviation of 50 runs (the paper's statistics), the low-dimensional kernel; the paper's numbers beside

| k | d | The paper | Without the projection | With a slope outside | With the projection (a study) |
|---|---|---|---|---|---|
| 10 | 2 | 2.2e−3 ± 3.5e−3 | 5.64e−3 ± 0.0233 | 3.32e−3 ± 0.0118 | 9.73e−3 ± 0.0473 |
| 5 | 2 | 4e−4 ± 1.1e−3 | 9.34e−4 ± 2.58e−3 | 2.74e−3 ± 0.0125 | 0.0115 ± 0.0507 |
| 4 | 2 | 1e−4 ± 3e−4 | 7.72e−4 ± 1.67e−3 | 9.17e−3 ± 0.0516 | 0.011 ± 0.0537 |
| 2 | 2 | 0.151 ± 0.915 | 0.0967 ± 0.455 | 0.102 ± 0.46 | 0.16 ± 0.531 |
| 1 | 2 | 0.741 ± 1.9 | 1.15 ± 3.61 | 1.35 ± 3.79 | 1.33 ± 3.78 |
| 10 | 4 | 0.155 ± 0.16 | 0.38 ± 0.392 | 0.27 ± 0.286 | 0.523 ± 0.545 |
| 5 | 4 | 0.0908 ± 0.125 | 0.232 ± 0.333 | 0.168 ± 0.164 | 0.62 ± 0.533 |
| 4 | 4 | 0.0654 ± 0.0877 | 0.181 ± 0.26 | 0.135 ± 0.156 | 0.744 ± 0.581 |
| 2 | 4 | 0.0309 ± 0.0687 | 0.0558 ± 0.0656 | 0.0819 ± 0.106 | 0.741 ± 0.601 |
| 1 | 4 | 0.0143 ± 0.0406 | 0.0299 ± 0.0452 | 0.0782 ± 0.127 | 0.55 ± 0.518 |
| 10 | 6 | 0.486 ± 0.477 | 0.796 ± 0.775 | 0.718 ± 0.749 | 0.858 ± 0.522 |
| 5 | 6 | 0.259 ± 0.37 | 0.723 ± 0.569 | 0.305 ± 0.278 | 0.86 ± 0.546 |
| 4 | 6 | 0.338 ± 0.317 | 0.742 ± 0.516 | 0.274 ± 0.254 | 1.04 ± 0.568 |
| 2 | 6 | 0.164 ± 0.188 | 0.491 ± 0.428 | 0.168 ± 0.382 | 1.21 ± 0.527 |
| 1 | 6 | 0.114 ± 0.12 | 0.355 ± 0.357 | 0.0669 ± 0.0898 | 1.29 ± 0.486 |

<!-- from: examples/methods/rembo/RemboProjection.cs; run: as above -->
**Runs within 0.01 of the minimum after 500 evaluations**, of 50, and the median number of the
500 evaluations that fall outside the box in both of Branin's coordinates

| k | d | Without the projection | With a slope outside | With the projection (a study) |
|---|---|---|---|---|
| 10 | 2 | 47; 56.5 outside | 48; 46 outside | 45; 85 outside |
| 5 | 2 | 48; 50 outside | 48; 44 outside | 44; 83.5 outside |
| 4 | 2 | 50; 48.5 outside | 47; 38.5 outside | 44; 79 outside |
| 2 | 2 | 44; 47.5 outside | 45; 40 outside | 42; 66 outside |
| 1 | 2 | 37; 17.5 outside | 37; 13.5 outside | 36; 14 outside |
| 10 | 4 | 3; 175 outside | 2; 125.5 outside | 1; 232.5 outside |
| 5 | 4 | 6; 169 outside | 5; 94 outside | 0; 254 outside |
| 4 | 4 | 4; 167 outside | 4; 89 outside | 0; 257 outside |
| 2 | 4 | 13; 153 outside | 10; 78.5 outside | 1; 261.5 outside |
| 1 | 4 | 21; 126.5 outside | 11; 81 outside | 2; 267 outside |
| 10 | 6 | 1; 241.5 outside | 0; 195.5 outside | 1; 304.5 outside |
| 5 | 6 | 1; 231.5 outside | 2; 128 outside | 1; 323.5 outside |
| 4 | 6 | 1; 224 outside | 1; 105 outside | 0; 326.5 outside |
| 2 | 6 | 0; 210 outside | 6; 70 outside | 0; 349.5 outside |
| 1 | 6 | 4; 183.5 outside | 12; 48 outside | 0; 370 outside |

<!-- from: examples/methods/rembo/RemboProjection.cs; run: as above -->
**The two kernels with the projection**, the optimality gap after 100, 250 and 500 evaluations, median
(interquartile range) of the first 10 runs; ▲ / ▼: the high-dimensional kernel significantly better / worse than
the low-dimensional one on the same runs (two-sided rank-sum test, p < 0.05)

| d | k | Kernel | 100 evaluations | 250 evaluations | 500 evaluations | Within 0.01 |
|---|---|---|---|---|---|---|
| 2 | 1 | low‑dimensional | 0.808 (1.12) | 8.24e−3 (0.0239) | 2.13e−4 (7.15e−4) | 8 of 10 |
| 2 | 1 | high‑dimensional | 0.0152 (0.0794) | 2.37e−4 (7.28e−4) | 1.19e−4 (7.24e−4) | 8 of 10 |
| 2 | 4 | low‑dimensional | 0.185 (0.67) | 1e−3 (0.0281) | 2.23e−4 (2.39e−3) | 9 of 10 |
| 2 | 4 | high‑dimensional | 0.165 (0.323) | 1.45e−3 (5.93e−3) | 1.38e−4 (2.19e−4) | 9 of 10 |
| 4 | 1 | low‑dimensional | 1.68 (1.22) | 1.56 (0.77) | 0.646 (1.23) | 0 of 10 |
| 4 | 1 | high‑dimensional | 1.55 (0.226) | 1.21 (0.808) | 0.797 (1.24) | 1 of 10 |
| 4 | 4 | low‑dimensional | 1.55 (0.859) | 1.55 (0.538) | 0.955 (0.862) | 0 of 10 |
| 4 | 4 | high‑dimensional | 1.34 (1.1) | 0.993 (0.917) | 0.794 (0.895) | 0 of 10 |
| 6 | 1 | low‑dimensional | 2.2 (1.31) | 1.55 (0.395) | 1.55 (0.081) | 0 of 10 |
| 6 | 1 | high‑dimensional | 3.89 (2.4) ▼ | 3.89 (2.4) ▼ | 1.95 (1.78) | 0 of 10 |
| 6 | 4 | low‑dimensional | 1.55 (1.03) | 1.55 (0.0123) | 1.55 (0.951) | 0 of 10 |
| 6 | 4 | high‑dimensional | 2.4 (3.06) | 1.47 (2.05) | 1.23 (1.19) | 0 of 10 |

<!-- from: examples/methods/rembo/RemboProjection.cs; run: as above -->
**Box capture with d = 2 and one embedding:** 36 of 50 boxes Y hold a preimage of one of Branin's
three minimizers (the paper: 37 of 50); with the projection, 35 of those 36 runs and 1 of the other
14 end within 0.01 of the minimum

<!-- from: examples/methods/rembo/RemboRuns.cs; run: OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboRuns.cs -- rembo-runs.csv (about 2 h 30 min at 16 parallel runs; add --from-csv before the CSV to reprint the tables) -->
**Figure 4: the optimality gap**, median (interquartile range) of the runs after 100, 250 and 500 trials,
and how many of the runs end within 0.01 of the minimum. ↑ / ↓: a lower / higher gap than REMBO d = 2, k = 4
by the two-sided rank-sum test (α = 0.05), ≈: no significant difference

| Problem | Way | 100 trials | 250 trials | 500 trials | Within 0.01 |
|---|---|---|---|---|---|
| D = 25 | REMBO d = 2, k = 4 | 0.185 (0.67) | 1e−3 (0.0281) | 2.23e−4 (2.39e−3) | 9 of 10 |
| D = 25 | REMBO d = 4, k = 1 | 1.68 (1.22) ↓ | 1.56 (0.77) ↓ | 0.646 (1.23) ↓ | 0 of 10 |
| D = 25 | GP‑BO | 0.0166 (0.022) ↑ | 5.31e−4 (1.41e−3) ≈ | 6.63e−5 (1.39e−4) ≈ | 10 of 10 |
| D = 25 | Random | 0.545 (0.499) ≈ | 0.187 (0.357) ↓ | 0.109 (0.12) ↓ | 1 of 10 |
| D = 25, rotated | REMBO d = 2, k = 4 | 0.14 (0.129) | 1.61e−3 (0.0168) | 5.55e−4 (5.61e−4) | 9 of 10 |
| D = 25, rotated | REMBO d = 4, k = 1 | 0.131 (0.285) ≈ | 0.0654 (0.0664) ↓ | 0.0244 (0.0629) ↓ | 1 of 10 |
| D = 25, rotated | GP‑BO | 0.287 (0.586) ≈ | 0.0689 (0.0615) ↓ | 0.0511 (0.0538) ↓ | 2 of 10 |
| D = 25, rotated | Random | 0.446 (0.788) ↓ | 0.287 (0.593) ↓ | 0.116 (0.408) ↓ | 2 of 10 |

**Table 1 with $d = 2$ (§4.2).** Confirmed in kind. With an embedding of Branin's effective dimension the projection
hardly matters, and the gap falls with $k$ as the paper's does: one embedding ends within 0.01 in 36 to 37 of 50 runs,
four in 44 to 50. One embedding fails where its box misses Branin's three minimizers, which happens in 14 of our 50
runs (the paper: 13): 35 of the 36 runs whose box holds a minimizer end within 0.01, and 1 of the other 14. The means
at $k = 4$ and 5 come out 2 to 110 times the paper's, set by the few runs of 50 that end above 0.01.

**Table 1 with $d = 4$ and $6$ (§4.2).** Contradicted in a study; reproduced for $d = 4$ without the projection. With
the projection, which a study cannot leave out, the mean gap is 0.52 to 0.74 at $d = 4$ and 0.86 to 1.29 at $d = 6$
for every $k$, and 0 to 2 of 50 runs end within 0.01; the paper reports 0.014 to 0.49. Read at the unclipped $Ay$, as
the authors' code reads Branin, $d = 4$ ends at 0.03 to 0.38 in the paper's order (one embedding best, the gap growing
with $k$: 0.0299 at $k = 1$ against the paper's 0.0143), and $d = 6$ at one and a half to three times the paper's means
(0.355 at $k = 1$ against 0.114).

**The low-dimensional kernel's waste (§3.2).** Confirmed, and with the projection it decides the result. With one 4-D
embedding a median of 267 of the 500 evaluations land outside the box in both of Branin's coordinates, where the
clipped objective is the value at one of the box's four corners; with $d = 6$, 370. The slope outside the box, which
changes nothing but those flat faces, cuts that to 81 and 48 and the mean gap to 0.0782 and 0.0669, below the
unclipped objective's at $d = 6$.

**The high-dimensional kernel (§3.2).** Not a remedy here. The paper's high-dimensional kernel "is not affected by this
problem", but with the projection it ends no better than the low-dimensional one (one 4-D embedding: 0.797, 1 of 10
runs within 0.01; 6-D: 1.95, none), and with $d = 6$ and one embedding it is significantly worse after 100 and 250
evaluations. Two latent points that clip to the same corner of Branin's box still differ in the 23 parameters that do
nothing, and one length scale shared by all 25 cannot set them aside, which fits these numbers. With $d = 2$ both
kernels end level.

**Standard Bayesian optimization at $D = 25$ (Figure 4).** Contradicted for OptunaSharp's GP-BO. The paper's standard
Bayesian optimization ends "merely tying with random search" at $D = 25$; `GPSampler`, with one length scale per
parameter, ends at the lowest median of all (6.63e−5, all 10 runs within 0.01), level with REMBO ($d = 2$, $k = 4$)
after 250 and 500 trials and ahead of it after 100. Rotating the objective takes away the two axes its length scales
find: there it ends at 0.0511 (2 of 10 runs), significantly behind REMBO after 250 and 500 trials.

**Rotation (Figure 4, Theorem 6).** Confirmed for $d = 2$: REMBO with four embeddings ends at 5.55e−4 rotated and
2.23e−4 unrotated, 9 of 10 runs within 0.01 both times. With $d = 4$ the rotated problem goes better than the plain one
(0.0244 against 0.646): the rotation mixes all 25 parameters into Branin's two coordinates, so clipping some of them no
longer flattens the objective. Theorem 6 is about $f(Ay)$; with the projection, a rotated objective is a different
problem.

## Differences from the paper

- **The box projection, always (paper audit PA-54).** Algorithm 2 evaluates $f(Ay)$; the paper projects onto the box
  when $f$ "can often not be evaluated outside of $\mathcal X$" (§3), and the authors' Branin demo evaluates Branin at
  $Ay$ itself. A study's parameters must stay within their ranges, so `RandomEmbeddingSampler` always evaluates
  $f(p_{\mathcal X}(Ay))$. Effect: with $d$ above the effective dimension, most evaluations land on the box's flat faces
  and the low-dimensional kernel keeps returning to them; on Branin among 25 parameters $d = 4$ ends at a mean gap of
  0.52 to 0.74 and $d = 6$ at 0.86 to 1.29, where the unclipped objective gives 0.03 to 0.38 and 0.36 to 0.80. Keep $d$
  at your guess of the effective dimension and raise $k$; the high-dimensional kernel does not cure it.
- **The initial points (PA-58).** Algorithm 2 starts with no data ($\mathcal D_0 = \emptyset$, line 3); the authors'
  demo starts from the centre of $\mathcal Y$. Each embedding here starts with 10 uniform latent points
  (`nStartupTrials`), so with $k = 10$ and 500 trials a fifth of the budget is random.
- **The Gaussian process and the acquisition (PA-59).** The paper gives a zero mean (§2) and no amplitude or noise.
  OptunaSharp standardizes the values, profiles the amplitude out for each length scale and adds a nugget of
  $10^{-6}$, raised until the Cholesky factorization succeeds. It maximizes the logarithm of expected improvement,
  which has the same maximizer wherever expected improvement is positive, with 1,500 DIRECT and 1,500 CMA-ES
  evaluations per trial; the paper reports "tens of thousands" (§3.3).
- **Points evaluated twice (PA-60).** With a noise-free Gaussian process, expected improvement is zero at a point
  already evaluated. Here the nugget leaves the incumbent a small posterior deviation, DIRECT and CMA-ES can hand its
  own latent point back, and other latent points clip to a corner already evaluated:
  `RandomEmbeddingSamplerTests.Optimize_OneWorker_EvaluatesNoPointTwice` and
  `SamplerParallelReadTests.Optimize_SixteenWorkers_Rembo_EvaluatesNoPointTwice` record it as open bugs.
- **The embedding matrix.** The paper draws one $D \times d$ matrix; OptunaSharp draws each parameter's row from a
  stream seeded by its name. The distribution is the same, the matrix is never stored, and Theorem 4 holds exactly:
  identical trajectories, not equal ones in distribution.
- **Algorithm 3 across processes.** The bound $U$ and the counters live in memory; a study resumed in a new process
  refits from its stored trials with $U = 50$.
- **Parallel workers.** The paper evaluates one point at a time; a study's running trials of an embedding join the
  model at the worst value seen, so concurrent asks get different points.
- **The categorical scale.** The paper gives no value for $\lambda$; OptunaSharp fits it with $\ell$ on $[0.01, 50]$.
- **An inner sampler.** `innerSampler` replaces the paper's optimizer by any sampler that rebuilds its state from
  trials, run over a private study of the latent points: beyond the paper.

## Relationship to the lineage

- **From [GP-BO (2012)](gp.md):** Bayesian optimization unchanged, a Gaussian process and expected improvement, run
  over the latent box instead of the parameters; REMBO's Gaussian process is its own squared-exponential one with a
  single length scale, where GP-BO's is Matérn-5/2 with one length scale per parameter, which is what finds the two
  axes of the unrotated Branin above.
- **Beside [TuRBO (2019)](turbo.md):** the other way to scale Bayesian optimization in OptunaSharp without assuming
  that the important directions are axes: TuRBO searches locally in all $D$ dimensions, REMBO globally in a random
  $d$-dimensional subspace.
- **Beside [SAASBO (2021)](saasbo.md):** the same assumption, that few directions matter, put as a sparse prior on the
  length scales of the parameters themselves: it finds axis-aligned structure, which REMBO does not need.

## See also

[GP-BO (2012)](gp.md) · [TuRBO (2019)](turbo.md) · [SAASBO (2021)](saasbo.md) · [CMA-ES (2001)](cma-es.md) ·
[Samplers](../samplers.md) · the [API reference](../../api/index.md)

> Based on Ziyu Wang, Frank Hutter, Masrour Zoghi, David Matheson and Nando de Freitas, “[Bayesian Optimization in a Billion Dimensions via Random Embeddings](https://doi.org/10.1613/jair.4806)”, Journal of Artificial Intelligence Research 55 (2016) 361–387: random embeddings and the box (§3, Theorems 2–4 and 6, Algorithm 2), the kernels (§3.2), the length-scale rule (§3.3, Algorithm 3), and the Branin experiments (§4.2).
