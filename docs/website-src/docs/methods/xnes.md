---
title: "xNES (2014)"
description: "A full covariance adapted by natural-gradient steps through a matrix exponential: the rotation-invariant member of the natural evolution strategies"
---

# xNES (2014)

<p class="os-article-sub">A full covariance adapted by natural-gradient steps through a matrix exponential: the rotation-invariant member of the natural evolution strategies</p>

<p class="os-article-source">Wierstra et al., <a href="https://jmlr.org/papers/v15/wierstra14a.html">Natural Evolution Strategies</a>, JMLR 15 (2014): exponential NES, §3.4, Algorithm 5</p>

<!-- from: examples/methods/xnes/XnesBoxCheck.cs, examples/methods/xnes/draw_xnes.py; run: dotnet run -c Release examples/methods/xnes/XnesBoxCheck.cs -- xnes-box.csv && python -I examples/methods/xnes/draw_xnes.py xnes-box.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/xnes/xnes-box.png" title="Open the full-size picture"><img src="~/images/methods/xnes/xnes-box.png" alt="xNES on a separable and a rotated ellipsoid, 10 dimensions, with and without the box"></a><figcaption>xNES on a separable and a rotated ellipsoid, 10 dimensions: without the box the two curves nearly coincide, which is the paper's rotation invariance; clamped to the box, as <code>XnesSampler</code> runs today, both stall. The median of 10 seeds, the band the middle half (this page's runs, below).</figcaption></figure>

xNES is the full-covariance member of the [natural evolution strategies](https://en.wikipedia.org/wiki/Natural_evolution_strategy)
(NES), next to the mean-only [OpenAI-ES](openai-es.md) and the diagonal [SNES](snes.md). It adapts a Gaussian
$\mathcal{N}(\mu, \sigma^2 B^\top B)$ and is invariant to translations and rotations of the search space, the NES
closest to [CMA-ES](cma-es.md)'s rank-$\mu$ update. In OptunaSharp today it stalls on ill-conditioned problems inside
the search box, so `CmaEsSampler` is the full-covariance sampler to use until that is fixed
([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-6).

## The idea

NES climbs the expected fitness along its natural gradient (§2.3) and ranks samples by the utilities of §3.1, as the
[SNES](snes.md) page shows. For a full covariance the natural gradient is costly in general: the Fisher matrix has
$O(d^4)$ entries and inverting it costs $O(d^6)$. §3.3.1 avoids it with local "natural" coordinates in which the
current distribution is the standard normal; there the Fisher matrix of a Gaussian is the identity, so the plain
gradient is the natural one, at $O(d^3)$ per update. xNES writes the covariance factor as $A = \sigma B$: a step size $\sigma > 0$ and a shape $B$ with
$\det B = 1$, each with its own learning rate (§3.4). One generation of Algorithm 5, with the samples sorted by
fitness, best first:

$$
\begin{aligned}
s_k &\sim \mathcal{N}(0, I), \qquad z_k = \mu + \sigma B^\top s_k, \qquad k = 1, \dots, \lambda \\
\nabla_\delta J &= \sum_{k=1}^{\lambda} u_k\, s_k, \qquad
\nabla_M J = \sum_{k=1}^{\lambda} u_k \left(s_k s_k^\top - I\right) \\
\nabla_\sigma J &= \operatorname{tr}(\nabla_M J)/d, \qquad \nabla_B J = \nabla_M J - \nabla_\sigma J \cdot I \\
\mu &\leftarrow \mu + \eta_\delta\, \sigma B\, \nabla_\delta J, \qquad
\sigma \leftarrow \sigma \exp\left(\frac{\eta_\sigma}{2} \nabla_\sigma J\right), \qquad
B \leftarrow B \exp\left(\frac{\eta_B}{2} \nabla_B J\right)
\end{aligned}
$$

The trace of $\nabla_M J$ moves the scale and the traceless rest moves the shape, so the two adapt separately. The
shape moves by the matrix exponential of a symmetric matrix, which maps the symmetric matrices onto the positive
definite ones, so the covariance stays positive definite whatever the step (§3.3.1). The defaults (Table 1, §5.1) are
$\lambda = 4 + \lfloor 3 \ln d \rfloor$, $\eta_\mu = 1$ and $\eta_\sigma = \eta_B = (9 + 3 \ln d)/(5 d \sqrt{d})$.

To first order the exponential update is CMA-ES's rank-$\mu$ update (§4). The differences: xNES has no evolution
paths, its covariance update is multiplicative where CMA-ES's is additive, and its mean, scale and shape all follow
from one principle. The paper reports xNES among the best algorithms of BBOB 2009 once the budget passes about
$100 d$ evaluations, and xNES with adaptation sampling close to BIPOP-CMA-ES, better on 6 functions and worse on 18
(§5.2). On a neuroevolution task SNES overtakes it as the dimension grows (§5.3).

## xNES in OptunaSharp

`XnesSampler` runs Algorithm 5 inside Optuna's ask-and-tell loop. Float and integer parameters form the evolved
space, transformed into the unit box; categorical and single-valued ones go to the independent sampler. Each
candidate is clamped into the box and snapped to its grid before the trial evaluates it, and the optimizer is told
the drawn point (QA-91). The state, with its $d \times d$ matrix $B$, travels in the trials' system attributes, split
into chunks when it exceeds the storage limit, so a study resumes from its storage. The matrix exponential comes
from an eigendecomposition, $\exp(Q \Lambda Q^\top) = Q \exp(\Lambda) Q^\top$, on the OpenBLAS-backed `eigh`, and
the tell recovers each member's noise from its point with `solve`, $s = (\sigma B)^{-1}(x - \mu)$. xNES has no Optuna
counterpart; it is validated by convergence
(`XnesSamplerTests`) and by robustness tests on bounded problems (`Run3SamplerRobustnessBugTests`), and the paper
audit compared its update with Algorithm 5 line by line (the differences are below). Every draw comes from NumPy's
MT19937 stream, so a seeded study replays exactly.

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new XnesSampler(seed: 1));
study.Optimize(t =>
{
    double x = t.SuggestFloat("x", -5, 5);
    double y = t.SuggestFloat("y", -5, 5);
    return Math.Pow(1 - x, 2) + 100 * Math.Pow(y - x * x, 2);
}, nTrials: 1000);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best x, y:  {study.BestParams["x"]:G6}, {study.BestParams["y"]:G6}");
```

<!-- from: examples/methods/xnes/XnesExample.cs; run: dotnet run -c Release examples/methods/xnes/XnesExample.cs -->
```text
Best value: 2.06758E-16
Best x, y:  1, 1
```

<!-- from: examples/methods/xnes/XnesStallRate.cs (its "Stalled seeds, XnesSampler" line); run: dotnet run -c Release examples/methods/xnes/XnesStallRate.cs -->
The example uses seed 1 because seed 42, the seed of the other examples, is one of the 18 seeds in 100 that stall on
this problem (see "What our runs show"). The constructor takes the paper's parameters, `sigma`, `etaMu`, `etaSigma`,
`etaB` and `popsize` (`null` takes the Table 1 value), plus the shared `nStartupTrials`, `independentSampler` and
`warnIndependentSampling`.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Population $\lambda$ | $4 + \lfloor 3 \ln d \rfloor$ (Table 1) | `popsize: null` → the same formula | the same; 10 at $d = 10$ |
| Mean learning rate $\eta_\mu$ | 1 (Table 1) | `etaMu: 1.0` | the same |
| Scale and shape learning rates $\eta_\sigma = \eta_B$ | $(9 + 3 \ln d)/(5 d \sqrt{d})$ (Table 1) | `etaSigma: null`, `etaB: null` → the same formula | the same; 0.101 at $d = 10$, 0.783 at $d = 2$ |
| Utilities $u_k$ | §3.1, Table 1 | the same formula | the same |
| Initial distribution | an input $\Sigma = A^\top A$; $\sigma = \sqrt[d]{\lvert\det A\rvert}$, $B = A/\sigma$ (Algorithm 5) | the box centre, `sigma: 0.3` of the box width, $B = I$ | the paper gives no default |
| Adaptation sampling | optional (xNES-as, §3.2: $c' = 1/10$) | not implemented | see "Differences" |
| Restart | in the experiments, when $\sqrt[d]{\det \Sigma} < 10^{-20}$ (§5.2) | none | see "Differences" |
| First trial | — | `nStartupTrials: 1`, drawn by the independent sampler | Optuna's loop |

## What our runs show

**Rotation invariance.** The paper's xNES is invariant to translations and rotations of the search space (§6). We
ran the optimizer behind `XnesSampler` directly, from the sampler's own start, on the separable and the rotated
ellipsoid of the [SNES](snes.md) page (condition number $10^6$, $d = 10$), seeds 0 to 9, three ways: without the box,
as in the paper; clamped to the unit box and told the drawn point, as `XnesSampler` does since QA-91; and clamped and
told the clamped point, as it did before.

<!-- from: examples/methods/xnes/XnesBoxCheck.cs; run: dotnet run -c Release examples/methods/xnes/XnesBoxCheck.cs -->
**Separable ellipsoid**, d = 10, 10 seeds, XnesOptimizer: median best value [interquartile range]

| Mode | 2,000 evaluations | 5,000 evaluations | 20,000 evaluations | Steps dropped |
|---|---|---|---|---|
| no box | 650 [491, 828] | 0.0253 [0.0192, 0.037] | 3.15e−23 [2.09e−23, 4.42e−23] | 0 of 20,000 |
| clamp, tell drawn | 2.09e3 [1.08e3, 3.1e3] | 129 [47.8, 1.91e3] | 116 [25, 1.91e3] | 0 of 20,000 |
| clamp, tell clamped | 6.78e4 [3.5e4, 6.99e4] | 4.45e4 [3.12e4, 6.93e4] | 4.45e4 [3.12e4, 6.86e4] | 17,311 of 20,000 |

**Rotated ellipsoid**, d = 10, 10 seeds, XnesOptimizer: median best value [interquartile range]

| Mode | 2,000 evaluations | 5,000 evaluations | 20,000 evaluations | Steps dropped |
|---|---|---|---|---|
| no box | 524 [417, 618] | 0.0239 [0.0186, 0.0379] | 3.4e−23 [2.29e−23, 3.81e−23] | 0 of 20,000 |
| clamp, tell drawn | 5.43e4 [4.26e4, 6.4e4] | 5.08e4 [4.06e4, 5.59e4] | 4.43e4 [3.14e4, 5.53e4] | 0 of 20,000 |
| clamp, tell clamped | 5.79e4 [4.17e4, 9.73e4] | 4.24e4 [3.4e4, 9.73e4] | 4.1e4 [2.87e4, 9.09e4] | 17,622 of 20,000 |

Without the box the claim holds exactly as stated: the separable and the rotated ellipsoid give the same numbers to
within the seeds' spread (3.15e−23 and 3.4e−23 after 20,000 evaluations). Inside the box it fails, both ways: the
shape $B$ stretches the flat directions of the ellipsoid wider than the box, so most candidates are clamped, and a
clamp moves a candidate along the steep directions as well, so the values the optimizer learns from no longer match
the points it is told. Telling the clamped point instead does not help: the noise rebuilt from it is not finite in
most generations, so most steps are dropped (the last column), the failure QA-91 fixed. Today's way drops none; it
stalls on the mismatch alone.

<!-- from: examples/methods/snes/SnesRuns.cs; run: dotnet run -c Release examples/methods/snes/SnesRuns.cs -- snes-runs.csv -->
**Against SNES and CMA-ES.** The [SNES](snes.md) page's runs include `XnesSampler` (20,000 trials, $d = 10$, seeds 0
to 9). On Rosenbrock's curved valley xNES passes SNES after about 5,000 trials (2.86 against 6.18) and reaches
8.08e−19 after 20,000, as §5.3 expects of the full covariance; `CmaEsSampler` is ahead of both at every budget
(3.48e−6 after 5,000). On the two ellipsoids `XnesSampler` stalls for the reason above (5.23e4 on the rotated one
after 20,000 trials, against `CmaEsSampler`'s 5.32e−26).

**Runs that stall.** Without restarts, a run whose distribution collapses early stays where it is. Two-dimensional
Rosenbrock, 100 seeds:

<!-- from: examples/methods/xnes/XnesStallRate.cs; run: dotnet run -c Release examples/methods/xnes/XnesStallRate.cs -->
**Rosenbrock**, d = 2, 100 seeds, 2,000 evaluations: runs that stall above 1e−6

| Run | Stalled | Median best | Worst best |
|---|---|---|---|
| XnesSampler | 18 of 100 | 0 | 10.5 |
| XnesOptimizer, no box | 9 of 100 | 7.89e−31 | 3.03 |
| CmaEsSampler | 0 of 100 | 0 | 0 |

With Table 1's defaults at $d = 2$ ($\lambda = 6$, $\eta_\sigma = \eta_B = 0.783$) the paper's algorithm converges
early in 9 of 100 runs; the paper's experiments restart such runs (§5.2), OptunaSharp does not (PA-4), and the box
doubles the rate. `CmaEsSampler`, whose step size follows an evolution path, stalls in none.

## Differences from the paper

<!-- from: examples/methods/xnes/XnesStallRate.cs (one run in ten stays stalled), examples/methods/xnes/XnesConvergedWarnings.cs (the 81 warnings); run: dotnet run -c Release examples/methods/xnes/XnesStallRate.cs && dotnet run -c Release examples/methods/xnes/XnesConvergedWarnings.cs -->
- **The box and the grids.** The paper's search space is unbounded. OptunaSharp clamps each candidate to the unit box
  and snaps integer and stepped parameters to their grids, then tells the optimizer the drawn point (since QA-91,
  2026-12-11; before, the clamped point, which produced non-finite steps). A trial enqueued with fixed parameters
  has no drawn point and is told as evaluated. On ill-conditioned problems the covariance outgrows the box and the
  run stalls ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-6).
- **$B$ in the sample.** Algorithm 5 samples with $B^\top$ but moves the mean with $B$ and the shape as
  $B \exp(\cdot)$, the two steps that belong to a sample drawn with $B$; the forms agree only when $B$ is symmetric,
  which $B \exp(\cdot)$ does not keep. OptunaSharp uses $B$ throughout, $z = \mu + \sigma B s$ and
  $\mu \leftarrow \mu + \eta_\mu \sigma B \nabla_\delta J$, as PyBrain and evosax do, so sampling, the mean step and
  the shape step use one operator (paper audit PA-8).
- **No adaptation sampling.** The learning rates stay at Table 1's values; the paper's xNES-as (§3.2), which tunes
  $\eta_\sigma$ online, is not implemented.
- **No restarts.** The paper's experiments restart a collapsed run (§5.2); OptunaSharp does not (PA-4), so about one
  run in ten on 2-D Rosenbrock stays stalled.
- **Dropped steps.** A step whose new mean, step size or shape would not be finite is skipped with a warning (QA-91).
  Once a converged run's $\sigma$ falls below the spacing of doubles near the mean, every step is skipped and every
  generation warns: 81 warnings when the example runs 2,000 trials instead of 1,000 (PA-7).
- **The start and failed values.** OptunaSharp starts from the box centre with $\sigma = 0.3$ and $B = I$, and ranks
  a NaN value last; the paper takes the start as an input and has no failed evaluations.
- **Generations over trials.** Each candidate is a trial; a generation's noise is a pure function of the seed and the
  generation number, so any trial can rebuild its row.

## Relationship to the lineage

- **To [SNES](snes.md):** SNES is xNES with the covariance restricted to its diagonal (§3.5): $O(d)$ instead of
  $O(d^3)$ per update and a $\sigma$ learning rate $d/3$ times larger, without rotation invariance.
- **To [OpenAI-ES](openai-es.md):** xNES adds the shape $B$ and the step-size update to a mean-only, isotropic
  search, and keeps the NES rank utilities.
- **To [CMA-ES](cma-es.md):** the first-order Taylor expansion of xNES's update is CMA-ES's rank-$\mu$ update (§4);
  CMA-ES adds evolution paths and updates its covariance additively.

## See also

[SNES (2014)](snes.md) · [OpenAI-ES (2017)](openai-es.md) · [CMA-ES (2001)](cma-es.md) · [VkD-CMA (2016)](vkd-cma.md) ·
[Samplers](../samplers.md) · the [API reference](../../api/index.md)

> Based on Daan Wierstra, Tom Schaul, Tobias Glasmachers, Yi Sun, Jan Peters and Jürgen Schmidhuber,
> “[Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html)”, Journal of Machine Learning Research
> 15 (2014) 949–980: exponential NES (§3.4, Algorithm 5), the natural coordinates (§3.3.1), the utilities (§3.1), the
> defaults (Table 1, §5.1), the connection to CMA-ES (§4) and the experiments (§5.2, §5.3).
