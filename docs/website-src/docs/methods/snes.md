---
title: "SNES (2014)"
description: "One mean and one step size per coordinate, adapted by natural-gradient steps: the O(d) member of the natural evolution strategies"
---

# SNES (2014)

<p class="os-article-sub">One mean and one step size per coordinate, adapted by natural-gradient steps: the O(d) member of the natural evolution strategies</p>

<p class="os-article-source">Wierstra et al., <a href="https://jmlr.org/papers/v15/wierstra14a.html">Natural Evolution Strategies</a>, JMLR 15 (2014): separable NES, §3.5, Algorithm 6</p>

<!-- from: examples/methods/snes/SnesRuns.cs, examples/methods/snes/draw_snes.py; run: dotnet run -c Release examples/methods/snes/SnesRuns.cs -- snes-runs.csv && python -I examples/methods/snes/draw_snes.py snes-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/snes/snes-runs.png" title="Open the full-size picture"><img src="~/images/methods/snes/snes-runs.png" alt="SNES, OpenAI-ES, xNES and CMA-ES on a separable ellipsoid, a rotated ellipsoid and Rosenbrock, 10 dimensions, 20,000 trials"></a><figcaption>SNES, its NES siblings and CMA-ES on three 10-dimensional problems: the median best value of 10 seeds after each trial, the band the middle half of the seeds, a value of exactly 0 drawn at 10⁻³⁰; the dotted line marks 2,000 trials (this page's runs, below).</figcaption></figure>

SNES is the diagonal member of the [natural evolution strategies](https://en.wikipedia.org/wiki/Natural_evolution_strategy)
(NES). It sits between [OpenAI-ES](openai-es.md), which adapts only a mean, and [xNES](xnes.md), which adapts a full
covariance: SNES keeps one mean and one standard deviation per coordinate. That costs $O(d)$ per sample, so it scales
to search spaces where a full covariance is too expensive, and it is exactly the right model when the coordinates do
not interact. The paper uses it for neuroevolution, where it keeps scaling to a controller with 1,120 weights.

## The idea

NES keeps a search distribution $\pi(z \mid \theta)$ and climbs its expected fitness
$J(\theta) = \mathbb{E}_\theta[f(z)]$ along the **natural** gradient $F^{-1} \nabla_\theta J$ (§2.3): the steepest
direction when the step is measured as the [Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
between the old and the new distribution, which makes the update independent of how the distribution is
parameterized. Raw fitness values are replaced by rank-based utilities (§3.1), the weights of CMA-ES shifted to sum to
zero, a built-in fitness baseline. For the $k$-th best of $\lambda$ samples:

$$
u_k = \frac{\max\left(0,\ \ln\left(\frac{\lambda}{2} + 1\right) - \ln k\right)}
           {\sum_{j=1}^{\lambda} \max\left(0,\ \ln\left(\frac{\lambda}{2} + 1\right) - \ln j\right)} - \frac{1}{\lambda}
$$

Separable NES restricts the Gaussian to a diagonal one (§3.5): a mean $\mu \in \mathbb{R}^d$ and one scale per
coordinate, $\sigma \in \mathbb{R}^d$. In the local coordinates of §3.3.1 the Fisher matrix of a Gaussian is the
identity, so the plain gradient there already is the natural one, and one generation of Algorithm 6 is:

$$
\begin{aligned}
s_k &\sim \mathcal{N}(0, I), \qquad z_k = \mu + \sigma \odot s_k, \qquad k = 1, \dots, \lambda
  \quad \text{(sorted by fitness, best first)} \\
\nabla_\mu J &= \sum_{k=1}^{\lambda} u_k\, s_k, \qquad
\nabla_\sigma J = \sum_{k=1}^{\lambda} u_k \left(s_k \odot s_k - 1\right) \\
\mu &\leftarrow \mu + \eta_\mu\, \sigma \odot \nabla_\mu J, \qquad
\sigma \leftarrow \sigma \odot \exp\left(\frac{\eta_\sigma}{2}\, \nabla_\sigma J\right)
\end{aligned}
$$

The mean moves additively, scaled by the current $\sigma$. Each coordinate's $\sigma$ moves multiplicatively through
the exponential, so it can shrink toward the optimum or grow away from it as the landscape asks. The defaults
(Table 1, §5.1) are $\lambda = 4 + \lfloor 3 \ln d \rfloor$, $\eta_\mu = 1$ and $\eta_\sigma = (3 + \ln d)/(5\sqrt{d})$:
with $d$ scale parameters instead of a full covariance's $d(d+1)/2$, SNES can afford a $\sigma$ learning rate $d/3$
times xNES's (§5.1).

The paper expects SNES to be at least as good as xNES on separable problems and considerably worse when the variables
depend on each other (§5.3). On non-Markovian double-pole balancing it matches xNES with one neuron (4 weights, about
twice as fast as the previous best, CoSyNE) and keeps scaling to 32 neurons (1,120 weights), where xNES's cubic cost
exceeds the one-hour limit per run (Figure 8).

## SNES in OptunaSharp

`SnesSampler` runs Algorithm 6 inside Optuna's ask-and-tell loop. Float and integer parameters form the evolved
space, transformed into the unit box; categorical and single-valued ones go to the independent sampler. A generation
is spread over consecutive trials, and the optimizer's state travels in the trials' system attributes, so a study
resumes from its storage. SNES has no Optuna counterpart, so it is validated by convergence (`SnesSamplerTests`) and
by `EvolutionStrategyNumpyParityTests`, which checks the utilities and one SNES generation against an independent
NumPy reference. Every draw comes from NumPy's MT19937 stream, so a seeded study replays exactly.

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new SnesSampler(seed: 42));
study.Optimize(t =>
{
    double s = 0;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -5, 5);
        s += x * x;
    }
    return s;
}, nTrials: 500);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best trial: {study.BestTrial.Number}");
```

<!-- from: examples/methods/snes/SnesExample.cs; run: dotnet run -c Release examples/methods/snes/SnesExample.cs -->
```text
Best value: 0.258658
Best trial: 412
```

The constructor takes the paper's parameters, `sigma`, `etaMu`, `etaSigma` and `popsize` (`null` takes the Table 1
value), plus the shared `nStartupTrials`, `independentSampler` and `warnIndependentSampling`.

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Population $\lambda$ | $4 + \lfloor 3 \ln d \rfloor$ (Table 1) | `popsize: null` → $4 + \lfloor 3 \ln d \rfloor$ | the same; 10 at $d = 10$ |
| Mean learning rate $\eta_\mu$ | 1 (Table 1) | `etaMu: 1.0` | the same |
| Scale learning rate $\eta_\sigma$ | $(3 + \ln d)/(5\sqrt{d})$ (Table 1) | `etaSigma: null` → the same formula | the same; 0.335 at $d = 10$ |
| Utilities $u_k$ | §3.1, Table 1 | the same formula | the same |
| Initial mean $\mu$ | an input of Algorithm 6 | the centre of the search box | the paper gives no default |
| Initial scale $\sigma$ | an input of Algorithm 6 | `sigma: 0.3` of the box width, on every coordinate | the paper gives no default |
| Restart | in the experiments, when $\sqrt[d]{\det \Sigma} < 10^{-20}$ (§5.2) | none | see "Differences" |
| First trial | — | `nStartupTrials: 1`, drawn by the independent sampler | Optuna's loop |

The paper writes $\log d$. It takes $\lambda$ from CMA-ES (§5.1), whose $4 + \lfloor 3 \ln n \rfloor$ uses the natural
logarithm, and OptunaSharp computes $\ln d$.

## What our runs show

The paper expects SNES to be at least as good as xNES on separable problems and considerably worse when the variables
depend on each other (§5.3). We ran SNES, OpenAI-ES, xNES and `CmaEsSampler` for 20,000 trials on three
10-dimensional problems in the box $[-5, 5]^{10}$, with seeds 0 to 9: an axis-aligned ellipsoid with condition number
$10^6$, the same ellipsoid behind a fixed random rotation, so that every pair of variables is coupled, and Rosenbrock's
curved valley.

<!-- from: examples/methods/snes/SnesRuns.cs; run: dotnet run -c Release examples/methods/snes/SnesRuns.cs -- snes-runs.csv (reprint the tables: -- --from-csv snes-runs.csv) -->
**Separable ellipsoid**, d = 10, 10 seeds: median best value [interquartile range]

| Sampler | 2,000 trials | 5,000 trials | 20,000 trials |
|---|---|---|---|
| SNES | 0.0213 [4.3e−3, 0.2] | 1.6e−16 [3.4e−17, 6.57e−16] | 0 [0, 2.46e−26] |
| OpenAI‑ES | 1.2e4 [8.98e3, 1.48e4] | 1.2e4 [8.98e3, 1.48e4] | 1.2e4 [8.98e3, 1.48e4] |
| xNES | 3.36e3 [1.67e3, 1.05e4] | 70.7 [25.2, 135] | 70.5 [25, 116] |
| CMA‑ES | 6.88 [1.42, 14] | 4.29e−15 [2.48e−15, 1.22e−14] | 8.56e−25 [3.64e−25, 9.47e−25] |

**Rotated ellipsoid**, d = 10, 10 seeds: median best value [interquartile range]

| Sampler | 2,000 trials | 5,000 trials | 20,000 trials |
|---|---|---|---|
| SNES | 5.73e4 [2.74e4, 9.59e4] | 5.73e4 [1.74e4, 7.75e4] | 4.02e4 [1.73e4, 7.62e4] |
| OpenAI‑ES | 1.77e4 [1.49e4, 2.21e4] | 1.77e4 [1.29e4, 2.21e4] | 1.77e4 [1.29e4, 2.21e4] |
| xNES | 5.6e4 [4.36e4, 7.43e4] | 5.6e4 [4.36e4, 7.43e4] | 5.23e4 [4.3e4, 7.42e4] |
| CMA‑ES | 17.6 [4.5, 28.4] | 1.83e−14 [5.22e−15, 6.27e−14] | 5.32e−26 [4.93e−26, 5.98e−26] |

**Rosenbrock**, d = 10, 10 seeds: median best value [interquartile range]

| Sampler | 2,000 trials | 5,000 trials | 20,000 trials |
|---|---|---|---|
| SNES | 7.17 [6.91, 7.36] | 6.18 [6.1, 6.38] | 4.09 [3.93, 4.39] |
| OpenAI‑ES | 109 [92.5, 131] | 81.3 [71, 88.2] | 31.5 [27.2, 37.8] |
| xNES | 18.6 [16.6, 71.8] | 2.86 [2, 3.55] | 8.08e−19 [6.47e−20, 1.38] |
| CMA‑ES | 4.24 [3.76, 4.73] | 3.48e−6 [1.96e−7, 2.64e−5] | 2.79e−28 [1.04e−28, 3.64e−28] |

- **Separable problems: confirmed, by a wide margin.** On the separable ellipsoid SNES ends far below xNES at every
  budget (0.0213 against 3.36e3 after 2,000 trials, 1.6e−16 against 70.7 after 5,000), and below `CmaEsSampler` too
  (6.88 after 2,000). At least six of its ten seeds reach exactly 0 by 20,000 trials: the median is 0, and no value
  is negative. OpenAI-ES's single global step size stops at 1.2e4.
- **Dependent variables: confirmed against CMA-ES; xNES is stuck too.** On the rotated ellipsoid SNES stays around
  $5 \times 10^4$, while `CmaEsSampler`'s full covariance reaches 1.83e−14 by 5,000 trials: the diagonal model is the
  limit the paper names. xNES, the paper's comparison, stalls as well (5.23e4 after 20,000 trials). The cause is
  OptunaSharp's box clamp, not the paper's method
  ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-6), so these runs do not
  rank SNES against xNES.
- **Rosenbrock: the budget decides.** After 2,000 trials SNES (7.17) is ahead of xNES (18.6) and behind
  `CmaEsSampler` (4.24). By 5,000 xNES has passed it (2.86 against 6.18), and after 20,000 xNES reaches 8.08e−19
  while SNES is at 4.09. The paper's "considerably worse" holds for a long run, not for a typical tuning budget.

## Differences from the paper

- **The box and the grids.** Algorithm 6 updates with the drawn samples $s_k$, in an unbounded space. OptunaSharp
  clamps each candidate to the unit box and snaps integer and stepped parameters to their grids, then tells the
  optimizer the point that was evaluated, rebuilding $s = (z - \mu)/\sigma$ from it. Whenever a coordinate was
  clamped or snapped, that $s$ is not the drawn one: near a box edge a clamped coordinate looks like a short step,
  which shrinks its $\sigma$. xNES tells the drawn point instead since QA-91; SNES does not yet
  ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-3).
- **No restarts.** The paper's experiments restart a run whose distribution has collapsed (§5.2). OptunaSharp does
  not restart (PA-4): a run that converges early stays there for the rest of the study.
- **A floor on $\sigma$.** Each $\sigma$ is kept at or above $10^{-300}$, so the reconstruction above never divides
  by zero.
- **Failed values.** A trial that returns NaN ranks last; the paper's fitness is always a number.
- **Generations over trials.** Each candidate is a trial. A generation's noise is a pure function of the seed and the
  generation number, so any trial can rebuild its row; the distribution of the samples is the paper's.
- **The search space.** The paper searches $\mathbb{R}^d$; OptunaSharp searches Optuna's transformed unit box and
  leaves categorical parameters to the independent sampler.

## Relationship to the lineage

- **To [OpenAI-ES](openai-es.md):** SNES adds a per-coordinate $\sigma$ and its natural-gradient update to OpenAI-ES's
  mean-only adaptation, and keeps the NES rank utilities instead of centred ranks with Adam.
- **To [xNES](xnes.md):** SNES is xNES with the covariance restricted to its diagonal (§3.5): it gives up rotation
  invariance for an $O(d)$ cost and a $\sigma$ learning rate $d/3$ times larger.
- **To [CMA-ES](cma-es.md):** xNES's update is CMA-ES's rank-$\mu$ update to first order (§4); separable NES is the
  diagonal analogue, close to sep-CMA-ES (Ros and Hansen, 2008).

## See also

[OpenAI-ES (2017)](openai-es.md) · [xNES (2014)](xnes.md) · [CMA-ES (2001)](cma-es.md) · [Samplers](../samplers.md) ·
the [API reference](../../api/index.md)

> Based on Daan Wierstra, Tom Schaul, Tobias Glasmachers, Yi Sun, Jan Peters and Jürgen Schmidhuber,
> “[Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html)”, Journal of Machine Learning Research
> 15 (2014) 949–980: separable NES (§3.5, Algorithm 6), the utilities (§3.1), the defaults (Table 1, §5.1) and the
> separable experiments (§5.3).
