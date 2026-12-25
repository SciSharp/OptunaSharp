---
title: "OpenAI-ES (2017)"
description: "One mean, one noise scale for every coordinate, and a gradient estimated from mirrored perturbations: the evolution strategy OpenAI scaled to 1,440 CPU cores"
---

# OpenAI-ES (2017)

<p class="os-article-sub">One mean, one noise scale for every coordinate, and a gradient estimated from mirrored perturbations: the evolution strategy OpenAI scaled to 1,440 CPU cores</p>

<p class="os-article-source">Salimans et al., <a href="https://arxiv.org/abs/1703.03864">Evolution Strategies as a Scalable Alternative to Reinforcement Learning</a>, arXiv:1703.03864 (2017): Algorithm 1 and the refinements of §2.1</p>

<!-- from: examples/methods/openai-es/OpenAiEsRuns.cs, examples/methods/openai-es/draw_openai_es.py; run: dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- openai-es-runs.csv && python -I examples/methods/openai-es/draw_openai_es.py openai-es-runs.csv -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/openai-es/openai-es-runs.png" title="Open the full-size picture"><img src="~/images/methods/openai-es/openai-es-runs.png" alt="OpenAI-ES with its defaults, with a fixed sigma and without mirrored pairs, against SNES and CMA-ES on three 10-dimensional problems, 10,000 trials"></a><figcaption>OpenAI-ES with its defaults, with the paper's fixed σ and without mirrored pairs, against SNES and CMA-ES on three 10-dimensional problems: the median of 10 seeds after each trial, the band the middle half of the seeds. Each panel's axis fits the OpenAI-ES curves, so on the two noise-free problems SNES and CMA-ES leave it at the bottom (this page's runs, below).</figcaption></figure>

OpenAI-ES is the simplest of the [natural evolution strategies](https://en.wikipedia.org/wiki/Natural_evolution_strategy)
(NES): one Gaussian $\mathcal{N}(\theta, \sigma^2 I)$, its mean moved along a gradient estimated from perturbed copies
of it, its noise scale shared by every coordinate. [SNES](snes.md) adds a scale per coordinate and [xNES](xnes.md) a
full covariance. The paper's contribution is scale: with shared random seeds the workers exchange only scalar returns,
and 3D humanoid walking trained in 10 minutes on 1,440 CPU cores. `OpenAiEsSampler` runs estool's version of it, with
Adam on the estimated gradient and an annealed σ. On our test problems it starts fastest and then falls far behind:
level with or ahead of CMA-ES for the first 100 trials, behind CMA-ES and SNES from 1,000 on, by orders of magnitude
on the two noise-free problems.

## The idea

The paper (§2) smooths the objective $F$ by averaging it under Gaussian noise and climbs the smoothed objective by
stochastic gradient ascent, with the score-function estimator

$$
\nabla_\theta \, \mathbb{E}_{\epsilon \sim \mathcal{N}(0, I)} F(\theta + \sigma \epsilon)
= \frac{1}{\sigma} \, \mathbb{E}_{\epsilon \sim \mathcal{N}(0, I)} \left\{ F(\theta + \sigma \epsilon) \, \epsilon \right\}
$$

It needs only the values of perturbed points: no gradient of $F$ and no value function. For a factored Gaussian this
estimator is also known as simultaneous perturbation stochastic approximation (SPSA) and as parameter-exploring policy
gradients (PEPG). One iteration of Algorithm 1:

$$
\begin{aligned}
\epsilon_1, \dots, \epsilon_n &\sim \mathcal{N}(0, I), \qquad F_i = F(\theta_t + \sigma \epsilon_i) \\
\theta_{t+1} &\leftarrow \theta_t + \alpha \, \frac{1}{n \sigma} \sum_{i=1}^{n} F_i \, \epsilon_i
\end{aligned}
$$

§2.1 makes it scale and makes it reliable. In Algorithm 2 every worker knows every other worker's random seed, so each
rebuilds all the perturbations itself and only the scalar returns cross the network. Perturbations come in antithetic
pairs $\epsilon, -\epsilon$ "to reduce variance". The returns go through a rank transformation before each update (the
fitness shaping of the NES paper), which "removes the influence of outlier individuals". Weight decay keeps the
parameters from growing large against the perturbations. And σ stays a fixed hyperparameter: "we did not see benefit
from adapting σ during training". §3 explains where the method beats policy gradients: the variance of its estimate
does not grow with the episode's length, and it does not care how often the agent acts. §3.2 reads the estimate as a
randomized finite difference, whose difficulty grows with the problem's intrinsic dimension rather than its raw
parameter count.

The results (§4): on MuJoCo it reaches TRPO's final scores with at most about 10 times its data on the hard tasks
(Table 1); on 51 Atari games, after one hour on 720 CPUs, it beats A3C's published one-day results on 23 and loses on
28; and 3D humanoid walking, about 11 hours on one 18-core machine, takes 10 minutes on 1,440 cores, a linear speed-up
(Figure 1).

## OpenAI-ES in OptunaSharp

`OpenAiEsSampler` runs OpenAI-ES inside Optuna's ask-and-tell loop. Float and integer parameters form the evolved
space, transformed into the unit box; categorical and single-valued ones go to the independent sampler. A
generation's noise is a pure function of the seed and the generation number, the paper's shared-seed idea, so any
trial can rebuild its own row; the optimizer state (mean, σ, Adam moments) travels in the trials' system attributes.
The update is not the bare Algorithm 1 but estool's widely used `OpenES`: centered ranks in $[-0.5, 0.5]$, z-scored,
Algorithm 1's estimate on them, an Adam step on the mean, and σ multiplied by 0.999 each generation down to a floor.
The authors' own starter code also steps with Adam on centered ranks, with a fixed σ. OpenAI-ES has no Optuna
counterpart; it is validated by convergence (`OpenAiEsSamplerTests`), its centered ranks match NumPy
(`EvolutionStrategyNumpyParityTests`), and every draw comes from NumPy's MT19937 stream, so a seeded study replays
exactly.

```csharp
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Warning);
var study = Optuna.CreateStudy(sampler: new OpenAiEsSampler(seed: 42));
study.Optimize(t =>
{
    double s = 0;
    for (int i = 0; i < 10; i++)
    {
        double x = t.SuggestFloat($"x{i}", -5, 5);
        s += (x - 2) * (x - 2);
    }
    return s;
}, nTrials: 2000);
Console.WriteLine($"Best value: {study.BestValue:G6}");
Console.WriteLine($"Best trial: {study.BestTrial.Number}");
```

<!-- from: examples/methods/openai-es/OpenAiEsExample.cs; run: dotnet run -c Release examples/methods/openai-es/OpenAiEsExample.cs -->
```text
Best value: 1.25087
Best trial: 1333
```

Every trial is a perturbed point $\theta + \sigma\epsilon$; the mean $\theta$ is never a trial itself, so the best
value is bounded by how far σ has shrunk. After 2,000 trials, about 200 generations of 10, σ is still
$0.1 \times 0.999^{200} \approx 0.082$ of the box width. The constructor takes `sigma`, `learningRate`, `popsize`,
`mirrored`, `weightDecay`, `sigmaDecay` and `sigmaLimit`, `learningRateDecay` and `learningRateLimit`, Adam's `beta1`,
`beta2` and `adamEpsilon`, plus the shared `nStartupTrials`, `independentSampler` and `warnIndependentSampling`.

## Defaults: the paper and OptunaSharp

The paper gives no values for its hyperparameters; the Note column quotes the authors' released
[Humanoid configuration](https://github.com/openai/evolution-strategies-starter/blob/master/configurations/humanoid.json)
where it helps.

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|
| Noise σ | a fixed hyperparameter (§2.1) | `sigma: 0.1` of the box width, multiplied by `sigmaDecay: 0.999` each generation down to `sigmaLimit: 0.01` | `sigmaDecay: 1.0` keeps it fixed; Humanoid: 0.02, fixed |
| Learning rate α | an input of Algorithm 1 | `learningRate: 0.05`; `learningRateDecay: 1.0` (none), floor `learningRateLimit: 0.001` | Humanoid: 0.01 |
| The step | $\theta \leftarrow \theta + \alpha \frac{1}{n\sigma} \sum_i F_i \epsilon_i$ (Algorithm 1) | Adam (`beta1: 0.9`, `beta2: 0.999`, `adamEpsilon: 1e-8`) on that estimate | Humanoid: Adam |
| Population $n$ | the number of workers' perturbations | $\max(8, 4 + \lfloor 3 \ln d \rfloor)$, rounded up to even | 10 at $d = 10$; Humanoid: at least 10,000 episodes per update |
| Antithetic pairs | always (§2.1) | `mirrored: true` | the same |
| Fitness shaping | a rank transformation (§2.1) | centered ranks in $[-0.5, 0.5]$, then z-scored | Humanoid: centered ranks, no z-score |
| Weight decay | on the policy's parameters (§2.1) | `weightDecay: 0.0` (off) | see "Differences"; Humanoid: 0.005 |
| Start $\theta_0$ | an input of Algorithm 1 | the centre of the search box | |
| First trial | — | `nStartupTrials: 1`, drawn by the independent sampler | Optuna's loop |

## What our runs show

The paper's results are reinforcement-learning results on clusters; what carries over to a sampler are its §2.1
choices. We ran `OpenAiEsSampler` with its defaults, with the paper's fixed σ (`sigmaDecay: 1.0`) and without
antithetic pairs (`mirrored: false`), with `SnesSampler` and `CmaEsSampler` for reference, on three 10-dimensional
problems in $[-5, 5]^{10}$, seeds 0 to 9, 10,000 trials: a sphere whose minimum, $c_i = 3 \sin(i + 1)$, lies away from
the box centre every sampler starts at; Rosenbrock; and the shifted sphere with Gaussian noise of standard deviation 1
on every value. On the noisy sphere the table gives the noise-free value of the trial with the best noisy value, which
is what `study.BestParams` hands back.

<!-- from: examples/methods/openai-es/OpenAiEsRuns.cs; run: dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- openai-es-runs.csv -->
**Shifted sphere**, d = 10, 10 seeds: median best value [interquartile range]

| Sampler | 100 trials | 1,000 trials | 3,000 trials | 10,000 trials |
|---|---|---|---|---|
| OpenAI‑ES | 4.95 [4.01, 6.03] | 1.37 [1.08, 1.54] | 0.753 [0.686, 0.959] | 0.281 [0.216, 0.354] |
| OpenAI‑ES (σ fixed) | 5.01 [4.05, 6.1] | 1.36 [1.04, 1.7] | 1.2 [1.04, 1.51] | 0.968 [0.729, 1.15] |
| OpenAI‑ES (unmirrored) | 5.8 [5, 6.87] | 1.54 [1.47, 1.69] | 0.97 [0.875, 1.09] | 0.348 [0.33, 0.363] |
| SNES | 17.5 [13.6, 20.8] | 4.24e−3 [3.11e−3, 7.42e−3] | 1.73e−12 [1.19e−12, 4.11e−12] | 2.96e−31 [2.96e−31, 6.41e−31] |
| CMA‑ES | 7.43 [6.46, 7.96] | 1.2e−5 [7.61e−6, 2.86e−5] | 8.9e−19 [2.28e−19, 4.23e−18] | 2.96e−31 [2.96e−31, 4.44e−31] |

**Rosenbrock**, d = 10, 10 seeds: median best value [interquartile range]

| Sampler | 100 trials | 1,000 trials | 3,000 trials | 10,000 trials |
|---|---|---|---|---|
| OpenAI‑ES | 422 [340, 567] | 164 [153, 177] | 101 [89.8, 112] | 43.1 [38.2, 45.9] |
| OpenAI‑ES (σ fixed) | 425 [340, 574] | 170 [154, 203] | 133 [115, 161] | 118 [97.4, 137] |
| OpenAI‑ES (unmirrored) | 379 [194, 677] | 196 [156, 211] | 117 [82.1, 135] | 50.6 [45.6, 53] |
| SNES | 7.22e3 [5.38e3, 8.98e3] | 8.68 [8.35, 9.22] | 6.71 [6.61, 6.95] | 5.41 [5.39, 5.56] |
| CMA‑ES | 365 [297, 494] | 7.46 [7.01, 7.96] | 1.09 [0.88, 1.89] | 4.76e−28 [3.58e−28, 5e−28] |

**Noisy shifted sphere**, d = 10, 10 seeds: median noise-free value of the best trial [interquartile range]

| Sampler | 100 trials | 1,000 trials | 3,000 trials | 10,000 trials |
|---|---|---|---|---|
| OpenAI‑ES | 5.18 [3.52, 6.84] | 1.89 [1.67, 2.44] | 1.6 [1.35, 1.94] | 0.923 [0.631, 1.28] |
| OpenAI‑ES (σ fixed) | 5.23 [3.57, 6.95] | 2.27 [1.96, 2.7] | 2.28 [2.16, 2.36] | 1.77 [1.19, 2.26] |
| OpenAI‑ES (unmirrored) | 5.61 [4.81, 6.85] | 2.49 [1.9, 2.83] | 1.82 [1.42, 2.2] | 1.34 [1.03, 1.53] |
| SNES | 18.9 [16.1, 22.2] | 0.622 [0.394, 0.87] | 0.28 [0.223, 0.418] | 0.382 [0.241, 0.518] |
| CMA‑ES | 5.36 [5.02, 5.9] | 0.582 [0.477, 0.908] | 0.519 [0.458, 0.582] | 0.571 [0.495, 0.715] |

<!-- from: examples/methods/openai-es/OpenAiEsRuns.cs (the three tables above); run: dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- --from-csv openai-es-runs.csv -->
**Antithetic pairs.** The paper uses them "to reduce variance" (§2.1). Confirmed, by a modest margin: with the pairs
the median is lower from 1,000 trials on, on all three problems (after 10,000 trials 0.281 against 0.348 on the sphere,
43.1 against 50.6 on Rosenbrock, 0.923 against 1.34 with noise).

**A fixed σ.** The paper saw no benefit from adapting σ (§2.1). In a study the opposite holds: the two agree for the
first 1,000 trials, then the fixed σ stalls (0.968 against 0.281 on the sphere after 10,000 trials, 118 against 43.1
on Rosenbrock). The reason is structural. Algorithm 1's result is its mean $\theta$; a study's result is its best
trial, and every trial is a perturbed point $\theta + \sigma\epsilon$, so a fixed σ keeps the best trial a noise-width
away from the optimum however well the mean converges. The default annealing exists for this.

**Against SNES and CMA-ES.** OpenAI-ES starts fastest: after 100 trials it leads on the sphere (4.95, against 7.43 for
CMA-ES and 17.5 for SNES) and is level with CMA-ES on Rosenbrock and the noisy sphere. From 1,000 trials on it is far
behind both: one σ for every coordinate, shrinking on a fixed schedule, cannot narrow the search the way SNES's
per-coordinate scales and CMA-ES's covariance do. Noise does not change the order: after 10,000 trials on the noisy
sphere SNES (0.382) and CMA-ES (0.571) are ahead of OpenAI-ES (0.923). `OpenAiEsSampler` is a reasonable choice for a
budget of about a hundred trials; with more, `CmaEsSampler` or `SnesSampler` gets much closer.

## Differences from the paper

- **The step.** Algorithm 1 takes a plain gradient step on the raw returns. `OpenAiEsSampler` takes estool's: the
  centered ranks of §2.1's rank transformation, z-scored, Algorithm 1's estimate on them, then an Adam step. The
  authors' released code also steps with Adam on centered ranks, without the z-score
  ([paper audit](https://github.com/SciSharp/OptunaSharp/blob/main/docs/qa/PAPER_AUDIT.md) PA-11).
- **σ anneals.** By default σ shrinks by 0.999 per generation to a floor of 0.01 of the box width, where the paper
  keeps it fixed; `sigmaDecay: 1.0` restores the paper's choice. Our runs favour the annealing (above; PA-10).
- **Weight decay.** The paper decays the policy's parameters; the authors' code adds $0.005\,\theta$ to the gradient.
  `weightDecay`, as in estool, instead subtracts `weightDecay` times the mean of $x^2$ from each candidate's shaped
  return: a pull toward the unit box's origin, which is a corner of the search space, so it is off by default
  (PA-12).
- **The box and the grids.** Candidates are clamped to the box and snapped to integer and stepped grids, and the
  optimizer rebuilds each perturbation from the evaluated point as $(x - \theta)/\sigma$, as SNES does. A clamped
  member of an antithetic pair is then no longer the mirror of its partner (PA-3).
- **Small populations.** The default population is 10 at $d = 10$, where the paper's runs average thousands of
  episodes per update; a study's budget is counted in trials.
- **Failed values.** A NaN value ranks last; the paper has no failed evaluations.
- **What does not carry over.** Virtual batch normalization, discretized actions and the cap on episode length (§2.1,
  §2.2) are about neural-network policies and simulators. Scaling across workers is the study's job (`nJobs`, a
  shared storage), not the sampler's.

## Relationship to the lineage

- **To [SNES](snes.md) and [xNES](xnes.md):** all three are natural evolution strategies. OpenAI-ES fixes the
  covariance to $\sigma^2 I$ and, in the paper, σ itself; SNES adapts one σ per coordinate and xNES a full covariance,
  both weighting samples by the NES utilities instead of centered ranks.
- **To [CMA-ES](cma-es.md):** CMA-ES adapts its covariance and its step size from the samples it ranks; OpenAI-ES
  adapts neither.
- **To PEPG and SPSA:** with a factored Gaussian the estimator is Sehnke et al.'s parameter-exploring policy
  gradients and Spall's simultaneous perturbation stochastic approximation (§2).

## See also

[SNES (2014)](snes.md) · [xNES (2014)](xnes.md) · [CMA-ES (2001)](cma-es.md) ·
[Differential Evolution (1997)](differential-evolution.md) · [Samplers](../samplers.md) · the
[API reference](../../api/index.md)

> Based on Tim Salimans, Jonathan Ho, Xi Chen, Szymon Sidor and Ilya Sutskever,
> “[Evolution Strategies as a Scalable Alternative to Reinforcement Learning](https://arxiv.org/abs/1703.03864)”,
> arXiv:1703.03864 (2017): the estimator and Algorithm 1 (§2), shared seeds and Algorithm 2, antithetic sampling,
> fitness shaping, weight decay and the fixed σ (§2.1), smoothing in parameter space (§3) and the experiments (§4).
