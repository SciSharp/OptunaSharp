# OptunaSharp 1.3.0 - Sampler Performance, SIMD & Memory Release

OptunaSharp 1.3.0 still targets Optuna 5.0.0. This release cuts the time and memory spent choosing trials. On the same 500-trial TPE study, time fell from 80.31 ms to 51.92 ms. LM-CMA ran 4.23× as fast and SMS-EMOA 2.33× as fast. All 58 studies reproduced 1.2.0's default suggestions and objective values bit for bit, with .NET hardware intrinsics enabled and disabled.

**Upgrading from 1.2.0** - Remove references to `OptunaSharp.FastMath` and rebuild any code that used it. The library ignores `OPTUNASHARP_FASTMATH`. If you used the default settings, there is nothing to enable. If you opted into the old approximations, the same seed can now give different TPE suggestions.

### 🧭 Overview

- **Less work as a study grows** - The samplers reuse finished trials, generation membership and optimizer state. A trial that is still running can change, so a sampler checks it again before relying on its result.
- **Fewer temporary arrays** - Small working buffers stay on the stack. Larger calculations use pooled arrays or storage the caller already owns. The 1,000-point grid ran 21.52× as fast and allocated 2.73 MiB, down from 56.26 MiB.
- **Automatic CPU acceleration** - More of the search now uses SIMD to process independent coordinates together. Scalar code handles unsupported hardware and the last few elements of a row. Both paths keep the random draws and the order of floating-point sums.
- **Ten [Methods pages](https://scisharp.github.io/OptunaSharp/docs/methods/index.html)** - Each page links the algorithm in the paper to the shipped sampler, with [runnable C# experiments and the code behind the figures](https://github.com/SciSharp/OptunaSharp/tree/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337/examples/methods). The [paper audit](https://github.com/SciSharp/OptunaSharp/blob/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337/docs/qa/PAPER_AUDIT.md) records 62 findings, including open questions and deliberate differences.

### 📈 Measured against 1.2.0

With one seeded study per Core sampler, all 32 ran faster and 16 ran at least twice as fast. The geometric mean speed-up was **2.44×** and the median was 2.02×, weighting each sampler equally. The sum of median allocations fell **65.8%**, from 1,728.08 to 591.44 MiB. The new version was faster in all six pairs for 31 of the 32 samplers.

We built the [1.2.0 source](https://github.com/SciSharp/OptunaSharp/tree/v1.2.0) (`362f0ae`) and [the 1.3.0 candidate](https://github.com/SciSharp/OptunaSharp/tree/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337) (`fb83d8e`) with NumSharp 0.81.0 and the same [sampler sweep](https://github.com/SciSharp/OptunaSharp/tree/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337/bench/probes/sweep). We measured both on 23 December 2026 using a Core i9-13900K running Windows x64 and .NET 10 Release. We used workstation GC, disabled tiered compilation and set OpenBLAS to one thread with the Haswell kernel.

Each pair ran on separate CPU sets, swapping sets each round. Each process warmed up three times and timed seven fresh in-memory studies. The times below are the medians of six process medians. Speed-up is the 1.2.0 time divided by the 1.3.0 time. Allocations are median managed bytes during `Study.Optimize`, in MiB. The timer includes the objective and trial storage. It excludes study creation and hashing. These objectives are deliberately cheap, so the results measure sampler and study overhead. An expensive training run will see a smaller difference.

| Family | Sampler | Study | 1.2.0 | 1.3.0 | Speed-up | Allocated per study |
|---|---|---|---:|---:|---:|---|
| **Random search** | `RandomSampler` | 5,000 trials, 6 floats | 14.00 ms | 10.00 ms | **1.40×** | 16.85 → 14.79 MiB (−12.2%) |
| **Grid and brute force** | `GridSampler` | 1,000 trials, 1,000-point grid | 39.88 ms | 1.85 ms | **21.52×** | 56.26 → 2.73 MiB (−95.1%) |
|  | `BruteForceSampler` | 1,000 trials, 1,000-point grid | 283.66 ms | 74.40 ms | **3.81×** | 209.38 → 52.44 MiB (−75.0%) |
| **TPE** | `TPESampler` | 500 trials, 6 floats | 80.31 ms | 51.92 ms | **1.55×** | 35.92 → 19.81 MiB (−44.9%) |
|  | `PartialFixedSampler` | 200 trials, one fixed parameter | 17.89 ms | 11.73 ms | **1.52×** | 7.76 → 4.09 MiB (−47.3%) |
| **Quasi-Monte Carlo** | `QMCSampler` | 3,000 trials, Sobol | 14.47 ms | 8.50 ms | **1.70×** | 16.66 → 10.43 MiB (−37.4%) |
| **CMA-ES** | `CmaEsSampler` | 3,000 trials, 6 floats | 55.51 ms | 45.03 ms | **1.23×** | 78.54 → 63.59 MiB (−19.0%) |
|  | `LmCmaSampler` | 1,000 trials, 6 floats | 39.29 ms | 9.28 ms | **4.23×** | 39.58 → 8.95 MiB (−77.4%) |
|  | `VkdCmaSampler` | 1,000 trials, 6 floats | 34.52 ms | 8.12 ms | **4.25×** | 32.24 → 7.83 MiB (−75.7%) |
| **Population** | `DifferentialEvolutionSampler` | 1,000 trials, 6 floats | 54.06 ms | 8.31 ms | **6.50×** | 34.65 → 7.67 MiB (−77.9%) |
|  | `PsoSampler` | 1,000 trials, 6 floats | 65.78 ms | 11.17 ms | **5.89×** | 51.73 → 9.86 MiB (−80.9%) |
| **Evolution strategies** | `SnesSampler` | 1,000 trials, 6 floats | 32.67 ms | 7.54 ms | **4.33×** | 28.93 → 7.53 MiB (−74.0%) |
|  | `XnesSampler` | 1,000 trials, 6 floats | 40.95 ms | 14.39 ms | **2.85×** | 38.42 → 15.72 MiB (−59.1%) |
|  | `OpenAiEsSampler` | 1,000 trials, 6 floats | 32.68 ms | 7.48 ms | **4.37×** | 29.49 → 7.64 MiB (−74.1%) |
| **JANUS** | `JanusSampler` | 1,000 trials, 6 floats | 28.61 ms | 13.01 ms | **2.20×** | 48.95 → 12.21 MiB (−75.1%) |
|  | `JanusDeSampler` | 1,000 trials, 6 floats | 25.17 ms | 10.34 ms | **2.43×** | 44.16 → 8.45 MiB (−80.9%) |
| **Multi-objective** | `NSGAIISampler` | 3,000 trials, 6 floats, 2 objectives | 32.30 ms | 18.03 ms | **1.79×** | 27.38 → 17.20 MiB (−37.2%) |
|  | `NSGAIIISampler` | 1,500 trials, 6 floats, 3 objectives | 14.71 ms | 9.56 ms | **1.54×** | 14.78 → 9.19 MiB (−37.8%) |
|  | `NSGAIIICptSampler` | 1,000 trials, 6 floats, 3 objectives | 11.57 ms | 6.31 ms | **1.83×** | 14.44 → 6.06 MiB (−58.0%) |
|  | `MoeaDSampler` | 1,000 trials, 6 floats, 2 objectives | 31.83 ms | 6.42 ms | **4.96×** | 21.05 → 7.54 MiB (−64.2%) |
|  | `SmsEmoaSampler` | 1,000 trials, 6 floats, 2 objectives | 32.78 ms | 14.07 ms | **2.33×** | 45.97 → 15.80 MiB (−65.6%) |
|  | `AgeMoea2Sampler` | 1,000 trials, 6 floats, 3 objectives | 13.09 ms | 8.43 ms | **1.55×** | 13.18 → 6.62 MiB (−49.8%) |
|  | `AgeMoea2CptSampler` | 1,000 trials, 6 floats, 3 objectives | 15.02 ms | 8.24 ms | **1.82×** | 17.89 → 6.62 MiB (−63.0%) |
|  | `RveaSampler` | 1,000 trials, 6 floats, 3 objectives | 10.75 ms | 6.22 ms | **1.73×** | 12.02 → 5.75 MiB (−52.2%) |
| **JANUS multi-objective** | `JanusMooCmixSampler` | 500 trials, 6 floats, 2 objectives | 6.49 ms | 4.70 ms | **1.38×** | 7.37 → 4.99 MiB (−32.3%) |
|  | `JanusSmsEmoaCmixSampler` | 500 trials, 6 floats, 2 objectives | 15.89 ms | 7.17 ms | **2.21×** | 19.79 → 7.74 MiB (−60.9%) |
|  | `JanusAgeMoea2CmixSampler` | 500 trials, 6 floats, 2 objectives | 7.19 ms | 5.10 ms | **1.41×** | 8.07 → 4.93 MiB (−38.9%) |
|  | `JanusAgeMoea2CmixCptSampler` | 500 trials, 6 floats, 2 objectives | 7.96 ms | 5.13 ms | **1.55×** | 10.32 → 4.93 MiB (−52.2%) |
| **Bayesian optimization** | `GPSampler` | 40 trials, 6 floats | 41.75 ms | 39.20 ms | **1.07×** | 21.79 → 10.92 MiB (−49.9%) |
|  | `TurboSampler` | 30 trials, 6 floats | 318.50 ms | 91.88 ms | **3.47×** | 208.04 → 57.89 MiB (−72.2%) |
|  | `RandomEmbeddingSampler` | 30 trials, 6 floats, 2-D embedding | 158.18 ms | 114.75 ms | **1.38×** | 243.69 → 146.84 MiB (−39.7%) |
|  | `SaasboSampler` | 16 trials, 6 floats, 16 warm-up steps | 136.80 ms | 58.26 ms | **2.35×** | 272.77 → 24.70 MiB (−90.9%) |

<details>
  <summary>Show the other 26 studies, including wide spaces, pruning and mixed objectives</summary>

The first 11 variants use seed 0. In the 15 seed-97 studies the last objective is maximized. The all-nondominated SMS-EMOA study minimizes and maximizes the same value, so every trial stays on the front.

| Family | Sampler | Study | 1.2.0 | 1.3.0 | Speed-up | Allocated per study |
|---|---|---|---:|---:|---:|---|
| **Seed 0** | `RandomSampler` | 2,000 trials, 40 floats | 31.02 ms | 14.40 ms | **2.15×** | 20.51 → 16.05 MiB (−21.7%) |
|  | `RandomSampler` | 5,000 trials, mixed space | 23.55 ms | 12.31 ms | **1.91×** | 19.90 → 16.62 MiB (−16.5%) |
|  | `TPESampler` | 500 trials, mixed space | 93.57 ms | 61.40 ms | **1.52×** | 43.76 → 24.69 MiB (−43.6%) |
|  | `TPESampler` | 250 trials, independent | 58.52 ms | 35.90 ms | **1.63×** | 15.88 → 8.43 MiB (−46.9%) |
|  | `TPESampler` | 300 trials, 6 floats, 2 objectives | 85.18 ms | 51.50 ms | **1.65×** | 27.13 → 15.84 MiB (−41.6%) |
|  | `QMCSampler` | 3,000 trials, scrambled Sobol | 14.72 ms | 8.55 ms | **1.72×** | 16.70 → 10.48 MiB (−37.3%) |
|  | `QMCSampler` | 3,000 trials, scrambled Halton | 16.43 ms | 8.86 ms | **1.85×** | 16.77 → 10.54 MiB (−37.1%) |
|  | `CmaEsSampler` | 1,000 trials, mixed space | 29.29 ms | 22.00 ms | **1.33×** | 42.92 → 35.01 MiB (−18.4%) |
|  | `CmaEsSampler` | 500 trials, with margin | 8.77 ms | 6.86 ms | **1.28×** | 14.74 → 11.94 MiB (−19.0%) |
|  | `CmaEsSampler` | 1,000 trials, separable | 10.88 ms | 8.53 ms | **1.27×** | 17.01 → 13.94 MiB (−18.1%) |
|  | `NSGAIISampler` | 2,000 trials, 40 floats, 2 objectives | 77.86 ms | 46.08 ms | **1.69×** | 52.58 → 31.49 MiB (−40.1%) |
| **Seed 97** | `TPESampler` | 300 trials, 8 floats | 47.23 ms | 34.31 ms | **1.38×** | 19.69 → 10.49 MiB (−46.7%) |
|  | `TPESampler` | 250 trials, 40 floats, 23 candidates | 140.34 ms | 104.26 ms | **1.35×** | 59.89 → 30.94 MiB (−48.3%) |
|  | `TPESampler` | 300 trials, grouped, mixed space | 99.43 ms | 26.58 ms | **3.74×** | 85.78 → 10.59 MiB (−87.7%) |
|  | `TPESampler` | 250 trials, 6 floats, 2 objectives | 64.61 ms | 40.40 ms | **1.60×** | 23.46 → 12.36 MiB (−47.3%) |
|  | `LmCmaSampler` | 450 trials, 40 floats, population 11 | 33.45 ms | 14.67 ms | **2.28×** | 45.82 → 13.07 MiB (−71.5%) |
|  | `LmCmaSampler` | 300 trials, pruning | 14.29 ms | 2.44 ms | **5.86×** | 21.31 → 2.47 MiB (−88.4%) |
|  | `VkdCmaSampler` | 300 trials, 40 floats | 16.76 ms | 7.59 ms | **2.21×** | 21.22 → 7.08 MiB (−66.6%) |
|  | `CmaEsSampler` | 300 trials, mixed space | 6.66 ms | 5.82 ms | **1.14×** | 12.89 → 10.57 MiB (−18.0%) |
|  | `DifferentialEvolutionSampler` | 550 trials, 40 floats | 37.86 ms | 14.08 ms | **2.69×** | 37.28 → 12.91 MiB (−65.4%) |
|  | `PsoSampler` | 400 trials, 40 floats | 33.83 ms | 13.59 ms | **2.49×** | 49.21 → 11.99 MiB (−75.6%) |
|  | `SnesSampler` | 300 trials, 40 floats | 12.79 ms | 7.61 ms | **1.68×** | 16.52 → 6.32 MiB (−61.7%) |
|  | `XnesSampler` | 250 trials, 6 floats | 6.05 ms | 3.35 ms | **1.81×** | 8.11 → 3.95 MiB (−51.3%) |
|  | `OpenAiEsSampler` | 300 trials, 40 floats | 15.15 ms | 7.10 ms | **2.13×** | 18.04 → 6.48 MiB (−64.1%) |
|  | `SmsEmoaSampler` | 300 trials, all nondominated, 2 objectives | 27.65 ms | 7.83 ms | **3.53×** | 49.03 → 10.18 MiB (−79.2%) |
|  | `SmsEmoaSampler` | 200 trials, 6 floats, 3 objectives | 11.19 ms | 4.64 ms | **2.41×** | 19.00 → 5.78 MiB (−69.6%) |

</details>

All 58 workloads had faster median times and lower managed allocations. The candidate was faster in all six pairs for 54 of them. Small changes in elapsed time can fall within run-to-run variation.

## Detailed Breakdown
<details>
  <summary>Show All</summary>

### 📊 Dashboards & Docs

- **[Articles](https://scisharp.github.io/OptunaSharp/docs/articles/index.html)** - The six C# articles added to `main` since 1.2.0 cover getting started, hyperparameter optimization, random forests, CMA-ES, feature selection and the LightGBM tuner. `d4eb79a`, `533583e`.
- **Evolution strategies** - [SNES](https://scisharp.github.io/OptunaSharp/docs/methods/snes.html), [xNES](https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html) and [OpenAI-ES](https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html) compare their update rules and rerun the papers' experiments. The xNES page shows how a bounded search space changes the rotation experiment. The OpenAI-ES page separates the paper's fixed noise scale from the sampler's decay schedule. `78511b7`, `b052698`, `3bfb7bf`.
- **Multi-objective search** - [NSGA-II](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html), [SMS-EMOA](https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html), [NSGA-III](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html), [AGE-MOEA](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html) and [AGE-MOEA-II](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html) compare convergence, front coverage and survival selection. On ZDT4, only three of ten SMS-EMOA runs covered the whole front. `377c23d`, `82dd0c8`, `9d1dd6c`, `16f1612`, `23618c4`.
- **Bayesian optimization** - The [TuRBO](https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html) rerun shows when the best observation makes a better trust-region centre than the best posterior mean. [REMBO](https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html) finished within 0.01 of Branin's minimum in nine of ten runs with two-dimensional embeddings and four interleaved searches. The page shows why larger embeddings can stall at the box boundaries. `cd6ce25`, `14bf992`, `c4538af`.
- **Pymoo** - The documentation clarifies that `PymooAlgorithmOptions.MutationProbability` is the chance of mutating an offspring. Each variable then has its own probability. `d045ca2`.

### ⚡ Performance

- **Grid and random search** - `GridSampler` counts remaining points when it only needs to decide whether the study is exhausted. It builds the ordered candidate list when it actually needs to draw from it. `RandomSampler` samples a single parameter without constructing a search-space transform for every suggestion. `7439d44`.
- **TPE** - Reuse observation columns, kernel widths and grouped search spaces. Candidates sharing a category reuse the same column of log weights. The selection loop can discard a candidate once a bound proves it cannot beat the current best. The bound is summed in input order, and ties still go to the first candidate. `7439d44`, `246c22f`.
- **CMA-ES and LM-CMA** - Index completed generations, check stored optimizer chunks before reuse and avoid intermediate objects when serializing NumPy arrays. LM-CMA writes inverse directions into their final rows and keeps the original sign vector for each projection. `7439d44`.
- **SNES, xNES and OpenAI-ES** - Draw the same Gaussian sequence and keep the requested row. SNES and OpenAI-ES recover perturbations while accumulating gradients. Coordinates can advance in parallel while each coordinate still sees individuals in the original order. `7439d44`, `246c22f`.
- **SMS-EMOA and NSGA-III** - Compute two-objective ranks with a binary search and reuse sorted rows for eligible leave-one-out hypervolumes. NSGA-III computes reference-line distances one row at a time, preserving NumPy's pairwise norm and its first-minimum rule. `7439d44`.
- **QMC and genetic operators** - Sobol generation visits set Gray-code bits and processes several coordinates together. Crossover and mutation carry the same random stream through vector batches and scalar tails. `246c22f`.
- **GP, TuRBO, REMBO and SAASBO** - Reuse fitting and gradient buffers. TuRBO draws the entire perturbation mask before updating the Sobol matrix in place. SAASBO keeps its gradient reduction in row order. `7439d44`, `246c22f`.
- **In-memory history and population updates** - MOEA/D processes new offspring incrementally when completed trials are contiguous. SMS-EMOA and JANUS can look up trial numbers directly. Gaps, queued trials and overlapping asks retain a copied history. A regression test delays the completion of a MOEA/D trial and checks every subsequent suggestion. `fb83d8e`.
- **CMA-ES and CatCMA** - Multiplication by a diagonal matrix scales eigenvector columns directly when every product is normal. Zeros, subnormals and nonfinite values take the original BLAS path. The following matrix multiplication still uses BLAS. `fb83d8e`.

### 🎯 Parity & Fixes

- **Default mode** - The [seeded sweep](https://github.com/SciSharp/OptunaSharp/tree/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337/bench/probes/sweep) covers all 32 concrete Core samplers. Each configuration covers 58,616 trial records. We compared trial number, state, ordered parameter names, value types, parameter bits and objective bits. The stress cases include stored optimizer chunks, generation numbers, indices and candidate slots.
- **Runtime coverage** - All 58 fingerprints matched the default 1.2.0 results on both .NET 8 and .NET 10 with normal intrinsics, AVX disabled, and all hardware intrinsics disabled. That is 348 matched comparisons. These runs use sequential, in-memory studies and exclude timestamps and arbitrary parallel schedules.
- **Regression tests** - Cover vector-width and stack-buffer boundaries, stable ranks with NaNs and signed zeros, the next random draw, saved optimizer state and updates to trial history. `7439d44`, `246c22f`, `fb83d8e`.
- **Extended replay** - A second check included the same 58 Core studies plus `PyCmaSampler`, `PymooSampler`, `OptunaHubSampler` and `BoTorchSampler`. It also compared distributions, intermediate values, constraints and serialized trial attributes. All 62 cases matched 1.2.0 in each of the six configurations, giving 372 matches across 354,468 trial records including repeated runs.

### 🧰 Testing & Tooling

- [`bash test/run-both.sh`](https://github.com/SciSharp/OptunaSharp/blob/fb83d8eb3e8d71a1d3bbfb9714f930da0e5fe337/test/run-both.sh) starts a fresh test host for each value of `DOTNET_EnableHWIntrinsic`. Core, satellite, interop and package-parity workflows run the selected suites in both modes. Native libraries such as OpenBLAS choose their own kernels. `d5316f1`.
- **Local checks** - On Windows x64, 5,237 Core tests passed and three were skipped per mode across .NET 8 and .NET 10. The standard selection excludes Slow, HighMemory, RequiresPython and OpenBugs. All 600 selected live Python checks passed across the four framework and mode combinations.

### 📦 Dependencies

The Core package still targets .NET 8 and .NET 10 with NumSharp and NumSharp.Interop.OpenBLAS 0.81.0.

### 💥 Breaking Changes

- **`OptunaSharp.FastMath` was removed** in `246c22f`. Delete references to `FastMath.Enabled` and `FastMath.EnvironmentVariable` and recompile affected applications and libraries. Remove `OPTUNASHARP_FASTMATH` from scripts. The library now uses the previous default arithmetic automatically.
- **Replaying a study that used the old switch** - On .NET 10, setting the environment variable in 1.2.0 changed nine of the 58 fingerprints compared with its default. All nine used TPE, including the partial-fixed wrapper. With the variable set in 1.3.0, all 58 still matched the 1.2.0 defaults. Keep the old package and setting if you need to reproduce an earlier approximate run exactly.

</details>
