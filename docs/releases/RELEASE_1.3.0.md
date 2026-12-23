# OptunaSharp 1.3.0 - Sampler Performance, SIMD & Memory Release

OptunaSharp 1.3.0 delivered a **2.44× geometric mean speedup** over 1.2.0 across 32 Core samplers. With one seeded study per sampler, all 32 ran faster and 16 were at least twice as fast. Total managed allocations fell **65.8%**, from 1,728.08 to 591.44 MiB.

All 58 benchmark workloads had lower median times and fewer managed allocations. The default seeded results matched 1.2.0 bit for bit.

**Upgrading from 1.2.0** - Acceleration is automatic. If you used the default settings, no changes are needed. If your code references `OptunaSharp.FastMath`, remove those references and rebuild. The library now ignores `OPTUNASHARP_FASTMATH`. Studies that used the old approximations can produce different TPE suggestions with the same seed.

### 🧭 Overview

- **Faster sampling** - Grid search was 21.52× as fast, MOEA/D 4.96×, LM-CMA 4.23×, SMS-EMOA 2.33× and TPE 1.55×.
- **Lower memory use** - Samplers reuse completed trial history and optimizer state. Small temporary buffers stay on the stack, and larger calculations reuse pooled arrays or caller-owned storage.
- **Automatic SIMD** - More calculations process independent coordinates together. Scalar fallbacks preserve random draw order and floating-point reduction order.
- **Ten [Methods pages](https://scisharp.github.io/OptunaSharp/docs/methods/index.html)** - Each page compares a published algorithm with the shipped sampler and includes [runnable experiments](https://github.com/SciSharp/OptunaSharp/tree/journey2/examples/methods). The [paper audit](https://github.com/SciSharp/OptunaSharp/blob/journey2/docs/qa/PAPER_AUDIT.md) documents 62 findings, including open issues and deliberate differences.

### 📈 Measured against 1.2.0

The [benchmarks](https://github.com/SciSharp/OptunaSharp/tree/journey2/bench/probes/sweep) compare median `Study.Optimize` times and managed allocations for seeded, in-memory studies on Windows x64, Intel Core i9-13900K, .NET 10 Release and NumSharp 0.81.0. The objectives are deliberately cheap to make sampler and storage costs visible. When model training dominates a study, the overall speed-up can be smaller.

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
  <summary>Show 26 additional workloads, including wide spaces, pruning and mixed objectives</summary>

The seed-97 studies maximize their last objective. The all-nondominated SMS-EMOA study minimizes and maximizes the same value, keeping every trial on the Pareto front.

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

## Detailed Breakdown
<details>
  <summary>Show All</summary>

### 📊 Dashboards & Docs

- **[Articles](https://scisharp.github.io/OptunaSharp/docs/articles/index.html)** - Six C# articles cover getting started, hyperparameter optimization, random forests, CMA-ES, feature selection and the LightGBM tuner.
- **Evolution strategies** - [SNES](https://scisharp.github.io/OptunaSharp/docs/methods/snes.html), [xNES](https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html) and [OpenAI-ES](https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html) explain how the update rules differ. The xNES examples show the effect of search-space bounds on rotation invariance.
- **Multi-objective search** - [NSGA-II](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html), [SMS-EMOA](https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html), [NSGA-III](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html), [AGE-MOEA](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html) and [AGE-MOEA-II](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html) compare convergence, front coverage and survival selection.
- **Bayesian optimization** - [TuRBO](https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html) shows when to centre the trust region on the best observation. [REMBO](https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html) illustrates how larger embeddings can stall at the search-space boundaries.
- **Pymoo** - The documentation clarifies that `PymooAlgorithmOptions.MutationProbability` controls the chance of mutating an offspring. Each variable then has its own probability.

### ⚡ Performance

- **Grid and random search** - `GridSampler` checks for exhaustion without building a list of every remaining point. `RandomSampler` avoids constructing a search-space transform for each suggestion.
- **TPE** - Candidates sharing a category reuse log weights. The sampler skips a candidate when a bound proves it cannot beat the current best. Ties still select the first candidate.
- **CMA-ES and LM-CMA** - CMA-ES and CatCMA scale eigenvector columns directly for normal products. BLAS handles zeros, subnormals and nonfinite values. LM-CMA reuses a stored optimizer only when every state chunk matches.
- **SNES, xNES and OpenAI-ES** - The samplers retain only the requested row of Gaussian noise while preserving the random stream. SNES and OpenAI-ES recover perturbations as they accumulate gradients.
- **MOEA/D, SMS-EMOA and JANUS** - The samplers reuse completed trials when the history is contiguous. Gaps, queued trials and overlapping requests retain snapshot semantics. SMS-EMOA also reuses sorted fronts for hypervolume calculations.
- **NSGA-III** - Reference-line distances are computed one row at a time with NumPy's pairwise norm and first-minimum rule.
- **QMC and genetic operators** - Sobol generation visits only set Gray-code bits. Crossover and mutation process several coordinates at a time while preserving the random draws.
- **GP, TuRBO, REMBO and SAASBO** - Fitting and gradient calculations reuse temporary storage. TuRBO updates its Sobol matrix in place after drawing the full perturbation mask.

### 🎯 Parity & Compatibility

All **58 Core workloads** reproduced 1.2.0's default suggestions and objectives bit for bit on .NET 8 and .NET 10 with hardware intrinsics enabled, AVX disabled and all managed intrinsics disabled. Including four Python adapters, all **372 study and metadata comparisons** matched.

- The Core comparison covers 58,616 trial records per configuration, including trial number, state, ordered parameter names, types and objective values. The stress cases also check stored optimizer state.
- The extended comparison includes `PyCmaSampler`, `PymooSampler`, `OptunaHubSampler` and `BoTorchSampler`. It covers distributions, intermediate values, constraints and serialized trial attributes. These results apply to the tested sequential studies.

### 🧰 Testing & Tooling

- [`bash test/run-both.sh`](https://github.com/SciSharp/OptunaSharp/blob/journey2/test/run-both.sh) runs the selected tests with .NET hardware intrinsics enabled and disabled. CI covers Core, satellite, interop and package parity in both modes.
- **Windows x64** - Each mode had 5,237 successful Core tests, three platform-specific skips and zero failures across .NET 8 and .NET 10. All 600 selected live Python checks succeeded.

### 📦 Dependencies

The Core package targets .NET 8 and .NET 10 with NumSharp and NumSharp.Interop.OpenBLAS 0.81.0.

### 💥 Breaking Changes

- **`OptunaSharp.FastMath` has been removed.** Delete references to `FastMath.Enabled` and `FastMath.EnvironmentVariable`, then rebuild affected applications and libraries. Remove `OPTUNASHARP_FASTMATH` from scripts.
- **Reproducing an older TPE study** - Nine of the 58 workloads produced different results under 1.2.0's opt-in approximations. All nine used TPE, including the partial-fixed wrapper. Version 1.3.0 reproduces the 1.2.0 defaults even when the environment variable is set. Keep the old package and setting if you need to reproduce an approximate run exactly.

</details>
