# OptunaSharp 1.3.0 - Sampler Performance, SIMD & Memory Release

OptunaSharp 1.3.0 accelerates sampling automatically on .NET 8 and .NET 10. The latest Core build matched the 1.2.0 defaults bit for bit in **464/464 comparisons** across 58 workloads, two runtimes and four hardware settings.

In the original 1.3.0 benchmarks, all 32 Core samplers ran faster. The geometric mean speedup was **2.44×** and total managed allocations fell **65.8%**. The performance tables separate those measurements from the subsequent SIMD tuning runs.

> [!IMPORTANT]
> **Upgrading from 1.2.0** — Default configurations need no changes. If you used `OptunaSharp.FastMath`, remove references to `FastMath.Enabled` and `FastMath.EnvironmentVariable` and rebuild. The library ignores `OPTUNASHARP_FASTMATH`. Nine of the 58 workloads produced different suggestions under the old opt-in approximations. All nine used TPE, including the partial-fixed wrapper. To reproduce those approximate runs exactly, keep the previous package and setting.

[Benchmark code](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/bench/probes/sweep) · [Methods and examples](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/examples/methods) · [Documentation check](https://github.com/SciSharp/OptunaSharp/actions/runs/51799387608/job/160138789222)

### Changelog

#### Sampling and storage

- **TPE** reuses buffers for kernel centers, widths and candidate rows. It copies cached observations in batches until it encounters a trial that needs an individual lookup. Repeated kernel selections share the same truncated-normal bound calculation.
- **In-memory studies** defer dictionary allocation for eligible random trials. A storage write copies the record when a reader already holds it. TPE can read a contiguous history of complete and pruned trials without copying the current running trial.
- **Journal storage** reuses a Windows file handle for eligible append and replay operations. On other platforms, it can reuse a private record only when the unread bytes match the entire encoded line. Regression tests cover [concurrent writers and exact replay](https://github.com/SciSharp/OptunaSharp/blob/ad4243a93ab7cab3e9dde204cecb442fa3fb77c2/test/OptunaSharp.Tests/Storages/JournalRecordReplayTests.cs) and [deferred trial dictionaries](https://github.com/SciSharp/OptunaSharp/blob/ad4243a93ab7cab3e9dde204cecb442fa3fb77c2/test/OptunaSharp.Tests/Storages/DeferredTrialMapTests.cs).
- **SIMD dispatch** accounts for runtime, row length and available instructions. Uniform crossover saves the last block before writing a child in place. SIMD and scalar paths preserve the random stream and floating-point reduction order.
- **Memory use** falls as samplers reuse optimizer state, finished trial history and working buffers. Small temporary buffers stay on the stack.

<details>
<summary>Changes by sampler family</summary>

- **Grid and random search** - `GridSampler` checks for exhaustion without building a list of every remaining point. `RandomSampler` avoids constructing a search-space transform for each suggestion.
- **TPE** - Candidates sharing a category reuse log weights. The sampler skips a candidate when a bound proves it cannot beat the current best. Ties still select the first candidate.
- **CMA-ES and LM-CMA** - CMA-ES and CatCMA scale eigenvector columns directly for normal products. BLAS handles zeros, subnormals and nonfinite values. LM-CMA reuses a stored optimizer only when every state chunk matches.
- **SNES, xNES and OpenAI-ES** - The samplers retain only the requested row of Gaussian noise while preserving the random stream. SNES and OpenAI-ES recover perturbations as they accumulate gradients.
- **MOEA/D, SMS-EMOA and JANUS** - The samplers reuse completed trials when the history is contiguous. Gaps, queued trials and overlapping requests retain snapshot semantics. SMS-EMOA also reuses sorted fronts for hypervolume calculations.
- **NSGA-III** - Reference-line distances are computed one row at a time with NumPy's pairwise norm and first-minimum rule.
- **QMC and genetic operators** - Sobol generation visits only set Gray-code bits. Crossover and mutation process several coordinates at a time while preserving the random draws.
- **GP, TuRBO, REMBO and SAASBO** - Fitting and gradient calculations reuse temporary storage. TuRBO updates its Sobol matrix in place after drawing the full perturbation mask.

</details>

#### Documentation and tooling

The [XML documentation update](https://github.com/SciSharp/OptunaSharp/commit/e88ddb6e5e68e072967ac6fa3ce132058d84963e) covers numerical rounding, buffer ownership, trial snapshots and replay behavior. The [blame ignore file](https://github.com/SciSharp/OptunaSharp/blob/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/.git-blame-ignore-revs) lists the documentation commit so code history stays traceable.

- **Ten [Methods pages](https://scisharp.github.io/OptunaSharp/docs/methods/index.html)** - Each page compares a published algorithm with the shipped sampler and includes [runnable experiments](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/examples/methods). The [paper audit](https://github.com/SciSharp/OptunaSharp/blob/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/docs/qa/PAPER_AUDIT.md) documents 62 findings, including open issues and deliberate differences.
- [`bash test/run-both.sh`](https://github.com/SciSharp/OptunaSharp/blob/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/test/run-both.sh) runs the selected tests with .NET hardware intrinsics enabled and disabled. CI covers Core, satellite, interop and package parity in both modes.

<details>
<summary>Articles, algorithm comparisons and examples</summary>

- **[Articles](https://scisharp.github.io/OptunaSharp/docs/articles/index.html)** - Six C# articles cover getting started, hyperparameter optimization, random forests, CMA-ES, feature selection and the LightGBM tuner.
- **Evolution strategies** - [SNES](https://scisharp.github.io/OptunaSharp/docs/methods/snes.html), [xNES](https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html) and [OpenAI-ES](https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html) explain how the update rules differ. The xNES examples show the effect of search-space bounds on rotation invariance.
- **Multi-objective search** - [NSGA-II](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html), [SMS-EMOA](https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html), [NSGA-III](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html), [AGE-MOEA](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html) and [AGE-MOEA-II](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html) compare convergence, front coverage and survival selection.
- **Bayesian optimization** - [TuRBO](https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html) shows when to centre the trust region on the best observation. [REMBO](https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html) illustrates how larger embeddings can stall at the search-space boundaries.
- **Pymoo** - The documentation clarifies that `PymooAlgorithmOptions.MutationProbability` controls the chance of mutating an offspring. Each variable then has its own probability.

</details>

#### Dependencies

The Core package targets .NET 8 and .NET 10 with NumSharp and NumSharp.Interop.OpenBLAS 0.81.0.

### Verification

#### Core and documentation checks at [30f55ef](https://github.com/SciSharp/OptunaSharp/commit/30f55ef5c829c169ac4619f1c0dd5829c2ec5274)

The [Core performance changes](https://github.com/SciSharp/OptunaSharp/commit/ad4243a93ab7cab3e9dde204cecb442fa3fb77c2) include regression tests for TPE cache reuse, repeated kernel selections, trial isolation and journal replay. The test runs cover the Core changes, and the parity replay uses a fresh build of `30f55ef`.

| Windows x64 local check | .NET 8 | .NET 10 |
|---|---:|---:|
| Core tests with intrinsics enabled | 2,714 passed, 1 skipped | 2,713 passed, 2 skipped |
| Core tests with intrinsics disabled | 2,714 passed, 1 skipped | 2,713 passed, 2 skipped |
| Byte-for-byte comparisons with 1.2.0 defaults | 232/232 matched | 232/232 matched |

The Core CI selection had **10,854 passes, 6 skips and 0 failures** across the four runs. It excludes `OpenBugs`, `HighMemory`, `RequiresPython` and `Slow`. Unfiltered runs had 37 failures per runtime and intrinsics setting, all tagged `OpenBugs`.

For the latest parity check, each runtime replayed 58 Core workloads with native SIMD, AVX2 disabled, AVX disabled and all managed hardware intrinsics disabled. All **464 comparisons** matched the saved 1.2.0 trial and metadata records byte for byte. Each configuration covered 58,616 trials. The records include trial number, state, ordered parameter names, types and objective values. Stress cases also check saved optimizer state. These results apply to the tested sequential studies.

The [GitHub documentation check](https://github.com/SciSharp/OptunaSharp/actions/runs/51799387608/job/160138789222) passed with **0 issues across 6,363 declarations**. The audit found 643 issues before the Core update and 831 immediately afterward. The documentation pass resolved all 831. All 20 source projects passed strict XML compilation on both target frameworks. A comparison before and after the documentation pass found identical compiled bodies for 5,960 Core methods on .NET 8 and 5,781 on .NET 10.

<details>
<summary>Earlier SIMD, Python adapter and release checks</summary>

#### Earlier SIMD checks for [45d1a5e](https://github.com/SciSharp/OptunaSharp/commit/45d1a5ec4cc213fe808d0b1f923dd050be4028d4)

The [regression tests](https://github.com/SciSharp/OptunaSharp/blob/45d1a5ec4cc213fe808d0b1f923dd050be4028d4/test/OptunaSharp.Tests/Samplers/VectorCandidateTests.cs) cover in-place and offset buffers, short inputs, signed zeros, NaN payloads, vector boundaries and random draw order. [TPE tests](https://github.com/SciSharp/OptunaSharp/blob/45d1a5ec4cc213fe808d0b1f923dd050be4028d4/test/OptunaSharp.Tests/Samplers/TpeCandidateSelectionTests.cs) also cover ties and one-bit changes to candidate scores.

| Coverage across .NET 8 and .NET 10 | Result |
|---|---|
| 58 Core workloads × 2 runtimes × 4 hardware settings | **464/464** matched the 1.2.0 trial and metadata records byte for byte |
| Core suite, intrinsics enabled | 5,289 passed, 5 skipped, 0 failed |
| Core suite, intrinsics disabled | 5,289 passed, 5 skipped, 0 failed |
| Focused two-lane tests, AVX disabled or AVX enabled without AVX2 | 344 passed, 0 failed |

Each replay configuration covered 58,616 trials. The four settings were native SIMD, AVX2 disabled, AVX disabled and all managed intrinsics disabled. The Core suite excluded OpenBugs, HighMemory, RequiresPython and Slow categories.

#### Earlier release verification

| Coverage | Result |
|---|---|
| Core workloads on .NET 8 and .NET 10 with hardware intrinsics enabled, AVX disabled and all managed intrinsics disabled | **348/348** matched 1.2.0 defaults |
| Extended comparison including four Python adapters, distributions, constraints, intermediate values and serialized trial attributes | **372/372** matched 1.2.0 defaults |
| Core tests with hardware intrinsics enabled | 5,237 successful, 3 platform-specific skips, 0 failures |
| Core tests with hardware intrinsics disabled | 5,237 successful, 3 platform-specific skips, 0 failures |
| Selected live Python checks | **600/600** successful |

The earlier extended comparison included `PyCmaSampler`, `PymooSampler`, `OptunaHubSampler` and `BoTorchSampler`. It checked distributions, intermediate values, constraints and serialized trial attributes.

</details>

### Performance against 1.2.0

The original release benchmarks measured median `Study.Optimize` times and managed allocations for seeded, in-memory studies on Windows x64, Intel Core i9-13900K, .NET 10 Release and NumSharp 0.81.0. All 58 workloads ran faster and allocated less memory. These timings predate the later SIMD and storage changes. Cheap objectives make sampler and storage costs visible. When model training dominates a study, the overall speedup can be smaller.

| One seeded study per Core sampler | Result |
|---|---:|
| Faster samplers | 32 of 32 |
| At least twice as fast | 16 of 32 |
| Geometric mean speedup | **2.44×** |
| Median speedup | 2.02× |
| Total managed allocations | 1,728.08 → 591.44 MiB |
| Allocation reduction | **65.8%** |

The **vs Rustuna** column uses the separate Windows comparison below. It shows native Rustuna’s median time divided by OptunaSharp’s median time, except for CMA-ES, which uses the Python binding. A dash means no matching comparison.

| Selected workload | Trials | 1.2.0 | 1.3.0 | vs 1.2.0 | vs Rustuna | Managed allocations | Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid search | 1,000 | 39.88 ms | 1.85 ms | **21.52×** | — | 56.26 → 2.73 MiB | 95.1% |
| Random search | 5,000 | 14.00 ms | 10.00 ms | **1.40×** | x1.38 | 16.85 → 14.79 MiB | 12.2% |
| TPE, multivariate | 500 | 80.31 ms | 51.92 ms | **1.55×** | x0.82 | 35.92 → 19.81 MiB | 44.9% |
| TPE, grouped mixed space | 300 | 99.43 ms | 26.58 ms | **3.74×** | — | 85.78 → 10.59 MiB | 87.7% |
| Sobol QMC | 3,000 | 14.47 ms | 8.50 ms | **1.70×** | x3.00 | 16.66 → 10.43 MiB | 37.4% |
| CMA-ES | 3,000 | 55.51 ms | 45.03 ms | **1.23×** | x1.89 (Python) | 78.54 → 63.59 MiB | 19.0% |
| NSGA-II, two objectives | 3,000 | 32.30 ms | 18.03 ms | **1.79×** | x1.69 | 27.38 → 17.20 MiB | 37.2% |
| LM-CMA | 1,000 | 39.29 ms | 9.28 ms | **4.23×** | — | 39.58 → 8.95 MiB | 77.4% |
| LM-CMA with pruning | 300 | 14.29 ms | 2.44 ms | **5.86×** | — | 21.31 → 2.47 MiB | 88.4% |
| SMS-EMOA | 1,000 | 32.78 ms | 14.07 ms | **2.33×** | — | 45.97 → 15.80 MiB | 65.6% |
| SMS-EMOA, all nondominated | 300 | 27.65 ms | 7.83 ms | **3.53×** | — | 49.03 → 10.18 MiB | 79.2% |
| MOEA/D, two objectives | 1,000 | 31.83 ms | 6.42 ms | **4.96×** | — | 21.05 → 7.54 MiB | 64.2% |
| TuRBO | 30 | 318.50 ms | 91.88 ms | **3.47×** | — | 208.04 → 57.89 MiB | 72.2% |

<details>
<summary>Timing and allocations for all 32 Core samplers</summary>

| Family | Sampler | Study | 1.2.0 | 1.3.0 | vs 1.2.0 | vs Rustuna | Allocated per study |
|---|---|---|---:|---:|---:|---:|---|
| **Random search** | `RandomSampler` | 5,000 trials, 6 floats | 14.00 ms | 10.00 ms | **1.40×** | x1.38 | 16.85 → 14.79 MiB (−12.2%) |
| **Grid and brute force** | `GridSampler` | 1,000 trials, 1,000-point grid | 39.88 ms | 1.85 ms | **21.52×** | — | 56.26 → 2.73 MiB (−95.1%) |
|  | `BruteForceSampler` | 1,000 trials, 1,000-point grid | 283.66 ms | 74.40 ms | **3.81×** | — | 209.38 → 52.44 MiB (−75.0%) |
| **TPE** | `TPESampler` | 500 trials, 6 floats | 80.31 ms | 51.92 ms | **1.55×** | x0.82 | 35.92 → 19.81 MiB (−44.9%) |
|  | `PartialFixedSampler` | 200 trials, one fixed parameter | 17.89 ms | 11.73 ms | **1.52×** | — | 7.76 → 4.09 MiB (−47.3%) |
| **Quasi-Monte Carlo** | `QMCSampler` | 3,000 trials, Sobol | 14.47 ms | 8.50 ms | **1.70×** | x3.00 | 16.66 → 10.43 MiB (−37.4%) |
| **CMA-ES** | `CmaEsSampler` | 3,000 trials, 6 floats | 55.51 ms | 45.03 ms | **1.23×** | x1.89 (Python) | 78.54 → 63.59 MiB (−19.0%) |
|  | `LmCmaSampler` | 1,000 trials, 6 floats | 39.29 ms | 9.28 ms | **4.23×** | — | 39.58 → 8.95 MiB (−77.4%) |
|  | `VkdCmaSampler` | 1,000 trials, 6 floats | 34.52 ms | 8.12 ms | **4.25×** | — | 32.24 → 7.83 MiB (−75.7%) |
| **Population** | `DifferentialEvolutionSampler` | 1,000 trials, 6 floats | 54.06 ms | 8.31 ms | **6.50×** | — | 34.65 → 7.67 MiB (−77.9%) |
|  | `PsoSampler` | 1,000 trials, 6 floats | 65.78 ms | 11.17 ms | **5.89×** | — | 51.73 → 9.86 MiB (−80.9%) |
| **Evolution strategies** | `SnesSampler` | 1,000 trials, 6 floats | 32.67 ms | 7.54 ms | **4.33×** | — | 28.93 → 7.53 MiB (−74.0%) |
|  | `XnesSampler` | 1,000 trials, 6 floats | 40.95 ms | 14.39 ms | **2.85×** | — | 38.42 → 15.72 MiB (−59.1%) |
|  | `OpenAiEsSampler` | 1,000 trials, 6 floats | 32.68 ms | 7.48 ms | **4.37×** | — | 29.49 → 7.64 MiB (−74.1%) |
| **JANUS** | `JanusSampler` | 1,000 trials, 6 floats | 28.61 ms | 13.01 ms | **2.20×** | — | 48.95 → 12.21 MiB (−75.1%) |
|  | `JanusDeSampler` | 1,000 trials, 6 floats | 25.17 ms | 10.34 ms | **2.43×** | — | 44.16 → 8.45 MiB (−80.9%) |
| **Multi-objective** | `NSGAIISampler` | 3,000 trials, 6 floats, 2 objectives | 32.30 ms | 18.03 ms | **1.79×** | x1.69 | 27.38 → 17.20 MiB (−37.2%) |
|  | `NSGAIIISampler` | 1,500 trials, 6 floats, 3 objectives | 14.71 ms | 9.56 ms | **1.54×** | — | 14.78 → 9.19 MiB (−37.8%) |
|  | `NSGAIIICptSampler` | 1,000 trials, 6 floats, 3 objectives | 11.57 ms | 6.31 ms | **1.83×** | — | 14.44 → 6.06 MiB (−58.0%) |
|  | `MoeaDSampler` | 1,000 trials, 6 floats, 2 objectives | 31.83 ms | 6.42 ms | **4.96×** | — | 21.05 → 7.54 MiB (−64.2%) |
|  | `SmsEmoaSampler` | 1,000 trials, 6 floats, 2 objectives | 32.78 ms | 14.07 ms | **2.33×** | — | 45.97 → 15.80 MiB (−65.6%) |
|  | `AgeMoea2Sampler` | 1,000 trials, 6 floats, 3 objectives | 13.09 ms | 8.43 ms | **1.55×** | — | 13.18 → 6.62 MiB (−49.8%) |
|  | `AgeMoea2CptSampler` | 1,000 trials, 6 floats, 3 objectives | 15.02 ms | 8.24 ms | **1.82×** | — | 17.89 → 6.62 MiB (−63.0%) |
|  | `RveaSampler` | 1,000 trials, 6 floats, 3 objectives | 10.75 ms | 6.22 ms | **1.73×** | — | 12.02 → 5.75 MiB (−52.2%) |
| **JANUS multi-objective** | `JanusMooCmixSampler` | 500 trials, 6 floats, 2 objectives | 6.49 ms | 4.70 ms | **1.38×** | — | 7.37 → 4.99 MiB (−32.3%) |
|  | `JanusSmsEmoaCmixSampler` | 500 trials, 6 floats, 2 objectives | 15.89 ms | 7.17 ms | **2.21×** | — | 19.79 → 7.74 MiB (−60.9%) |
|  | `JanusAgeMoea2CmixSampler` | 500 trials, 6 floats, 2 objectives | 7.19 ms | 5.10 ms | **1.41×** | — | 8.07 → 4.93 MiB (−38.9%) |
|  | `JanusAgeMoea2CmixCptSampler` | 500 trials, 6 floats, 2 objectives | 7.96 ms | 5.13 ms | **1.55×** | — | 10.32 → 4.93 MiB (−52.2%) |
| **Bayesian optimization** | `GPSampler` | 40 trials, 6 floats | 41.75 ms | 39.20 ms | **1.07×** | — | 21.79 → 10.92 MiB (−49.9%) |
|  | `TurboSampler` | 30 trials, 6 floats | 318.50 ms | 91.88 ms | **3.47×** | — | 208.04 → 57.89 MiB (−72.2%) |
|  | `RandomEmbeddingSampler` | 30 trials, 6 floats, 2-D embedding | 158.18 ms | 114.75 ms | **1.38×** | — | 243.69 → 146.84 MiB (−39.7%) |
|  | `SaasboSampler` | 16 trials, 6 floats, 16 warm-up steps | 136.80 ms | 58.26 ms | **2.35×** | — | 272.77 → 24.70 MiB (−90.9%) |

</details>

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

### SIMD tuning on .NET 8 and .NET 10

[Commit 45d1a5e](https://github.com/SciSharp/OptunaSharp/commit/45d1a5ec4cc213fe808d0b1f923dd050be4028d4) tunes when the samplers use SIMD based on vector width, input size and the .NET runtime. It groups scalar `Math.Exp` calls on .NET 8, preserves NumPy’s addition order for short sums, and reduces repeated bounds checks in TPE and uniform crossover. No new runtime flag is required.

The largest reductions in study time were on .NET 8. The 40-trial GP study fell from **188.44 to 44.02 ms**, while the same study on .NET 10 was nearly unchanged. The following measurements compare [163f2ef → 45d1a5e](https://github.com/SciSharp/OptunaSharp/compare/163f2ef94e2b3cdec149eb6c420a115246ad8f74...45d1a5ec4cc213fe808d0b1f923dd050be4028d4). These measurements predate the TPE and storage changes in `ad4243a`.

| Seeded study | Trials | .NET 8 before → after | Time change | .NET 10 before → after | Time change |
|---|---:|---:|---:|---:|---:|
| Random search | 5,000 | 15.89 → 15.79 ms | −0.7% | 16.05 → 16.60 ms | +3.4% |
| Multivariate TPE | 500 | 139.76 → 45.26 ms | **−67.6%** | 56.86 → 44.72 ms | **−21.4%** |
| JANUS-MOO | 500 | 4.99 → 5.19 ms | +4.0% | 4.95 → 5.28 ms | +6.7% |
| GP | 40 | 188.44 → 44.02 ms | **−76.6%** | 41.64 → 41.34 ms | −0.7% |
| TuRBO | 30 | 422.60 → 95.71 ms | **−77.4%** | 94.89 → 94.50 ms | −0.4% |
| SAASBO | 16 | 165.18 → 64.60 ms | **−60.9%** | 61.40 → 59.02 ms | −3.9% |

Negative percentages mean less time. These are median `Study.Optimize` times after three warmups and ten measured rounds per build. The two builds alternated on the same logical CPU with .NET intrinsics enabled. The runs used Windows x64 Release builds on a shared Intel Core i9-13900K. All seeded fingerprints matched. Small timing differences are uncertain.

#### JANUS-MOO crossover

[Uniform crossover](https://github.com/SciSharp/OptunaSharp/blob/45d1a5ec4cc213fe808d0b1f923dd050be4028d4/src/OptunaSharp.Core/Samplers/Nsgaii/Crossovers/UniformCrossover.cs#L61) now checks the input spans once and loads vectors by offset. It saves the last block before writing the child so overlapping stores preserve the original random draws. **The crossover itself was faster in all 28 comparison groups.** The complete JANUS-MOO study took 4.0% longer on .NET 8 and 6.7% longer on .NET 10 in this sample.

<details>
<summary>Two-lane and four-lane measurements against scalar crossover</summary>

| Runtime | Double lanes | Previous PR head | Scalar fallback | Updated | Less time vs previous head |
|---|---|---:|---:|---:|---:|
| .NET 8 | 2, AVX disabled | 12.21 ns | 12.59 ns | 8.92 ns | 27.0% |
| .NET 8 | 2, AVX without AVX2 | 12.05 ns | 12.14 ns | 8.36 ns | 30.6% |
| .NET 8 | 4, AVX2 | 16.56 ns | 12.05 ns | 9.93 ns | 40.1% |
| .NET 10 | 2, AVX disabled | 11.53 ns | 10.47 ns | **7.82 ns** | 32.1% |
| .NET 10 | 2, AVX without AVX2 | 10.97 ns | 11.77 ns | 8.00 ns | 27.1% |
| .NET 10 | 4, AVX2 | 10.15 ns | 10.22 ns | **9.65 ns** | 5.0% |

Each timing replays 361 six-coordinate crossovers from the same seeded study and includes restoring the draw buffer. Only the crossover branch was disabled in the scalar comparison. Each group ran all three builds in balanced order over 36 rounds. Each runtime used six groups with AVX disabled, two with AVX alone and six with AVX2. Every selected double matched the scalar result bit for bit.

</details>

### OptunaSharp and Rustuna across 33 workloads

OptunaSharp 1.3.0 had a lower median time on **17 of 30** workloads against native [Rustuna](https://github.com/optuna/rustuna/tree/python-v0.3.1) and **19 of 31** against its Python binding. Across the 33 workloads, the geometric mean of the available ratios was **x1.14** against Rust and **x1.27** against Python.

With six parameters, OptunaSharp completed 3,000 Sobol trials in **13.26 ms** versus **39.76 ms** for native Rustuna. Native Rustuna took less time in eight of nine continuous multivariate TPE studies, all four random searches with at least 10,000 trials and the journal study.

All times are **median wall times in milliseconds**. Each ratio divides Rustuna’s time by OptunaSharp’s before rounding. Above x1.00 favors OptunaSharp, below x1.00 favors Rustuna, and a dash means the interface was not measured.

These studies ran one trial at a time on Windows x64 with an Intel Core i9-13900K, .NET 10 Release, native Rustuna built from the linked source and the Rustuna 0.3.1 Python binding. **Background CPU load makes small differences uncertain.**

<details>
<summary>All 33 Rustuna comparisons and measurement details</summary>

#### Six parameters

| Workload | Trials | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---|---:|---:|---:|---:|---:|---:|
| Random search | 5,000 | 15.92 | 22.01 | x1.38 | 32.53 | x2.04 |
| Multivariate TPE | 500 | 94.75 | 77.62 | x0.82 | 80.73 | x0.85 |
| Independent TPE | 500 | 212.85 | 239.01 | x1.12 | 247.08 | x1.16 |
| TPE, mixed space | 500 | 105.69 | 277.35 | x2.62 | 288.97 | x2.73 |
| TPE, two objectives | 300 | 82.55 | 104.58 | x1.27 | 111.67 | x1.35 |
| NSGA-II, two objectives | 3,000 | 29.75 | 50.33 | x1.69 | 72.67 | x2.44 |
| NSGA-II, one objective | 3,000 | 30.01 | 55.98 | x1.87 | 74.34 | x2.48 |
| CMA-ES | 3,000 | 81.71 | — | — | 154.59 | x1.89 |
| Sobol QMC | 3,000 | 13.26 | 39.76 | x3.00 | — | — |

#### Wide search spaces

| Workload | Trials | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---|---:|---:|---:|---:|---:|---:|
| Random search, 1,000D | 200 | 81.66 | 119.10 | x1.46 | 141.89 | x1.74 |
| Multivariate TPE, 100D | 150 | 207.76 | 122.23 | x0.59 | 139.29 | x0.67 |
| Independent TPE, 100D | 150 | 456.71 | 514.26 | x1.13 | 471.12 | x1.03 |
| CMA-ES, 200D | 100 | 200.57 | — | — | 202.75 | x1.01 |
| Sobol QMC, 40D | 3,000 | 66.96 | 204.59 | x3.06 | — | — |

#### Long studies

| Workload | Trials | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---|---:|---:|---:|---:|---:|---:|
| Random search, 4D | 50,000 | 267.00 | 136.00 | x0.51 | 229.15 | x0.86 |
| Multivariate TPE, 40D | 1,000 | 1,397.27 | 1,187.55 | x0.85 | 1,342.15 | x0.96 |
| TPE, two objectives, 40D | 1,000 | 4,438.97 | 6,664.55 | x1.50 | 6,554.76 | x1.48 |
| NSGA-II, two objectives, 40D | 10,000 | 498.29 | 753.87 | x1.51 | 999.22 | x2.01 |
| CMA-ES, 40D | 10,000 | 1,140.49 | — | — | 1,349.58 | x1.18 |

#### Parameter importance and storage

| Workload | Trials | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---|---:|---:|---:|---:|---:|---:|
| PED-ANOVA | 1,000 | 3.19 | 5.03 | x1.57 | 5.51 | x1.72 |
| SQLite, random search | 100 | 2,159.65 | 2,192.46 | x1.02 | 2,416.81 | x1.12 |
| Journal file, random search | 100 | 1,103.82 | 982.10 | x0.89 | 880.15 | x0.80 |

PED-ANOVA times one importance evaluation on 1,000 supplied trials. For SQLite and journal storage, we timed the entire study with one writer and a fresh file on the same drive.

#### Random search with six parameters

| Trials | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 2.34 | 4.27 | x1.83 | 5.69 | x2.43 |
| 5,000 | 13.50 | 24.33 | x1.80 | 38.68 | x2.87 |
| 10,000 | 40.72 | 35.61 | x0.87 | 63.29 | x1.55 |
| 20,000 | 119.26 | 72.81 | x0.61 | 117.92 | x0.99 |
| 50,000 | 289.80 | 177.07 | x0.61 | 269.86 | x0.93 |

The 5,000-trial study appears twice because the scaling test used a separate set of measurements.

#### Multivariate TPE with 250 trials

| Parameters | OptunaSharp | Native Rustuna | vs native | Rustuna (Python) | vs Python |
|---:|---:|---:|---:|---:|---:|
| 2 | 12.84 | 15.04 | x1.17 | 13.32 | x1.04 |
| 6 | 24.25 | 18.77 | x0.77 | 22.17 | x0.91 |
| 12 | 47.43 | 40.18 | x0.85 | 38.01 | x0.80 |
| 20 | 69.89 | 60.82 | x0.87 | 59.44 | x0.85 |
| 40 | 163.16 | 109.38 | x0.67 | 122.95 | x0.75 |
| 100 | 410.42 | 262.81 | x0.64 | 286.01 | x0.70 |

#### How we measured

Each library used seeds 0, 17 and 97 on the same search spaces and inexpensive objectives. The tables report the median of the process medians after warm-up. For the first two tables and PED-ANOVA we used six processes per implementation and five timed runs per process. For the remaining studies we used three processes each, with three timed runs for scaling and two for long studies and storage.

OptunaSharp and Rustuna use different random streams, so these timings tell us how long the studies took. We did not compare solution quality.

</details>
