# OptunaSharp 1.2.0 - Paper Alignment, Performance & Memory Release

1.2.0 is the same Optuna 5.0.0, with CMA-ES brought in line with its papers and every sampler family cheaper again. A paper audit found that Optuna's CMA-ES never learns categorical parameters: they are a random draw beside the search. OptunaSharp now learns them with CatCMA with margin, and its margin correction is SciPy's to the bit.
Two more performance passes kept every seeded result bit for bit: against 1.1.0, random search, the GP and CMA-ES over 200 parameters run more than twice as fast, NSGA-II 1.8x, TPE 1.7x, and the studies allocate up to ten times less memory.
The hot loops now use the CPU's vector instructions (SSE, AVX2, AVX-512 or NEON), each with a scalar fallback that gives the same bits, and an opt-in fast-math mode makes TPE up to 1.4x faster still.

### 🧭 Overview
- **CMA-ES learns categorical parameters** - `CmaEsSampler` samples a space with a categorical parameter with CatCMA with margin (Hamano et al., 2025; cmaes 0.13.1's `CatCMAwM`, ported bit for bit), one distribution over the continuous, integer and categorical parameters. Optuna's sampler hands categoricals to its independent sampler, so the rewarded choices stayed at their uniform share where NSGA-II reached 81-86 %. On by default; `learnCategoricals: false` gives Optuna's trials bit for bit.
- **CMA-ES with margin is bit-exact** - SciPy's `ndtr` and `gammaincinv` ported line for line, so `withMargin: true` follows Optuna's studies all the way: they had matched for the first 217-237 trials, then drifted (4-96 ULP, growing to 1e-11 relative over 6,000 trials).
- **Faster than 1.1.0 on the same seeds** - random search `x2.4`, GP `x2.2` (`x2.0` over 30 parameters), CMA-ES `x1.3` to `x2.3`, NSGA-II `x1.8`, TPE `x1.7`, NSGA-III `x1.6`, multi-objective TPE `x1.4`, QMC `x1.5`, GridSampler `x11`; allocations up to 10x smaller (random search over 40 parameters, 10,000 trials: 654 MiB -> 102 MiB; the GP: 440 MiB -> 110 MiB and 30 -> 2 full collections). Every seeded study gives 1.1.0's trials bit for bit, except CMA-ES with margin and CMA-ES over categorical parameters (both above).
- **TPE no longer pays for QA-84** - 1.1.0 summed TPE's continuous log densities through NumSharp's `np.sum` to get NumPy's order, which made TPE 27-66 % slower; 1.2.0 computes the same order in registers.
- **CPU acceleration with a fallback** - the GP's kernel rows, Matérn kernel and gradient matrices, TPE's log-sum-exp, `erf` and kernel-width bins, `LinAlg`'s sweeps and pairwise sums and CMA-ES's stored-state hex run a vector at a time, and scrambled Sobol' counts bits with the CPU's popcount; seeded results are identical with hardware intrinsics on or off and at 512-bit vector width.
- **Opt-in fast math** - `OptunaSharp.FastMath.Enabled` (or `OPTUNASHARP_FASTMATH=1`): TPE `x1.11` to `x1.43` on top (10-30 % less time), through a deterministic vector exponential and Wichura's AS241 normal quantiles. Not Optuna's bits, but the same bits at every vector width and on Windows and Linux; off by default.

### 📈 Measured against 1.1.0
1.1.0's source (`main` at `40f6be7`) against the 1.2.0 candidate (`60a1c7f`), both built on NumSharp 0.81.0, Release, net10.0, seed 0, and run side by side on two equal 2-core slots of a dual Xeon Platinum 8269CY (slots swapped every round): the median of 25 warm runs per round over 3 rounds, measured 2026-12-08. Speed-up is 1.1.0's time ÷ 1.2.0's. Every study except ¹ gives 1.1.0's trials bit for bit (the same seeded result hash).

| Family | Sampler | Study | 1.1.0 | 1.2.0 | Speed-up | Allocated per study |
|---|---|---|---:|---:|---:|---|
| **Random search** | `RandomSampler` | 5,000 trials, 6 floats | 54.7 ms | 23.2 ms | **x2.36** | 55.3 MiB → 17.3 MiB (−69 %) |
|  | `RandomSampler` | 5,000 trials, mixed space | 70.3 ms | 38.9 ms | **x1.81** | 59.1 MiB → 20.4 MiB (−66 %) |
|  | `RandomSampler` | 10,000 trials, 40 floats | 701 ms | 347 ms | **x2.02** | 654 MiB → 102 MiB (−84 %) |
|  | `RandomSampler` | 200 trials, 1,000 floats | 295 ms | 143 ms | **x2.06** | 312 MiB → 45.8 MiB (−85 %) |
| **Grid and brute force** | `GridSampler` | 1,000 trials, 1,000-point grid | 543 ms | 49.1 ms | **x11.07** | 565 MiB → 56.1 MiB (−90 %) |
|  | `BruteForceSampler` | 3,888 trials, 3,888 points | 9.61 s | 9.37 s | **x1.03** | 4,369 MiB → 4,023 MiB (−8 %) |
| **Gaussian process** | `GPSampler` | 100 trials, 6 floats | 2.21 s | 988 ms | **x2.24** | 440 MiB → 110 MiB (−75 %) |
|  | `GPSampler` | 40 trials, 30 floats | 585 ms | 287 ms | **x2.04** | 95.0 MiB → 55.9 MiB (−41 %) |
| **CMA-ES** | `CmaEsSampler` | 3,000 trials, 6 floats | 165 ms | 126 ms | **x1.31** | 103 MiB → 78.4 MiB (−24 %) |
|  | `CmaEsSampler` | 100 trials, 200 floats | 501 ms | 222 ms | **x2.26** | 471 MiB → 154 MiB (−67 %) |
|  | `CmaEsSampler` | 10,000 trials, 40 floats | 2.28 s | 1.55 s | **x1.47** | 1,677 MiB → 846 MiB (−50 %) |
|  | `CmaEsSampler` | 2,000 trials, mixed space ¹ | 114 ms | 99.6 ms | **x1.14** | 80.9 MiB → 86.4 MiB (+7 %) |
| **TPE ²** | `TPESampler` | 500 trials, 6 floats | 305 ms | 176 ms | **x1.74** | 59.5 MiB → 35.4 MiB (−40 %) |
|  | `TPESampler` | 500 trials, mixed space | 301 ms | 200 ms | **x1.50** | 62.9 MiB → 42.5 MiB (−32 %) |
|  | `TPESampler` | 1,000 trials, 40 floats | 4.19 s | 2.76 s | **x1.52** | 817 MiB → 606 MiB (−26 %) |
|  | `TPESampler` | 150 trials, 100 floats | 414 ms | 377 ms | **x1.10** | 131 MiB → 68.0 MiB (−48 %) |
|  | `TPESampler`, 2 objectives | 300 trials, 6 floats | 230 ms | 168 ms | **x1.37** | 65.5 MiB → 27.2 MiB (−58 %) |
|  | `TPESampler`, 2 objectives | 1,000 trials, 40 floats | 13.62 s | 9.69 s | **x1.41** | 2,403 MiB → 921 MiB (−62 %) |
| **Genetic and multi-objective** | `NSGAIISampler` | 3,000 trials, 6 floats | 76.0 ms | 42.2 ms | **x1.80** | 68.3 MiB → 27.3 MiB (−60 %) |
|  | `NSGAIISampler` | 3,000 trials, mixed space | 85.9 ms | 47.0 ms | **x1.83** | 70.9 MiB → 30.8 MiB (−57 %) |
|  | `NSGAIISampler`, 2 objectives | 10,000 trials, 40 floats | 896 ms | 578 ms | **x1.55** | 711 MiB → 263 MiB (−63 %) |
|  | `NSGAIIISampler`, 3 objectives | 3,000 trials, 40 floats | 264 ms | 167 ms | **x1.58** | 226 MiB → 80.7 MiB (−64 %) |
|  | `SmsEmoaSampler`, 2 objectives | 1,000 trials, 40 floats | 144 ms | 99.5 ms | **x1.45** | 127 MiB → 64.0 MiB (−49 %) |
|  | `MoeaDSampler`, 2 objectives | 2,000 trials, 40 floats | 346 ms | 255 ms | **x1.36** | 218 MiB → 94.3 MiB (−57 %) |
| **Quasi-Monte Carlo** | `QMCSampler` | 3,000 trials, 6 floats | 30.6 ms | 20.4 ms | **x1.50** | 27.6 MiB → 16.8 MiB (−39 %) |
|  | `QMCSampler` | 10,000 trials, 40 floats | 616 ms | 424 ms | **x1.45** | 473 MiB → 192 MiB (−59 %) |

¹ Different trials by design: CMA-ES now learns the categorical parameters with CatCMA with margin; `learnCategoricals: false` gives 1.1.0's and Optuna's trials.

² `TPESampler` with its defaults, as in Optuna 5: multivariate for one objective, independent for two. The three single-objective studies ran a second time as `multivariate: true` (the same studies, the same hashes): `x1.76`, `x1.51` and `x1.09`.

Mixed space: a float, a log-scaled float, an integer, a stepped integer and two categoricals of three and four choices. Allocated: the bytes the study allocated (`GC.GetTotalAllocatedBytes`), not its peak memory.

Opt-in `FastMath` (off by default; not Optuna's bits) against the default, on the same build and measured the same way:

| Sampler | Study | 1.2.0 | 1.2.0 + `FastMath` | Speed-up | Time saved | Against 1.1.0 ³ |
|---|---|---:|---:|---:|---:|---:|
| `TPESampler` | 500 trials, 6 floats | 171 ms | 140 ms | **x1.22** | 18 % | **x2.12** |
| `TPESampler` | 500 trials, mixed space | 196 ms | 169 ms | **x1.16** | 14 % | **x1.75** |
| `TPESampler` | 1,000 trials, 40 floats | 2.77 s | 2.50 s | **x1.11** | 10 % | **x1.68** |
| `TPESampler` | 150 trials, 100 floats | 375 ms | 283 ms | **x1.33** | 25 % | **x1.46** |
| `TPESampler`, 2 objectives | 300 trials, 6 floats | 164 ms | 124 ms | **x1.32** | 24 % | **x1.80** |
| `TPESampler`, 2 objectives | 1,000 trials, 40 floats | 10.01 s | 6.99 s | **x1.43** | 30 % | **x2.01** |

³ The two paired speed-ups multiplied: 1.1.0 → 1.2.0 from the first table, default → `FastMath` from this one. Each table is its own side-by-side run, so a study's 1.2.0 time differs between the two by up to 3.4 %.

## Detailed Breakdown
<details>
  <summary>Show All</summary>

### 📊 Dashboards & Docs
- **[Samplers](https://scisharp.github.io/OptunaSharp/docs/samplers.html)** - "Categorical parameters are learned": what CatCMA with margin does, how it matches OptunaHub's `catcmawm`, the margin's ceiling (one categorical of three choices: at most about 73 %), the options that keep Optuna's CMA-ES, and `catCmaEverySpace`; the support table marks categoricals as learned.
- **[pycma](https://scisharp.github.io/OptunaSharp/integrations/python/pycma.html)** - `CmaEsSampler` is bit-exact in every variant, with-margin included.
- **[`OptunaSharp.FastMath`](https://scisharp.github.io/OptunaSharp/api/OptunaSharp.FastMath.html)** - what fast math changes, what it was measured to gain, its accuracy and determinism, and when to use it.
- **[Porting plan](https://github.com/SciSharp/OptunaSharp/blob/main/docs/PORTING_PLAN.md)** - CMA-ES with margin's bit-exact port and its history; CatCMA with margin as a CMA-ES backend.

### ✨ New APIs & Modules
- `CmaEsSampler(learnCategoricals: true)` - on by default: a search space with a categorical parameter is sampled with CatCMA with margin exactly as OptunaHub's `catcmawm` sampler (registry commit `403c2a27`) samples it, trial for trial; the optimizer's state is cmaes' own pickle, byte-identical to Python's, so Python can read it. `x0`, `useSeparableCma`, `lrAdapt`, `sourceTrials` and integer grids over 65,536 cells keep Optuna's CMA-ES, with a warning - `8bccf7a` (+ `06955d3`).
- `CmaEsSampler(catCmaEverySpace: true)` - off by default: numeric-only spaces of two or more parameters go to CatCMA too, so their integers get CatCMA's margin - `19fc29a`.
- `OptunaSharp.FastMath` - `Enabled`, or the `OPTUNASHARP_FASTMATH` environment variable read at start-up: TPE's log-sum-exp through a deterministic fdlibm vector exponential, and its truncated-normal quantiles from Wichura's AS241 instead of Optuna's Newton steps; process-wide, read at the start of each sampler computation - `a93a1fe`, `d5013f7` (+ `f67bb81`).

### ⚡ Performance
*Ratios are 1.1.0 ÷ 1.2.0 time - higher is better (`x2` = twice 1.1.0's speed) - from the run under "Measured against 1.1.0" above, where every study is in the tables; allocations in MiB. Every line keeps seeded results bit for bit unless it says otherwise.*
- `x2.4` - `RandomSampler`, 5,000 trials over 6 floats: a suggestion allocates nothing per call (no one-parameter transform, no `_get_latest_trial` view the random sampler cannot see, no closures), a trial's dictionaries are sized up front, and a new trial's writes stay in place; 55 MiB -> 17 MiB. Over 1,000 floats `x2.1` (312 MiB -> 46 MiB); over 40 floats, 10,000 trials `x2.0` (654 MiB -> 102 MiB) - `8441931`, `69de2b3`, `3a44dc8`, `6e7729b`.
- `x11.1` - `GridSampler`, a 1,000-point grid: the sampler compares its own search-space attribute once instead of on every trial; 565 MiB -> 56 MiB - `3a44dc8`.
- `x2.2` - `GPSampler`, 100 trials over 6 floats (`x2.0` over 30 floats): the posterior over 2,048 candidates 64 rows at a time in pooled buffers, each symmetric pair once, the distance cube as contiguous planes built on first use, the Matérn kernel and the fit's gradient matrices a vector at a time, `C⁻¹` without L⁻¹'s structural zeros, `LinAlg`'s triangular sweep in register-held column blocks, independent sums side by side; 440 MiB -> 110 MiB, full collections 30 -> 2 per study - `5c2cb1f`, `0824b53`, `e08fc39`, `a596be0`, `123beca`, `bb6b143`, `ba4bfd0`.
- `x2.3` - `CmaEsSampler`, 100 trials over 200 floats: `B·diag(D)` once per eigendecomposition instead of once per sample, and the stored state's hex decoded and encoded in one vectorized pass; 471 MiB -> 154 MiB. Over 6 floats, 3,000 trials `x1.3`; over 40 floats, 10,000 trials `x1.5` (1,677 MiB -> 846 MiB) - `95f6cac`, `85e6272`.
- `x1.7` - `TPESampler`, 500 trials over 6 floats (its default, multivariate for one objective): QA-84's NumPy-order sums in registers, the below/above split by selection, the truncated normal on pooled scratch, the default weights reused, the mixture's log-sum-exp, Optuna's `erf` and the kernel-width bins a vector at a time, one history list per sampler; 59 MiB -> 35 MiB. Over a mixed space `x1.5`; over 40 floats, 1,000 trials `x1.5`; over 100 floats `x1.1` (131 MiB -> 68 MiB) - `99f22c2`, `f8bbbbe`, `5460d43`, `5911822`, `5bc6d82`, `3edfa8c`, `4e54ffe`.
- `x1.4` - multi-objective `TPESampler`, 300 trials over 6 floats and 1,000 over 40 (2,403 MiB -> 921 MiB): the non-domination sort peels its fronts in place and the split builds its loss rows without LINQ - `b29e173` (+ the TPE line).
- `x1.8` - `NSGAIISampler`, 3,000 trials over 6 floats and over a mixed space: unconstrained trials build no constraint dictionaries, `randint` draws in registers, dominance and the search-space intersection without LINQ. Two objectives over 40 floats, 10,000 trials `x1.55` (711 MiB -> 263 MiB) - `8356836`, `b29e173`.
- `x1.6` - `NSGAIIISampler`, three objectives over 40 floats, 3,000 trials (226 MiB -> 81 MiB): the relative search space handed out instead of copied on every trial, the fronts peeled in place, the transform's column list sized up front - `50a2515`, `b29e173`, `60a1c7f`.
- `x1.45` - `SmsEmoaSampler` and `x1.36` - `MoeaDSampler`, two objectives over 40 floats (127 MiB -> 64 MiB and 218 MiB -> 94 MiB): MOEA/D's offspring transform reads each parent's own parameters with no per-parent dictionary or NumSharp array - `8c0cd72`, `b29e173`.
- `x1.5` - `QMCSampler`, 3,000 trials over 6 floats (`x1.45` over 40 floats, 10,000 trials, 473 MiB -> 192 MiB), with the suggest-path lines above; scrambled Sobol' builds each dimension's scramble rows once and counts common bits with popcnt - `454d1d6`.
- `x1.03` - `BruteForceSampler`, 3,888 points: the search tree walks its children through the dictionary's own enumerator and draws without a one-element NumSharp array - `6e955b3`.
- Opt-in `FastMath`, against the default on the same build: TPE over 6 floats `x1.22` (18 % less time), over 100 floats `x1.33`, over a mixed space `x1.16`, over 40 floats `x1.11`; multi-objective TPE `x1.32` (300 trials) and `x1.43` (1,000 trials over 40 floats) - `a93a1fe`, `d5013f7`.

### 🎯 Parity & Fixes
- `CmaEsSampler(withMargin: true)` - the margin correction's `norm.cdf` and `chi2.ppf(q, df=1)` are line-for-line ports of SciPy 1.18.1's cephes `ndtr` and `gammaincinv` over the C runtime's `exp` / `log` / `pow`, as SciPy's compiled code calls them; with-margin studies had left Optuna's after the second margin correction - `3570bce`.
- `CmaEsSampler`'s CatCMA - sums pairwise where NumPy does, which NumPy picks from the summed array's memory layout, not from the axis the expression names: the integer centering's bias, and `y_w` and the rank-μ update with one mixed numeric dimension. The orders differ only from 8 terms on, which an IPOP restart's doubled population reaches; three new oracle cases at μ ≥ 8 reproduce it - `06955d3`.
- The GP's vector Matérn kernel - a NaN distance gives NaN in both forms; which NaN a product of two NaNs returns is the JIT's operand order, which .NET 8 and .NET 10 choose differently, so the bit-for-bit test compares NaN as NaN - `efe730b`.

### 🧰 Testing & Tooling
- CatCMA oracles - `CatCmaWmOracleTests` replays every ask and tell against cmaes 0.13.1, and `CatCmaWmPickleOracleTests` every stored state, continuing from Python's own pickles too; `CmaEsSamplerCategoricalTests` runs the sampler trial for trial against the vendored OptunaHub `catcmawm` reference, `learnCategoricals: false` against Optuna's `CmaEsSampler`, a journal round trip, and the learning itself (the rewarded choice above 0.65 against below 0.40) - `8bccf7a`, `19fc29a`, `06955d3`.
- SciPy's cephes, replayed - `ScipyCephesOracleTests` against a committed SciPy 1.18.1 corpus (1,517 `ndtr`, 1,517 `chi2.ppf`, 1,500 `gammaincinv` cases), and live full-state gates against Optuna with margin (every stored CMAwM pickle byte-identical over up to 420 trials) - `3570bce`.
- Every vector form tested lane by lane against its scalar twin - Matérn, `erf`, the log-sum-exp's max chains, pairwise sums, the kernel-width bins and the fast-math functions - and every step of both passes gated by a 29-study seeded probe, identical with AVX2, with SSE only, with hardware intrinsics off and at 512-bit vector width - `a596be0`, `5bc6d82`, `5911822`, `bb6b143`, `3edfa8c`, `a93a1fe`, `d5013f7`.
- Rustuna, the Optuna team's Rust port, vendored as a pinned reference submodule at `refs/rustuna` (python-v0.3.1) - `988c5d1`.
- The `pythonic` and `benchmarking` skills' frontmatter parses again - `cadd89e`.

### 💥 Breaking Changes
- `CmaEsSampler` over a search space with a categorical parameter learns it with CatCMA with margin: a seeded study over such a space gives different trials than in 1.1.0 (which matched Optuna's `CmaEsSampler`; they now match OptunaHub's `catcmawm` sampler), stores CatCMAwM's state, and warns where `x0`, `useSeparableCma`, `lrAdapt` or `sourceTrials` keep Optuna's path. A fleet mixing Python Optuna's `CmaEsSampler` with OptunaSharp workers over such a space needs `learnCategoricals: false`, which restores 1.1.0's and Optuna's trials bit for bit - `8bccf7a`, `06955d3`.
- `CmaEsSampler(withMargin: true)` seeded results move to Optuna's, bit for bit; a run that reproduced a 1.1.0 with-margin run changes after its second margin correction - `3570bce`.

</details>
