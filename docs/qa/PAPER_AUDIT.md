# Paper audit

What reading each method's paper whole turned up: every place where OptunaSharp's implementation or documentation
departs from the paper, and every other problem found on the way. The audit is step 3 of the
[paper-page standard](../METHOD_PAGES.md): a page is rewritten only after its paper has been read whole and its rows
are here. The owner asked for the list on 2026-12-17 ("collect those and other problems as well and show them to me").

How to read a row:

- **Kind**: *citation* (a wrong section, algorithm or equation number), *behavior* (the code does something the paper
  does not), *claim* (a page states something our runs or the paper contradict), *bug*, *docs*.
- **Status**: *fixed* (with the commit that fixed it), *open — owner decision* (a behavior change that would move
  seeded trajectories or the public surface), *open* (to investigate).
- Places in the paper are as the cited version prints them. Code places are `file:line` at the time of the audit.

IDs run on across pages: the next free one is **PA-7**.

## Natural Evolution Strategies — SNES and xNES

Paper: Wierstra, Schaul, Glasmachers, Sun, Peters and Schmidhuber, “Natural Evolution Strategies”, JMLR 15 (2014)
949–980 (paper-gateway conversion `80ec84951836e76f`). Read whole on 2026-12-17: pages 1–32, the BBOB result figures
and tables of pages 23–25 as figures, the algorithm boxes and Table 1 checked on the page images. Pages:
[SNES](../website-src/docs/methods/snes.md); [xNES](../website-src/docs/methods/xnes.md) is rewritten later and
keeps its rows here.

| ID | Kind | The paper | OptunaSharp | Evidence | Status |
|---|---|---|---|---|---|
| PA-1 | citation | Separable NES is **Algorithm 6, §3.5**; Table 1 (the defaults) is in §5.1; there is no Algorithm 7. | `SnesOptimizer.cs` (header, class summary), `SnesSampler.cs` (header) and `snes.md` cited "§5.1, Algorithm 7". | paper pp. 17–18, 21 | fixed with the SNES page |
| PA-2 | citation | xNES is **Algorithm 5, §3.4**; §4 is the connection to CMA-ES and Algorithm 4 is adaptation sampling. | `XnesOptimizer.cs` (header, implementation note, class summary), `XnesSampler.cs` (header) and `xnes.md` cited "§4, Algorithm 4". The implementation note's point (the box samples with Bᵀ but updates the mean with B) is right, for Algorithm 5's box. | paper pp. 16–18 | code fixed with the SNES page; `xnes.md` with its rewrite |
| PA-3 | behavior | Algorithm 6 updates μ and σ with the drawn standard-normal samples `s_k`. The paper's search space is unbounded. | `SnesSampler` tells each member as **evaluated** (`TellsAskedCandidates` is false): the candidate after the clamp to the `[0,1]` box and the snap to int/step grids. `SnesOptimizer.Tell` rebuilds `s = (x − μ)/σ` from it (`SnesOptimizer.cs:117-125`), which is not the drawn `s` whenever a coordinate was clamped or snapped. QA-91 (2026-12-11) moved xNES to the asked point; SNES and OpenAI-ES still use the evaluated one. | `EvolutionStrategySampler.cs:196-205`, `SnesOptimizer.cs:117-125` | open — owner decision (telling as asked changes seeded SNES trajectories) |
| PA-4 | behavior | The experiments restart a run when the d-th root of det Σ falls below 10⁻²⁰, within 10⁵·d evaluations (§5.2). | The ES samplers never restart; `SnesOptimizer` floors each σ at 10⁻³⁰⁰ instead. A run that converges early stays converged for the rest of the study. | paper p. 21; `SnesOptimizer.cs:153` | open — owner decision (document, or add an optional restart) |
| PA-5 | claim | §5.3: SNES "should show considerably worse performance in the presence of highly dependent variables" than xNES. | `snes.md` said xNES or `CmaEsSampler` "will do better" on Rosenbrock. Our runs (d = 10, 10 seeds, medians): at 2,000 trials CMA-ES 4.24 < SNES 7.17 < xNES 18.6; at 5,000 xNES 2.86 < SNES 6.18; at 20,000 xNES 8.1e-19, SNES 4.09. True for CMA-ES at every budget, for xNES only from about 5,000 trials. | `examples/methods/snes/SnesRuns.cs` | fixed with the SNES page (says what the runs show) |
| PA-6 | bug | xNES is rotation invariant and among the best BBOB algorithms on rotated, ill-conditioned functions (§5.2). The BBOB functions are evaluated anywhere: no clamping. | On a rotated ellipsoid (condition 10⁶, d = 10, `[-5, 5]^10`, 10 seeds) `XnesSampler` stalls: median best 5.6e4 at 2,000 trials and still 5.2e4 at 20,000, while `CmaEsSampler` reaches 1.8e-14 at 5,000. Seed 0 at 3,000 trials: σ = 0.046, not collapsed, but the covariance's largest eigenvalue is 0.54 in the unit box (a standard deviation of 0.73 box widths), so most candidates are clamped. The clamp moves a candidate along the steep rotated directions too, and since QA-91 the optimizer is told the asked point with the clamped point's value, so the ranking it learns from no longer matches the points it is told. Optuna's CMA-ES resamples a candidate until it is inside the box. | `examples/methods/snes/SnesRuns.cs` (the 10-seed medians); `examples/methods/xnes/XnesStallDiagnostic.cs` (σ and the covariance's eigenvalues, read from the `xnes:optimizer` system attrs) | open — owner decision (for example resample until inside the box, as Optuna's CMA-ES does) |
