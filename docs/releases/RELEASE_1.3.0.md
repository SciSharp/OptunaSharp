# OptunaSharp 1.3.0 - Faster sampling, and workers that outlast their servers

OptunaSharp 1.3.0 ran **2.60× faster** by geometric mean across all 32 samplers and allocated **66.9% fewer managed bytes** than 1.2.0. All **464** comparisons with 1.2.0 defaults matched bit for bit on .NET 8 and .NET 10.

Every storage, cloud and Python integration also went through a production review, on real servers that restart, fail over, lose data or fall silent. It had 70 findings. All of them are fixed. Two are security problems, described below.

### 🧭 Overview

- 🛡️ **Workers look after themselves** — When a PostgreSQL, MySQL, Redis or gRPC server is away, a worker keeps its running trial, waits, and stores the result when the server is back. Redis workers put back what a failover has lost. A worker that is told to stop hands its trial to the next one. The new page [In production](https://scisharp.github.io/OptunaSharp/docs/production.html) follows a worker from its start to its end.
- 🔒 **Two security fixes** — They concern you if your PostgreSQL URL names a root certificate, or if you publish Plotly charts. The section on security says what to do.
- 🧰 **The command line opens PostgreSQL and MySQL** — `optunasharp` prints what Python's `optuna` prints, in 80 of 80 commands on the same databases.
- ☁️ **Cloudflare R2 works, and large files stream** — Every upload to R2 failed before. Artifacts of any size no longer pass through memory.
- ⚡ **TPE · 2.05× across 22 cases** — Candidates share kernel calculations. Scoring stops once a candidate can no longer win.
- 🪶 **Grid search · 56.26 → 2.54 MiB** — The sampler checks for exhaustion without listing every unvisited point.
- 🎯 **LM-CMA · 3.97× and SMS-EMOA · 2.79×** — LM-CMA reuses optimizer state. SMS-EMOA reuses sorted fronts for hypervolume calculations.

#### Also in 1.3.0

Ten [Methods guides](https://scisharp.github.io/OptunaSharp/docs/methods/index.html) compare the algorithms in the original papers with their C# implementations and include [runnable C# experiments](https://github.com/SciSharp/OptunaSharp/tree/a5f5ff48b59fb4f3f0f46cb64a535b564beaada1/examples/methods).

**Seven C# [Articles](https://scisharp.github.io/OptunaSharp/docs/articles/index.html)**

- [Hyperparameter Optimization in C# with OptunaSharp](https://scisharp.github.io/OptunaSharp/docs/articles/beginners-guide.html)
- [State-of-the-Art Machine Learning Hyperparameter Optimization in C#](https://scisharp.github.io/OptunaSharp/docs/articles/state-of-the-art-hpo.html)
- [Introduction to CMA-ES Based Sampler in C#](https://scisharp.github.io/OptunaSharp/docs/articles/cma-es-sampler.html)
- [Optimizing Random Forest Models: A Deep Dive into Hyperparameter Tuning in C#](https://scisharp.github.io/OptunaSharp/docs/articles/random-forest.html)
- [Feature Selection in C# with OptunaSharp](https://scisharp.github.io/OptunaSharp/docs/articles/feature-selection.html)
- [LightGBM Tuner: New OptunaSharp Integration for Hyperparameter Optimization](https://scisharp.github.io/OptunaSharp/docs/articles/lightgbm-tuner.html)
- [Bayesian Optimization Illustrated: A Visual Guide in C#](https://scisharp.github.io/OptunaSharp/docs/articles/bayesian-optimization.html)

### 🔒 Security

Both problems are in 1.0.0 to 1.2.0.

**`OptunaSharp.Storage.EFCore`: a PostgreSQL server's certificate was not checked with `sslmode=require` and a root certificate.** PostgreSQL's own library, and so Python Optuna, treats these two together as `verify-ca`. OptunaSharp encrypted the connection but accepted any server, so somebody between the worker and the database could read along, and get the password by asking for it.

- Affected: URLs with `sslmode=require` and a root certificate in `sslrootcert`, `PGSSLROOTCERT` or `~/.postgresql/root.crt`. `verify-ca` and `verify-full` were always checked.
- After the update such a URL refuses a server that your authority has not signed. We recommend `verify-full`, which also checks the name.
- If the connection crossed a network that you do not trust, change the database password.

**`OptunaSharp.Visualization.Plotly`: a name in a study could run as a script in the page of a chart.** A study, parameter, category or attribute called `</script><script>…` ran in the browser of everybody who opened the page.

- Affected: pages written from this package's charts with Plotly.NET's `SaveHtml`, `Show` or `toEmbeddedHTML`, if other people can name things in your studies.
- After the update the charts are safe without a change to your code. The new `ToHtml` and `WriteHtml` also protect text that you add to a chart yourself.
- Pages written before the update stay as they are. Write them again.

### Geometric means by sampler

87 configurations · Windows x64 · .NET 10 · Ratios above 1.00× favor OptunaSharp 1.3.0.<br>
Parentheses show paired cases / total cases. † CMA-ES uses the Python binding. Other entries in that column use native code.

| Sampler · cases | 1.2.0 ms | 1.3.0 ms | vs 1.2.0 | vs Rustuna | vs Optuna | Memory (MiB) · Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPE** · 22 | 136.98 | 66.69 | **2.05×** | 1.30× (20/22) | 45.47× (22/22) | 46.89 → 9.65 (79.4%) |
| **Random** · 10 | 42.63 | 15.25 | **2.80×** | 1.80× (10/10) | 111.15× (10/10) | 31.46 → 12.47 (60.4%) |
| **QMC** · 5 | 26.03 | 13.42 | **1.94×** | 2.57× (3/5) | 142.92× (5/5) | 21.42 → 12.48 (41.7%) |
| **NSGA-II** · 5 | 74.55 | 39.10 | **1.91×** | 1.65× (5/5) | 103.68× (5/5) | 49.06 → 29.51 (39.8%) |
| **CMA-ES** · 8 | 45.24 | 36.50 | **1.24×** | 1.47× (6/8)† | 35.67× (8/8) | 57.90 → 46.51 (19.7%) |
| **Partial fixed** · 1 | 21.38 | 9.96 | **2.15×** | — | 35.89× (1/1) | 7.76 → 2.02 (74.0%) |
| **Grid** · 1 | 61.03 | 1.88 | **32.47×** | — | 10,677.49× (1/1) | 56.26 → 2.54 (95.5%) |
| **Brute force** · 1 | 350.24 | 82.43 | **4.25×** | — | 35.85× (1/1) | 209.38 → 52.27 (75.0%) |
| **NSGA-III** · 1 | 17.84 | 12.64 | **1.41×** | — | 88.93× (1/1) | 14.78 → 8.93 (39.6%) |
| **Gaussian process** · 1 | 49.83 | 42.06 | **1.18×** | — | 45.75× (1/1) | 21.79 → 10.88 (50.1%) |
| **LM-CMA** · 3 | 29.72 | 7.49 | **3.97×** | — | — | 33.81 → 6.50 (80.8%) |
| **VkD-CMA** · 2 | 27.83 | 8.25 | **3.37×** | — | — | 26.16 → 7.33 (72.0%) |
| **Differential evolution** · 2 | 52.32 | 11.66 | **4.49×** | — | — | 35.94 → 9.80 (72.7%) |
| **PSO** · 2 | 54.86 | 12.56 | **4.37×** | — | — | 50.45 → 10.72 (78.7%) |
| **SNES** · 2 | 23.28 | 8.15 | **2.86×** | — | — | 21.86 → 6.78 (69.0%) |
| **xNES** · 2 | 18.18 | 7.54 | **2.41×** | — | — | 17.65 → 7.79 (55.9%) |
| **OpenAI-ES** · 2 | 24.31 | 7.79 | **3.12×** | — | — | 23.06 → 6.93 (70.0%) |
| **JANUS** · 1 | 33.31 | 13.17 | **2.53×** | — | — | 48.95 → 12.03 (75.4%) |
| **JANUS-DE** · 1 | 30.32 | 10.58 | **2.86×** | — | — | 44.16 → 8.28 (81.3%) |
| **NSGA-III CPT** · 1 | 13.90 | 6.46 | **2.15×** | — | — | 14.44 → 5.89 (59.2%) |
| **MOEA/D** · 1 | 37.19 | 6.61 | **5.63×** | — | — | 21.05 → 7.37 (65.0%) |
| **SMS-EMOA** · 3 | 24.41 | 8.75 | **2.79×** | — | — | 34.98 → 9.69 (72.3%) |
| **AGE-MOEA-II** · 1 | 15.86 | 9.13 | **1.74×** | — | — | 13.18 → 6.44 (51.2%) |
| **AGE-MOEA-II CPT** · 1 | 19.74 | 9.08 | **2.17×** | — | — | 17.89 → 6.44 (64.0%) |
| **RVEA** · 1 | 12.87 | 6.51 | **1.98×** | — | — | 12.02 → 5.56 (53.7%) |
| **JANUS-MOO CMIX** · 1 | 8.00 | 4.97 | **1.61×** | — | — | 7.37 → 4.91 (33.4%) |
| **JANUS SMS-EMOA CMIX** · 1 | 18.50 | 7.64 | **2.42×** | — | — | 19.79 → 7.65 (61.3%) |
| **JANUS AGE-MOEA-II CMIX** · 1 | 8.68 | 5.39 | **1.61×** | — | — | 8.07 → 4.84 (40.0%) |
| **JANUS AGE-MOEA-II CMIX CPT** · 1 | 9.39 | 5.64 | **1.66×** | — | — | 10.32 → 4.84 (53.1%) |
| **TuRBO** · 1 | 372.66 | 103.47 | **3.60×** | — | — | 208.00 → 57.88 (72.2%) |
| **REMBO** · 1 | 184.19 | 125.28 | **1.47×** | — | — | 243.69 → 146.84 (39.7%) |
| **SAASBO** · 1 | 159.04 | 60.75 | **2.62×** | — | — | 272.77 → 24.69 (90.9%) |

<details>
<summary>All measurements · 91 workloads, 6 SIMD studies and 6 crossover tests</summary>

Median times per workload. The first 48 rows have both comparisons. † marks the six CMA-ES measurements through the Python binding. The last two groups compare earlier SIMD builds.

| Study | 1.2.0 ms | 1.3.0 ms | vs 1.2.0 | vs Rustuna | vs Optuna | Memory (MiB) · Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random** › Uniform · 5,000 trials · 6D | 14.87 | 6.14 | **2.42×** | 2.44× | 117.52× | 16.85 → 6.20 (63.2%) |
| &emsp;↳ Uniform · 2,000 trials · 40D | 35.65 | 15.28 | **2.33×** | 1.80× | 111.35× | 20.51 → 15.39 (24.9%) |
| &emsp;↳ Mixed · 5,000 trials · 6D | 30.04 | 10.88 | **2.76×** | 1.32× | 82.20× | 19.90 → 13.49 (32.2%) |
| **TPE** › Multivariate · 500 trials · 6D | 104.03 | 40.57 | **2.56×** | 1.21× | 58.92× | 35.92 → 6.73 (81.3%) |
| &emsp;↳ Mixed · 500 trials · 6D | 105.57 | 62.77 | **1.68×** | 2.62× | 30.65× | 43.76 → 13.78 (68.5%) |
| &emsp;↳ Independent · 250 trials · 6D | 68.18 | 37.07 | **1.84×** | 1.15× | 35.78× | 15.88 → 4.79 (69.8%) |
| &emsp;↳ Independent · 300 trials · 6D, 2 obj. | 98.42 | 46.92 | **2.10×** | 1.44× | 49.04× | 27.13 → 10.79 (60.2%) |
| &emsp;↳ Multivariate · 300 trials · 8D · s97 | 56.17 | 28.59 | **1.96×** | 1.10× | 132.15× | 19.69 → 3.90 (80.2%) |
| &emsp;↳ Independent · 250 trials · 6D, 2 obj. · s97 | 70.72 | 37.31 | **1.90×** | 1.50× | 94.94× | 23.46 → 8.72 (62.8%) |
| **QMC** › Sobol · 3,000 trials · 6D | 16.59 | 8.81 | **1.88×** | 2.91× | 148.70× | 16.66 → 9.86 (40.8%) |
| **Multi-objective** › NSGA-II · 3,000 trials · 6D, 2 obj. | 39.89 | 17.94 | **2.22×** | 1.97× | 116.10× | 27.38 → 16.68 (39.1%) |
| &emsp;↳ NSGA-II · 2,000 trials · 40D, 2 obj. | 104.86 | 51.07 | **2.05×** | 1.45× | 63.53× | 52.58 → 31.15 (40.8%) |
| **6D ±5** › Random · 5,000 trials | 17.01 | 6.77 | **2.51×** | 1.89× | 117.57× | 16.85 → 6.20 (63.2%) |
| &emsp;↳ Multivariate TPE · 500 trials | 95.09 | 51.73 | **1.84×** | 0.90× | 26.37× | 36.44 → 7.25 (80.1%) |
| &emsp;↳ Independent TPE · 500 trials | 201.89 | 102.38 | **1.97×** | 1.36× | 42.48× | 46.37 → 13.48 (70.9%) |
| **6D mixed** › Multivariate TPE · 500 trials | 90.89 | 58.05 | **1.57×** | 2.78× | 27.57× | 41.73 → 12.71 (69.5%) |
| **6D ±5** › Independent TPE · 300 trials · 2 obj. | 85.66 | 49.29 | **1.74×** | 1.26× | 38.64× | 27.55 → 10.94 (60.3%) |
| &emsp;↳ NSGA-II, 2 obj. · 3,000 trials | 36.18 | 19.56 | **1.85×** | 1.59× | 90.26× | 27.44 → 16.71 (39.1%) |
| &emsp;↳ NSGA-II, 1 obj. · 3,000 trials | 34.97 | 17.03 | **2.05×** | 1.81× | 100.27× | 27.18 → 16.64 (38.8%) |
| &emsp;↳ Sobol QMC · 3,000 trials | 20.29 | 9.16 | **2.21×** | 2.51× | 129.32× | 16.66 → 9.86 (40.8%) |
| **Wide** › Random · 200 trials · 1,000D | 92.56 | 20.15 | **4.59×** | 3.12× | 241.45× | 39.72 → 8.35 (79.0%) |
| &emsp;↳ Multivariate TPE · 150 trials · 100D | 218.66 | 94.60 | **2.31×** | 0.89× | 27.13× | 68.47 → 10.44 (84.7%) |
| &emsp;↳ Independent TPE · 150 trials · 100D | 625.45 | 324.58 | **1.93×** | 0.94× | 30.66× | 110.79 → 29.40 (73.5%) |
| &emsp;↳ Sobol QMC · 3,000 trials · 40D | 116.24 | 60.89 | **1.91×** | 2.33× | 45.15× | 58.04 → 31.58 (45.6%) |
| **Long** › Random · 50,000 trials · 4D | 287.74 | 151.26 | **1.90×** | 0.78× | 36.65× | 160.15 → 57.53 (64.1%) |
| &emsp;↳ Multivariate TPE · 1,000 trials · 40D | 1,435.19 | 1,070.68 | **1.34×** | 0.76× | 21.96× | 607.75 → 38.93 (93.6%) |
| &emsp;↳ Independent TPE · 1,000 trials · 40D, 2 obj. | 6,366.41 | 3,173.53 | **2.01×** | 1.72× | 57.70× | 924.38 → 283.13 (69.4%) |
| &emsp;↳ NSGA-II, 2 obj. · 10,000 trials · 40D | 435.03 | 299.42 | **1.45×** | 1.49× | 179.45× | 264.60 → 155.04 (41.4%) |
| **Importance** › PED-ANOVA · 1,000 trials · 6D | 2.02 | 2.16 | **0.93×** | 1.45× | 5.03× | 0.4718 → 0.4709 (0.2%) |
| **Storage** › Random, SQLite · 100 trials · 6D | 3,146.78 | 1,560.73 | **2.02×** | 1.02× | 2.22× | 10.64 → 9.85 (7.4%) |
| &emsp;↳ Random, Journal file · 100 trials · 6D | 869.59 | 748.01 | **1.16×** | 1.28× | 5.93× | 80.06 → 2.08 (97.4%) |
| **Trial scaling** › Random · 1,000 trials · 6D | 2.93 | 1.09 | **2.69×** | 2.13× | 137.13× | 3.37 → 1.25 (63.1%) |
| &emsp;↳ Random · 5,000 trials · 6D | 15.19 | 5.70 | **2.67×** | 2.19× | 137.41× | 16.85 → 6.20 (63.2%) |
| &emsp;↳ Random · 10,000 trials · 6D | 35.80 | 11.59 | **3.09×** | 2.22× | 143.72× | 33.73 → 12.44 (63.1%) |
| &emsp;↳ Random · 20,000 trials · 6D | 95.61 | 30.00 | **3.19×** | 1.92× | 143.05× | 67.53 → 24.96 (63.0%) |
| &emsp;↳ Random · 50,000 trials · 6D | 291.25 | 93.26 | **3.12×** | 1.39× | 83.97× | 167.78 → 61.35 (63.4%) |
| **TPE scaling** › Multivariate TPE · 250 trials · 2D | 15.96 | 8.17 | **1.95×** | 1.19× | 33.97× | 6.35 → 2.12 (66.7%) |
| &emsp;↳ Multivariate TPE · 250 trials · 6D | 29.02 | 13.77 | **2.11×** | 1.13× | 37.72× | 11.90 → 2.64 (77.8%) |
| &emsp;↳ Multivariate TPE · 250 trials · 12D | 56.73 | 21.69 | **2.62×** | 1.32× | 33.23× | 20.71 → 3.74 (82.0%) |
| &emsp;↳ Multivariate TPE · 250 trials · 20D | 78.87 | 33.84 | **2.33×** | 1.42× | 37.62× | 31.91 → 4.68 (85.3%) |
| &emsp;↳ Multivariate TPE · 250 trials · 40D | 143.64 | 70.60 | **2.03×** | 1.17× | 51.35× | 60.48 → 7.62 (87.4%) |
| &emsp;↳ Multivariate TPE · 250 trials · 100D | 355.52 | 166.12 | **2.14×** | 1.62× | 35.21× | 144.52 → 16.89 (88.3%) |
| **CMA-ES** › Standard · 3,000 trials · 6D | 69.13 | 49.29 | **1.40×** | 1.56×† | 45.78× | 78.54 → 63.04 (19.7%) |
| &emsp;↳ Mixed · 1,000 trials · 6D | 34.31 | 24.86 | **1.38×** | 2.62×† | 32.78× | 42.92 → 34.83 (18.9%) |
| &emsp;↳ Mixed · 300 trials · 6D · s97 | 7.34 | 6.64 | **1.11×** | 1.54×† | 41.68× | 12.89 → 10.51 (18.4%) |
| **6D ±5** › CMA-ES · 3,000 trials | 63.82 | 49.16 | **1.30×** | 1.58×† | 45.55× | 78.54 → 63.04 (19.7%) |
| **Wide** › CMA-ES · 100 trials · 200D | 147.08 | 150.48 | **0.98×** | 0.93×† | 5.21× | 174.11 → 133.79 (23.2%) |
| **Long** › CMA-ES · 10,000 trials · 40D | 900.58 | 681.10 | **1.32×** | 1.10×† | 102.20× | 847.50 → 690.29 (18.5%) |
| **TPE** › Partial fixed · 200 trials · 6D, 1 fixed | 21.38 | 9.96 | **2.15×** | — | 35.89× | 7.76 → 2.02 (74.0%) |
| &emsp;↳ Multivariate · 250 trials · 40D, 23 candidates · s97 | 153.27 | 75.66 | **2.03×** | — | 135.59× | 59.89 → 7.61 (87.3%) |
| &emsp;↳ Grouped, mixed · 300 trials · 6D · s97 | 114.50 | 24.56 | **4.66×** | — | 150.16× | 85.72 → 6.39 (92.5%) |
| **QMC** › Scrambled Sobol · 3,000 trials · 6D | 16.19 | 9.23 | **1.75×** | — | 208.89× | 16.70 → 9.90 (40.7%) |
| &emsp;↳ Scrambled Halton · 3,000 trials · 6D | 18.85 | 9.61 | **1.96×** | — | 328.75× | 16.77 → 9.97 (40.5%) |
| **Multi-objective** › NSGA-III · 1,500 trials · 6D, 3 obj. | 17.84 | 12.64 | **1.41×** | — | 88.93× | 14.78 → 8.93 (39.6%) |
| **Grid** › Exhaustive · 1,000 trials · 10×10×10 | 61.03 | 1.88 | **32.47×** | — | 10,677.49× | 56.26 → 2.54 (95.5%) |
| &emsp;↳ Brute force · 1,000 trials · 10×10×10 | 350.24 | 82.43 | **4.25×** | — | 35.85× | 209.38 → 52.27 (75.0%) |
| **CMA-ES** › Margin · 500 trials · 6D | 9.85 | 8.32 | **1.18×** | — | 32.33× | 14.74 → 11.85 (19.6%) |
| &emsp;↳ Separable · 1,000 trials · 6D | 12.09 | 9.24 | **1.31×** | — | 53.40× | 17.01 → 13.75 (19.1%) |
| **Bayesian** › Gaussian process · 40 trials · 6D | 49.83 | 42.06 | **1.18×** | — | 45.75× | 21.79 → 10.88 (50.1%) |
| **Multi-objective** › NSGA-III CPT · 1,000 trials · 6D, 3 obj. | 13.90 | 6.46 | **2.15×** | — | — | 14.44 → 5.89 (59.2%) |
| &emsp;↳ MOEA/D · 1,000 trials · 6D, 2 obj. | 37.19 | 6.61 | **5.63×** | — | — | 21.05 → 7.37 (65.0%) |
| &emsp;↳ SMS-EMOA · 1,000 trials · 6D, 2 obj. | 37.07 | 14.48 | **2.56×** | — | — | 45.97 → 15.62 (66.0%) |
| &emsp;↳ AGE-MOEA-II · 1,000 trials · 6D, 3 obj. | 15.86 | 9.13 | **1.74×** | — | — | 13.18 → 6.44 (51.2%) |
| &emsp;↳ AGE-MOEA-II CPT · 1,000 trials · 6D, 3 obj. | 19.74 | 9.08 | **2.17×** | — | — | 17.89 → 6.44 (64.0%) |
| &emsp;↳ RVEA · 1,000 trials · 6D, 3 obj. | 12.87 | 6.51 | **1.98×** | — | — | 12.02 → 5.56 (53.7%) |
| &emsp;↳ SMS-EMOA · 300 trials · 6D, 2 obj. · nondominated · s97 | 30.76 | 8.49 | **3.62×** | — | — | 49.03 → 10.12 (79.4%) |
| &emsp;↳ SMS-EMOA · 200 trials · 6D, 3 obj. · s97 | 12.76 | 5.45 | **2.34×** | — | — | 19.00 → 5.75 (69.8%) |
| **CMA-ES** › LM-CMA · 1,000 trials · 6D | 45.16 | 10.17 | **4.44×** | — | — | 39.58 → 8.77 (77.8%) |
| &emsp;↳ VkD-CMA · 1,000 trials · 6D | 41.36 | 8.55 | **4.84×** | — | — | 32.24 → 7.65 (76.3%) |
| &emsp;↳ LM-CMA · 450 trials · 40D, pop. 11 · s97 | 37.07 | 15.90 | **2.33×** | — | — | 45.82 → 12.97 (71.7%) |
| &emsp;↳ LM-CMA · 300 trials · 6D · pruning · s97 | 15.68 | 2.60 | **6.04×** | — | — | 21.31 → 2.41 (88.7%) |
| &emsp;↳ VkD-CMA · 300 trials · 40D · s97 | 18.73 | 7.96 | **2.35×** | — | — | 21.22 → 7.02 (66.9%) |
| **Bayesian** › TuRBO · 30 trials · 6D | 372.66 | 103.47 | **3.60×** | — | — | 208.00 → 57.88 (72.2%) |
| &emsp;↳ REMBO · 30 trials · 6D, 2D embedding | 184.19 | 125.28 | **1.47×** | — | — | 243.69 → 146.84 (39.7%) |
| &emsp;↳ SAASBO · 16 trials · 6D, 16 warm-ups | 159.04 | 60.75 | **2.62×** | — | — | 272.77 → 24.69 (90.9%) |
| **ES** › SNES · 1,000 trials · 6D | 37.80 | 7.85 | **4.82×** | — | — | 28.93 → 7.35 (74.6%) |
| &emsp;↳ xNES · 1,000 trials · 6D | 50.80 | 15.10 | **3.36×** | — | — | 38.42 → 15.54 (59.5%) |
| &emsp;↳ OpenAI-ES · 1,000 trials · 6D | 36.80 | 7.50 | **4.91×** | — | — | 29.49 → 7.47 (74.7%) |
| &emsp;↳ SNES · 300 trials · 40D · s97 | 14.34 | 8.47 | **1.69×** | — | — | 16.52 → 6.26 (62.1%) |
| &emsp;↳ xNES · 250 trials · 6D · s97 | 6.51 | 3.76 | **1.73×** | — | — | 8.11 → 3.90 (51.9%) |
| &emsp;↳ OpenAI-ES · 300 trials · 40D · s97 | 16.05 | 8.09 | **1.98×** | — | — | 18.04 → 6.43 (64.4%) |
| **Population** › Differential evolution · 1,000 trials · 6D | 62.50 | 8.34 | **7.49×** | — | — | 34.65 → 7.50 (78.4%) |
| &emsp;↳ PSO · 1,000 trials · 6D | 80.24 | 10.81 | **7.42×** | — | — | 51.73 → 9.69 (81.3%) |
| &emsp;↳ Differential evolution · 550 trials · 40D · s97 | 43.80 | 16.28 | **2.69×** | — | — | 37.28 → 12.81 (65.6%) |
| &emsp;↳ PSO · 400 trials · 40D · s97 | 37.51 | 14.59 | **2.57×** | — | — | 49.21 → 11.87 (75.9%) |
| **JANUS** › Standard · 1,000 trials · 6D | 33.31 | 13.17 | **2.53×** | — | — | 48.95 → 12.03 (75.4%) |
| &emsp;↳ JANUS-DE · 1,000 trials · 6D | 30.32 | 10.58 | **2.86×** | — | — | 44.16 → 8.28 (81.3%) |
| **JANUS MO** › CMIX · 500 trials · 6D, 2 obj. | 8.00 | 4.97 | **1.61×** | — | — | 7.37 → 4.91 (33.4%) |
| &emsp;↳ SMS-EMOA CMIX · 500 trials · 6D, 2 obj. | 18.50 | 7.64 | **2.42×** | — | — | 19.79 → 7.65 (61.3%) |
| &emsp;↳ AGE-MOEA-II CMIX · 500 trials · 6D, 2 obj. | 8.68 | 5.39 | **1.61×** | — | — | 8.07 → 4.84 (40.0%) |
| &emsp;↳ AGE-MOEA-II CMIX CPT · 500 trials · 6D, 2 obj. | 9.39 | 5.64 | **1.66×** | — | — | 10.32 → 4.84 (53.1%) |
| **SIMD study** | **8 before ms** | **8 after ms** | **Δ time** | **10 before ms** | **10 after ms** | **Δ time** |
| **SIMD** › Random search · 5,000 trials | 15.89 | 15.79 | −0.7% | 16.05 | 16.60 | +3.4% |
| **SIMD** › Multivariate TPE · 500 trials | 139.76 | 45.26 | −67.6% | 56.86 | 44.72 | −21.4% |
| **SIMD** › JANUS-MOO · 500 trials | 4.99 | 5.19 | +4.0% | 4.95 | 5.28 | +6.7% |
| **SIMD** › GP · 40 trials | 188.44 | 44.02 | −76.6% | 41.64 | 41.34 | −0.7% |
| **SIMD** › TuRBO · 30 trials | 422.60 | 95.71 | −77.4% | 94.89 | 94.50 | −0.4% |
| **SIMD** › SAASBO · 16 trials | 165.18 | 64.60 | −60.9% | 61.40 | 59.02 | −3.9% |
| **Crossover** | **Lanes** | **Before ns** | **Scalar ns** | **SIMD ns** | **Time saved** | **Runtime** |
| **JANUS-MOO** › AVX disabled | 2 | 12.21 | 12.59 | 8.92 | 27.0% | .NET 8 |
| **JANUS-MOO** › AVX without AVX2 | 2 | 12.05 | 12.14 | 8.36 | 30.6% | .NET 8 |
| **JANUS-MOO** › AVX2 | 4 | 16.56 | 12.05 | 9.93 | 40.1% | .NET 8 |
| **JANUS-MOO** › AVX disabled | 2 | 11.53 | 10.47 | 7.82 | 32.1% | .NET 10 |
| **JANUS-MOO** › AVX without AVX2 | 2 | 10.97 | 11.77 | 8.00 | 27.1% | .NET 10 |
| **JANUS-MOO** › AVX2 | 4 | 10.15 | 10.22 | 9.65 | 5.0% | .NET 10 |

</details>

<details>
<summary>How the geometric means are calculated</summary>

- **Scope** — Uses 87 distinct in-memory configurations. Of the 91 benchmark rows, SQLite, journal storage and PED-ANOVA are separate experiments. The two identical 5,000-trial random-search cases in the additional suite are pooled before taking their median.
- **Per sampler** — Each configuration contributes its median study time. The two time columns show their geometric means in milliseconds. Speedup is the geometric mean of the unrounded 1.2.0 time divided by the matching 1.3.0 time.
- **External comparisons** — Each column uses only the configurations measured on both sides. For TPE, the native comparison covers 20 of 22 configurations. The Optuna comparison covers 22 of 22. A speedup above 1.00× favors OptunaSharp.
- **Memory** — Geometric means of allocated MiB per study. The percentage saved is one minus the ratio of the new and old geometric means.
- **Headline** — Each of the 32 samplers has equal weight. The overall speedup is the geometric mean of their speedups. Allocation savings use the same weighting. A method with one measured case shows its median directly.
- **Limits** — Compare each sampler across versions. Different algorithms can have different trial budgets. Smaller differences are sensitive to background load.

</details>

<details>
<summary>💥 Upgrading from 1.2.0 · what behaves differently</summary>

**Workers on a server** (PostgreSQL, MySQL, Redis, gRPC)

- A worker waits up to five minutes for a server that is away. Until 1.2.0 the first error ended the run, as in Python. `StorageOutage.DefaultTolerance` sets the time, and `TimeSpan.Zero` brings the old behavior back.
- Opening a storage still fails at once. The message begins with the reason.
- With heartbeats on, a worker whose trial was given up by another one goes on with its next trial instead of ending. A trial that its worker breaks off because it is told to stop goes to the stale-trial callback, too.

**PostgreSQL and MySQL**

- `sslmode=require` with a root certificate checks the server (see Security).
- A lost connection is a `StorageInternalError` on both; on PostgreSQL it was an `InvalidOperationException`.
- The storage's own MySQL sessions use strict mode, so a value that does not fit is refused and not cut. `EnforceStrictMode = false` leaves the server's setting alone.
- An `NpgsqlDataSource` of your own with several hosts throws once when it creates the tables in an empty database. Start the program again, or open the database once with a URL.

**Redis**

- The three backends have a common base class, `JournalRedisBackend`, and the script constants in `RedisJournalProtocol` take other arguments.
- Connections made from a URL report a broken line at once and connect again every second, instead of keeping commands in a queue.
- The journal has three more kinds of keys: `{prefix}:repair`, `{prefix}:snapshot:optunasharp:mark` and, for ten minutes, pieces of large snapshots. A restricted user needs [these rights](https://scisharp.github.io/OptunaSharp/integrations/storage/redis/index.html#rights-and-passwords).
- In a cluster, a prefix with a hash tag such as `{study-42}` keeps the journal on one node. Without one everything works as before, with weaker protection against lost records.
- Workers of older versions and of Python can share the journal. They do not notice a loss.
- The check that finds a loss makes the server spend about twice as long on each operation, millionths of a second more. A server that many fleets share may notice.

**gRPC**

- The server carries out ten storage operations at once (`MaxWorkers`), on threads of its own, as Python's does.
- The client accepts replies of any size, ignores `http_proxy` for connections without TLS, and `WaitServerReady` waits until the server answers.

**Artifacts, integrations, command line**

- `DownloadArtifact` deletes the part of a file that has arrived when it fails. S3 uploads are streamed, in parts from 16 MB on.
- **LightGBM**: what you do not set has LightGBM's own default, as in Python, and no longer ML.NET's (learning rate 0.1 instead of 0.2, among others). Models and tuning results change once.
- **pymoo**: with failed trials, several workers, a restart without a seed, or SPEA2, the sampler learned values of the wrong points. Run such studies again.
- **Dependency injection**: each `Add…` call registers an object of its own. Two buckets or two databases registered with the same call used to be both the second one.
- **`optunasharp`** ends with 2 when it is called wrongly (it was 1), and reads `--values 0.25` the same in every locale. The portable binary needs glibc 2.28, not 2.34.

**Sampling**

- Default settings need no changes. SIMD runs automatically on .NET 8 and .NET 10.
- Remove references to `FastMath.Enabled` and `FastMath.EnvironmentVariable`, then rebuild. The library ignores `OPTUNASHARP_FASTMATH`.
- Nine TPE workloads differed under the old opt-in approximations. Keep the old package and setting to replay those approximate results exactly.

</details>

<details>
<summary>Reading the table and missing comparisons</summary>

- **Original 32-study subset** — With one primary workload per sampler, the geometric mean speedup was 2.86× and total managed allocations fell 67.5%. This subset excludes all variant and additional studies.
- **Workloads** — 89 of 91 had lower median times, including all 58 release workloads. The exceptions were 200D CMA-ES and PED-ANOVA. Both differences were small relative to the timing ranges. All 91 workloads allocated fewer managed bytes. The final SIMD and crossover groups are earlier measurements.
- **Speed** — Baseline median ÷ OptunaSharp 1.3.0 median, using unrounded times. Above 1.00× favors OptunaSharp. A lower time is better.
- **Memory** — Managed allocations per study for 1.2.0 → 1.3.0, followed by the percentage saved. Negative savings indicate higher allocations. Values show cumulative managed allocations.
- **Cases** — D = dimensions. Obj. = objectives. Seed 0 unless marked s97. Seed 97 maximizes the last objective. The nondominated SMS-EMOA study minimizes and maximizes the same value.
- **Scope** — The 58 release workloads use the [seeded sampler sweep](https://github.com/SciSharp/OptunaSharp/tree/a5f5ff48b59fb4f3f0f46cb64a535b564beaada1/bench/probes/sweep). The other 33 rows cover six-parameter, wide, long, scaling, storage and importance studies. Continuous inputs use ±10 in the release sweep and long TPE, NSGA-II and CMA-ES runs, and ±5 in the other comparisons. The two 5,000-trial random comparisons use separate runs.
- **Coverage** — Of 91 workloads, 42 have a native comparison and six more have a CMA-ES comparison through the Python binding. All 48 also have an upstream Optuna 5.0.0 result. Eleven more have only the upstream comparison. A dash means no matching built-in implementation or setting.
- **CMA-ES †** — The Python binding uses the cmaes package. It exposes neither the margin nor the separable option. The pinned native build has no CMA-ES sampler.
- **Other gaps** — The native build supports unscrambled Sobol sequences and excludes grouped TPE. Upstream Optuna has no built-in LM-CMA or SMS-EMOA. Third-party samplers are excluded.
- **Interpretation** — Each row uses a common trial budget, dimensions, objective and seed. Different libraries can produce different draws. The ratios measure execution time only.

</details>

<details>
<summary>Benchmark setup and repetitions</summary>

- **Machine** — Windows x64, Intel Core i9-13900K. One process at a time, pinned to logical processors 4 and 6. Single-threaded BLAS. Workstation load varied. The evidence includes all accepted times and their ranges. An interrupted pass during sustained CPU contention was excluded and repeated. Treat small differences as inconclusive.
- **Builds** — [1.2.0](https://github.com/SciSharp/OptunaSharp/tree/v1.2.0) and [1.3.0 draft](https://github.com/SciSharp/OptunaSharp/tree/a5f5ff48b59fb4f3f0f46cb64a535b564beaada1), .NET 10.0.1 Release, intrinsics enabled, tiered compilation disabled, default math. Native Rust library at the python-v0.3.1 tag. The six marked cases use the 0.3.1 Python binding with cmaes 0.13.1. Upstream Optuna 5.0.0 on CPython 3.11.15.
- **Timing** — Median elapsed time for a fresh optimization after warm-up. Study and sampler construction, trial checks and fingerprints are outside the timed region. PED-ANOVA times one importance evaluation on 1,000 supplied trials. SQLite and journal studies use one writer and a new file on the same drive.
- **Release workloads** — Two processes per implementation, each with two discarded warm-ups and five measured repetitions. C# and native builds ran in reverse order on the second pass.
- **Additional benchmarks** — One discarded warm-up and three timed repetitions per implementation. An engine received four more measurements if its slowest run exceeded 1.5× its fastest. Both C# versions were repeated if either crossed that threshold or the initial speedup was below 1.10×. Two cases with allocation spreads above 10% received three more isolated C# runs of three measurements each. All completed measurements contribute to the median.
- **Scope** — These studies use cheap objectives to expose sampler overhead. With long-running model training, overall speedups can be smaller.

</details>

<details>
<summary>⚡ Changelog · sampling, SIMD and storage</summary>

#### Sampling

- **TPE** reuses kernel centers, widths and candidate buffers. Candidates that share a category reuse log weights. A bound lets the sampler stop scoring a candidate once it cannot win. Ties still go to the first candidate.
- **Grid and random search** skip two recurring allocations. Grid search checks for exhaustion without collecting every remaining point. Random search avoids building a parameter transform for each suggestion.
- **CMA-ES and CatCMA** scale eigenvector columns directly for ordinary finite products and use BLAS for zeros, subnormals and nonfinite values. **LM-CMA** checks every saved state chunk before reusing the optimizer.
- **SNES, xNES and OpenAI-ES** retain only the requested row of Gaussian noise. SNES and OpenAI-ES recover the perturbations while computing gradients.
- **SMS-EMOA, MOEA/D and JANUS** reuse completed trials when trial numbers are consecutive. SMS-EMOA also reuses sorted fronts for hypervolume calculations. NSGA-III computes reference-line distances one row at a time.
- **GP, TuRBO, REMBO and SAASBO** reuse temporary buffers for fitting and gradients. TuRBO updates its Sobol matrix in place after drawing the full perturbation mask.

#### SIMD and numerical results

- The library uses the runtime, available CPU instructions and row length to choose between SIMD and scalar code. Both paths preserve the order of random draws and floating-point reductions.
- Sobol generation visits only the set bits in the Gray code. Crossover and mutation can process several coordinates per instruction. Uniform crossover saves the last block before writing a child in place.

#### Trial history and storage

- Eligible random trials allocate parameter dictionaries on demand. In-memory storage copies a record before a write when a reader still holds the previous version. [Snapshot tests](https://github.com/SciSharp/OptunaSharp/blob/a5f5ff48b59fb4f3f0f46cb64a535b564beaada1/test/OptunaSharp.Tests/Storages/DeferredTrialMapTests.cs)
- Journal storage can reuse a file handle on Windows for append and replay. On other platforms, the unread bytes must match the complete encoded line before a cached record can be reused. [Concurrent writers and replay tests](https://github.com/SciSharp/OptunaSharp/blob/a5f5ff48b59fb4f3f0f46cb64a535b564beaada1/test/OptunaSharp.Tests/Storages/JournalRecordReplayTests.cs)

</details>

<details>
<summary>🛡️ Changelog · production</summary>

Seeded results do not change through anything in this section, except where it says so.

#### Outages and failovers

- **One set of rules for all server storages** — An operation that meets an outage is repeated for up to five minutes, and the log has one line when it begins and one when it ends. Mistakes, such as a refused password, fail at once. A run that is told to stop does not wait.
- **Nothing twice, nothing lost** — When an answer is lost on the way, the storage looks whether its write has happened before it repeats it, on PostgreSQL, MySQL, Redis and gRPC.
- **Heartbeats** go on after an outage. Before, the thread ended at the first failed write, and live trials were run a second time. A stale trial is looked at twice before it is failed.
- **Redis failovers** — A replica that takes over can lack the last records. Workers of older versions then stored results in other workers' trials, without an error. Workers of 1.3.0 notice the loss at their next operation, put the records back, and find their trials again.
- **Redis servers of all kinds** — Clusters, Sentinel, servers that are full, busy or read-only, and caches that throw keys away are recognized and named in the log.
- **gRPC** — Any server knows any trial, so several can stand behind one address and be replaced one by one. Before, a trial could not go on with another server than its first.

#### Databases

- Passwords can be asked for at each new connection (`PasswordProvider`), for rotated secrets and access tokens.
- Roles without the right to create tables, read-only roles, several Optunas in schemas of one PostgreSQL database, and addresses with several hosts work.
- An SQLite file is complete once its storage is disposed. Uploading it as the last step of a job used to upload an empty database when the write-ahead log was on.

#### Artifacts

- **R2** takes uploads again: it refuses the way in which the AWS client signs by default.
- **S3, Google and Azure** — Transfers that fall silent end after one to two minutes and are repeated, and S3 downloads go on where they broke. Files above 2 GB work. IAM roles for service accounts work on EKS.

#### Integrations

- **LightGBM** — The default trainer applies all options that ML.NET offers, under any of LightGBM's names, and names the others in the log. It dropped most of them silently.
- **OptunaSearchCV** says why folds failed.
- **Python bridges** — A process ends when `Main` does, where it took 2 to 23 seconds. The constructors check the Python environment and say what is missing. A container recipe is in the [documentation](https://scisharp.github.io/OptunaSharp/integrations/python/pythonnet.html).
- **Charts** — `ToHtml` and `WriteHtml`, UTF-8, customized pages that draw, and optionally plotly.js inside the page.
- **Dependency injection** — `AddKeyedOptunaStudyFactory` for applications with several databases. The container closes the connections of Redis journals.

#### Command line

- `postgresql://`, `mysql://` and `mariadb://` URLs, spelled as for Python's `optuna`.
- One line that says what to do when a native library cannot be loaded or the log file cannot be opened.

</details>

<details>
<summary>SIMD and crossover measurements</summary>

- The final two groups compare [163f2ef → 45d1a5e](https://github.com/SciSharp/OptunaSharp/compare/163f2ef94e2b3cdec149eb6c420a115246ad8f74...45d1a5ec4cc213fe808d0b1f923dd050be4028d4) before the latest TPE and storage changes.
- **Full studies** — Three warm-ups and ten alternating timed runs per build on one logical CPU, with matching seeded fingerprints.
- **JANUS-MOO** — Uniform crossover won all 28 groups. The full study took 4.0% longer on .NET 8 and 6.7% longer on .NET 10 in that run.
- **Crossover** — 361 six-coordinate crossovers per replay, including draw-buffer restoration. Three builds in balanced order over 36 rounds. Only the crossover branch was disabled for the scalar comparison. Each selected double matched bit for bit. Time saved compares the updated path with the previous commit.

</details>

<details>
<summary>🎯 Parity and test results</summary>

- **464/464** comparisons matched 1.2.0 defaults byte for byte. Each runtime and hardware combination replayed 58,616 trials across all 58 workloads. The workloads ran on .NET 8 and .NET 10 with native SIMD, AVX2 off, AVX off and all hardware intrinsics off.
- **Core CI selection** — 10,854 passed, 6 skipped and 0 failed. Each mode passed 2,714 tests on .NET 8 and 2,713 on .NET 10. All 37 failures per unfiltered configuration carried the `OpenBugs` tag.
- **[Documentation](https://github.com/SciSharp/OptunaSharp/actions/runs/51799387608/job/160138789222)** — 0 issues across 6,363 declarations. All 20 projects passed strict XML checks on both frameworks. The documentation pass left all 11,741 compiled Core method bodies unchanged.
- **Earlier checks** — 344 focused SIMD tests, 372/372 extended comparisons including Python adapters and 600 selected live Python checks passed.
- **Production fixes, the review's cases** — 47 reproductions ran against the 20 packages. 45 no longer happen, or end with an error that says what to do. The other two show limits that stay and are documented now: SQLite's write-ahead log on a network file system, and the old sample of the retry callback.
- **Production fixes, all suites** — 9,386 tests passed on .NET 8 and .NET 10 on Linux, against real PostgreSQL, MySQL and Redis, emulators of S3, Azure and Google storage, and live Python. The one failure, a comparison with pymoo on each framework, happens the same way without these changes.
- **Windows** — On a new Windows 11 the suites that need no server passed, and the portable `optunasharp` ran a CMA-ES study on SQLite. Three bit-exact tests of SciPy functions fail on processors without FMA3; that code has not changed since 1.2.0.
- **Seeded results and speed** — 58 seeded studies gave the same trials as 1.2.0, and as 1.3.0 without these fixes, with the same managed bytes. The in-memory, SQLite and journal-file storages run as fast as before. Redis journals cost the server more, as the upgrade notes say.
- **Upgrading a fleet** — Workers of 1.2.0, of 1.3.0 and of Python Optuna 5.0.0 shared one Redis journal and gRPC servers of both versions; every reader saw the same trials.
- **Packages and documentation** — The isolated package gate passed, 89 of 89 examples compile, 170 C# samples of 47 pages compile and the site builds without errors.

</details>

<details>
<summary>📚 Documentation, examples and dependencies</summary>

- **Ten [Methods guides](https://scisharp.github.io/OptunaSharp/docs/methods/index.html)** - Each page compares a published algorithm with the shipped sampler and includes [runnable experiments](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/examples/methods). The [paper audit](https://github.com/SciSharp/OptunaSharp/blob/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/docs/qa/PAPER_AUDIT.md) documents 62 findings, including open issues and deliberate differences.
- **Evolution strategies** - [SNES](https://scisharp.github.io/OptunaSharp/docs/methods/snes.html), [xNES](https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html) and [OpenAI-ES](https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html) explain how the update rules differ. The xNES examples show the effect of search-space bounds on rotation invariance.
- **Multi-objective search** - [NSGA-II](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html), [SMS-EMOA](https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html), [NSGA-III](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html), [AGE-MOEA](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html) and [AGE-MOEA-II](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html) compare convergence, front coverage and survival selection.
- **Bayesian optimization** - [TuRBO](https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html) shows when to centre the trust region on the best observation. [REMBO](https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html) illustrates how larger embeddings can stall at the search-space boundaries.
- **Pymoo** - The documentation clarifies that `PymooAlgorithmOptions.MutationProbability` controls the chance of mutating an offspring. Each variable then has its own probability.
- [`bash test/run-both.sh`](https://github.com/SciSharp/OptunaSharp/blob/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/test/run-both.sh) runs the selected tests with .NET hardware intrinsics enabled and disabled. CI covers Core, satellite, interop and package parity in both modes.

The Core package targets .NET 8 and .NET 10 with NumSharp and NumSharp.Interop.OpenBLAS 0.81.0.

[Benchmark code](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/bench/probes/sweep) · [Methods and examples](https://github.com/SciSharp/OptunaSharp/tree/30f55ef5c829c169ac4619f1c0dd5829c2ec5274/examples/methods) · [Documentation check](https://github.com/SciSharp/OptunaSharp/actions/runs/51799387608/job/160138789222)

</details>
