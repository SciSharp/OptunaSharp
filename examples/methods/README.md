# Code behind the Methods pages

Every number and picture on a [Methods](https://scisharp.github.io/OptunaSharp/docs/methods/index.html) paper page
comes from code kept here, one folder per page. The page names the file above each number in an HTML comment
(`<!-- from: …; run: … -->`), so any number on the site can be re-run. The rules are in the
[paper-page standard](../../docs/METHOD_PAGES.md), section 4.

In each folder:

- `<Name>Example.cs` — the example the page shows, from its first `using` line on; the page's output block is
  what it prints.
- `<Name>Runs.cs` — the measurement behind "What our runs show": it prints the summary the page quotes and writes
  the curves to a CSV.
- `draw_<slug>.py` — the page's pictures and its card still for the Methods index, drawn from that CSV with
  matplotlib.

CI compiles every `.cs` file here with the other examples ([`examples.yml`](../../.github/workflows/examples.yml));
it does not run them.

| Page | Files | Run |
|---|---|---|
| [SNES (2014)](https://scisharp.github.io/OptunaSharp/docs/methods/snes.html) | [`snes/SnesExample.cs`](snes/SnesExample.cs) | `dotnet run -c Release examples/methods/snes/SnesExample.cs` |
| | [`snes/SnesRuns.cs`](snes/SnesRuns.cs) | `dotnet run -c Release examples/methods/snes/SnesRuns.cs -- snes-runs.csv` (about 2.4 million trials, minutes) |
| | [`snes/draw_snes.py`](snes/draw_snes.py) | `python -I examples/methods/snes/draw_snes.py snes-runs.csv` (writes into `docs/website-src/images/methods/`) |
| [xNES (2014)](https://scisharp.github.io/OptunaSharp/docs/methods/xnes.html) | [`xnes/XnesExample.cs`](xnes/XnesExample.cs) | `dotnet run -c Release examples/methods/xnes/XnesExample.cs` |
| | [`xnes/XnesBoxCheck.cs`](xnes/XnesBoxCheck.cs) (the optimizer with and without the box; builds as the friend assembly) | `dotnet run -c Release examples/methods/xnes/XnesBoxCheck.cs -- xnes-box.csv` (seconds) |
| | [`xnes/XnesStallRate.cs`](xnes/XnesStallRate.cs) (runs that stall without restarts, and which seeds; friend assembly) | `dotnet run -c Release examples/methods/xnes/XnesStallRate.cs` (about 20 s with its build) |
| | [`xnes/draw_xnes.py`](xnes/draw_xnes.py) | `python -I examples/methods/xnes/draw_xnes.py xnes-box.csv` |
| | [`xnes/XnesStallDiagnostic.cs`](xnes/XnesStallDiagnostic.cs) (paper audit PA-6: σ and the covariance in the box) | `dotnet run -c Release examples/methods/xnes/XnesStallDiagnostic.cs` |
| | [`xnes/XnesConvergedWarnings.cs`](xnes/XnesConvergedWarnings.cs) (paper audit PA-7: the warning flood after convergence) | `dotnet run -c Release examples/methods/xnes/XnesConvergedWarnings.cs` |
| [OpenAI-ES (2017)](https://scisharp.github.io/OptunaSharp/docs/methods/openai-es.html) | [`openai-es/OpenAiEsExample.cs`](openai-es/OpenAiEsExample.cs) | `dotnet run -c Release examples/methods/openai-es/OpenAiEsExample.cs` |
| | [`openai-es/OpenAiEsRuns.cs`](openai-es/OpenAiEsRuns.cs) (1.5 million trials; `--from-csv` reprints the tables) | `dotnet run -c Release examples/methods/openai-es/OpenAiEsRuns.cs -- openai-es-runs.csv` (about 3 minutes) |
| | [`openai-es/draw_openai_es.py`](openai-es/draw_openai_es.py) | `python -I examples/methods/openai-es/draw_openai_es.py openai-es-runs.csv` |
| [NSGA-II (2002)](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-ii.html) | [`nsga-ii/NsgaiiExample.cs`](nsga-ii/NsgaiiExample.cs) | `dotnet run -c Release examples/methods/nsga-ii/NsgaiiExample.cs` (seconds) |
| | [`nsga-ii/NsgaiiRuns.cs`](nsga-ii/NsgaiiRuns.cs) (the paper's Tables II and III rerun: Υ and Δ on ZDT1–6) | `dotnet run -c Release examples/methods/nsga-ii/NsgaiiRuns.cs -- nsga-ii-runs.csv` (about a minute) |
| | [`nsga-ii/draw_nsga_ii.py`](nsga-ii/draw_nsga_ii.py) | `python -I examples/methods/nsga-ii/draw_nsga_ii.py nsga-ii-runs.csv` |
| [SMS-EMOA (2007)](https://scisharp.github.io/OptunaSharp/docs/methods/sms-emoa.html) | [`sms-emoa/SmsEmoaExample.cs`](sms-emoa/SmsEmoaExample.cs) | `dotnet run -c Release examples/methods/sms-emoa/SmsEmoaExample.cs` (about 15 s) |
| | [`sms-emoa/SmsEmoaRuns.cs`](sms-emoa/SmsEmoaRuns.cs) (the paper's Table 1 and §3.1 rerun; friend assembly; `--from-csv` reprints the tables) | `dotnet run -c Release examples/methods/sms-emoa/SmsEmoaRuns.cs -- sms-emoa-runs.csv` (about 7 minutes) |
| | [`sms-emoa/draw_sms_emoa.py`](sms-emoa/draw_sms_emoa.py) | `python -I examples/methods/sms-emoa/draw_sms_emoa.py sms-emoa-runs.csv` |
| | [`sms-emoa/SmsEmoaFailedTrial.cs`](sms-emoa/SmsEmoaFailedTrial.cs) (paper audit PA-23: one failed trial stops the population's replay) | `dotnet run -c Release examples/methods/sms-emoa/SmsEmoaFailedTrial.cs` (seconds) |
| [NSGA-III (2014)](https://scisharp.github.io/OptunaSharp/docs/methods/nsga-iii.html) | [`nsga-iii/NsgaiiiExample.cs`](nsga-iii/NsgaiiiExample.cs) | `dotnet run -c Release examples/methods/nsga-iii/NsgaiiiExample.cs` (seconds) |
| | [`nsga-iii/NsgaiiiRuns.cs`](nsga-iii/NsgaiiiRuns.cs) (part of the paper's Tables III and VII rerun: IGD on DTLZ1/2, 20 runs) | `dotnet run -c Release examples/methods/nsga-iii/NsgaiiiRuns.cs -- nsga-iii-runs.csv` (about 5 minutes) |
| | [`nsga-iii/draw_nsga_iii.py`](nsga-iii/draw_nsga_iii.py) | `python -I examples/methods/nsga-iii/draw_nsga_iii.py nsga-iii-runs.csv` |
| [AGE-MOEA (2019)](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html) | [`age-moea/AgeMoeaExample.cs`](age-moea/AgeMoeaExample.cs) (through the pymoo bridge: needs Python with pymoo and numba) | `dotnet run -c Release examples/methods/age-moea/AgeMoeaExample.cs` (about a minute) |
| | [`age-moea/AgeMoeaRuns.cs`](age-moea/AgeMoeaRuns.cs) (part of the paper's Table 3 rerun on MaF1–3: the survival as shipped and with pymoo's two departures corrected, in pymoo's loop and with PlatEMO's operator, against NSGA-III; friend assembly; `--from-csv` reprints the tables) | `dotnet run -c Release examples/methods/age-moea/AgeMoeaRuns.cs -- age-moea-runs.csv` (about 25 minutes) |
| | [`age-moea/draw_age_moea.py`](age-moea/draw_age_moea.py) | `python -I examples/methods/age-moea/draw_age_moea.py age-moea-runs.csv` |
| | [`age-moea/age_moea_pymoo_reference.py`](age-moea/age_moea_pymoo_reference.py) and [`age-moea/AgeMoeaPymooCheck.cs`](age-moea/AgeMoeaPymooCheck.cs) (whole runs against pymoo's AGEMOEA, bit for bit; friend assembly) | `python -I examples/methods/age-moea/age_moea_pymoo_reference.py age-moea-pymoo.json && dotnet run -c Release examples/methods/age-moea/AgeMoeaPymooCheck.cs -- age-moea-pymoo.json` (seconds) |
| | [`age-moea/AgeMoeaBridgeCost.cs`](age-moea/AgeMoeaBridgeCost.cs) (paper audit PA-36: what the pymoo bridge's replay costs per generation) | `dotnet run -c Release examples/methods/age-moea/AgeMoeaBridgeCost.cs` (minutes) |
| [AGE-MOEA-2 (2022)](https://scisharp.github.io/OptunaSharp/docs/methods/age-moea-2.html) | [`age-moea-2/AgeMoea2Example.cs`](age-moea-2/AgeMoea2Example.cs) | `dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Example.cs` (seconds) |
| | [`age-moea-2/AgeMoea2Geometry.cs`](age-moea-2/AgeMoea2Geometry.cs) (the paper's worked numbers of §2.2, §3.1.1 and §3.2.2 through the library's own kernels, and with a path the curves of the opening picture; friend assembly) | `dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Geometry.cs -- curves.csv` (seconds) |
| | [`age-moea-2/AgeMoea2Runs.cs`](age-moea-2/AgeMoea2Runs.cs) (part of the paper's Table 2 rerun on WFG1–9 with three objectives: the survival as shipped and with pymoo's two departures corrected, in pymoo's loop and with PlatEMO's operator, the public sampler, AGE-MOEA, NSGA-III and two ablations; friend assembly; `--from-csv` reprints the tables, `--resume` adds missing ways, `--check-wfg` checks the WFG port) | `dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- age-moea-2-runs.csv` (about 33 minutes) |
| | [`age-moea-2/wfg_pymoo_reference.py`](age-moea-2/wfg_pymoo_reference.py) (pymoo's WFG on fixed points, for `--check-wfg`) | `python -I examples/methods/age-moea-2/wfg_pymoo_reference.py wfg-pymoo.json && dotnet run -c Release examples/methods/age-moea-2/AgeMoea2Runs.cs -- --check-wfg wfg-pymoo.json` (seconds) |
| | [`age-moea-2/draw_age_moea_2.py`](age-moea-2/draw_age_moea_2.py) | `python -I examples/methods/age-moea-2/draw_age_moea_2.py curves.csv age-moea-2-runs.csv` |
| [TuRBO (2019)](https://scisharp.github.io/OptunaSharp/docs/methods/turbo.html) | [`turbo/TurboExample.cs`](turbo/TurboExample.cs) (TuRBO-1) | `dotnet run -c Release examples/methods/turbo/TurboExample.cs` (about a minute) |
| | [`turbo/TurboMExample.cs`](turbo/TurboMExample.cs) (TuRBO-5, and how many trials each region proposed) | `dotnet run -c Release examples/methods/turbo/TurboMExample.cs` (a few minutes) |
| | [`turbo/TurboRuns.cs`](turbo/TurboRuns.cs) (the paper's Appendix A rerun: 10-D Ackley, Levy and Rastrigin and 6-D Hartmann, 30 runs of 500 trials, TuRBO-1 with both centres, TuRBO-5, GP-BO, CMA-ES, TPE and random search; `--from-csv` reprints the tables) | `OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/turbo/TurboRuns.cs -- turbo-runs.csv` (about 3 h 15 min at 16 parallel runs) |
| | [`turbo/draw_turbo.py`](turbo/draw_turbo.py) | `python -I examples/methods/turbo/draw_turbo.py turbo-runs-curves.csv` |
| [REMBO (2016)](https://scisharp.github.io/OptunaSharp/docs/methods/rembo.html) | [`rembo/RemboExample.cs`](rembo/RemboExample.cs) | `dotnet run -c Release examples/methods/rembo/RemboExample.cs` (seconds) |
| | [`rembo/RemboRuns.cs`](rembo/RemboRuns.cs) (the paper's §4.2 Branin experiment in a study: Table 1 and Figure 4 with REMBO, GP-BO and random search, plain and rotated, 10 runs of 500 trials; `--from-csv` reprints the tables) | `OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboRuns.cs -- rembo-runs.csv` (about 2 h 30 min at 16 parallel runs) |
| | [`rembo/RemboProjection.cs`](rembo/RemboProjection.cs) (paper audit PA-54 and PA-56: the paper's Table 1 on REMBO's own optimizer, 50 runs, with and without the box projection, and the two kernels; friend assembly; `--from-csv` reprints the tables, `--check` compares its runs with `RemboRuns.cs`'s, `--shard` splits the work over processes) | `OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboProjection.cs -- rembo-projection.csv` (about 2 h 30 min as 16 single-worker processes, see its header) |
| | [`rembo/RemboAllocations.cs`](rembo/RemboAllocations.cs) (paper audit PA-62: what one 500-trial study allocates) | `OPENBLAS_NUM_THREADS=1 dotnet run -c Release examples/methods/rembo/RemboAllocations.cs` (about 2 minutes) |
| | [`rembo/draw_rembo.py`](rembo/draw_rembo.py) | `python -I examples/methods/rembo/draw_rembo.py rembo-runs.csv rembo-projection.csv` |
