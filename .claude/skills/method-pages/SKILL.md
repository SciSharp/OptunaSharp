---
name: method-pages
description: Write, rewrite or expand an OptunaSharp paper page — a DocFX page under docs/website-src/docs/methods/ (a published method) or our-methods/ (an OptunaSharp original) — to the paper-page standard in docs/METHOD_PAGES.md. Covers the required order of work (fetch and read the WHOLE paper first, audit the code against it, record every mismatch and other problem in docs/qa/PAPER_AUDIT.md and show the owner), the page structure (NumSharp Articles form plus a source line, MathJax formulas, an example followed by its real output, Defaults paper-vs-code, What our runs show, Differences from the paper, a bottom credit quote), the kept code in examples/methods/<slug>/ linked from the page by <!-- from: … --> comments, the pictures and card stills, the Methods index cards and contents list, and the DocFX build and visual check. Use whenever a Methods or Our Methods page is written, rewritten, expanded or audited, or a method's paper is compared with its implementation.
keywords: method page, paper page, methods docs, write method page, rewrite method page, docfx methods, our methods page, paper audit, retold paper, what our runs show
keywords-sparse: how do I write a method page, document a sampler's paper, compare implementation with the paper, methods index card, paper defaults table
---

# method-pages — writing OptunaSharp paper pages

The rules are in **[`docs/METHOD_PAGES.md`](../../../docs/METHOD_PAGES.md)** (the standard). Read it first; this
skill is the procedure and the commands. The owner set the form on 2026-12-17: NumSharp's Articles form plus a
source line, MathJax formulas, cards plus lineage tables on the index, every number linked to kept code, a
defaults table (paper vs code), and **the whole paper read before any writing**.

## 1. Get and read the paper (no shortcuts)

```bash
python -I docs/papers/paper-gateway/gateway.py fetch "<pdf-url-or-doi>" --convert \
  --library docs/papers/paper-gateway/library --title "<title>" --author "<first author>" --year <yyyy> --json
```

Take `conversion.markdown_path` and read it end to end with `Read` (chunks of ~650 lines; the file can pass the
25K-token limit). Open `pages/page-NNNN.png` for every algorithm box, equation, table and figure you will cite:
the linear text does not establish formula semantics. Note the section, algorithm, equation and table numbers as
the **cited version** prints them (journal and arXiv numbering differ; cite the version the page links).

## 2. Audit the code against the paper

- Find the implementation and its documentation: `grep -rn "<ClassName>\|<paper keyword>" src/`.
- Compare, line by line: sampling, ranking/utilities, every update rule, defaults (population, learning rates,
  initial scale), initialization, restarts/stopping, constraint and box handling, what the optimizer is told
  (asked vs evaluated point), numerical guards.
- Record each finding as a row in **[`docs/qa/PAPER_AUDIT.md`](../../../docs/qa/PAPER_AUDIT.md)**: the next free
  `PA-n` id, the page, the kind (citation, behavior, claim, bug, docs), what the paper says (with its place),
  what the code does (file:line), the evidence, and the status. Wrong citations in comments and pages are fixed
  in the same commit as the page ("fixed"); behavior mismatches stay "open — owner decision".
- Anything else noticed on the way (a bug, a misleading message, a broken link) is a row too.

## 3. Measure the claims

Copy the pattern of [`examples/methods/snes/SnesRuns.cs`](../../../examples/methods/snes/SnesRuns.cs):
independent studies in `Parallel.ForEach` (each study sequential, so seeded runs replay), a best-so-far CSV,
and a printed summary with medians and IQR at the budgets the page quotes. At least 10 seeds. Run it with
`dotnet run -c Release <file>.cs` (`-c` on the command line: `#:property Configuration` is ignored). If K: is
nearly full, add `--artifacts-path <scratchpad>/artifacts`. Say what the runs show, even when they contradict the
paper or the current page.

## 4. Pictures

Copy [`examples/methods/snes/draw_snes.py`](../../../examples/methods/snes/draw_snes.py): it reads the CSV and
writes the opening chart (1400 px wide, landscape, shows ≤ 560 px tall) and the 800 × 450 card still. Output to
`docs/website-src/images/methods/<slug>/` and `docs/website-src/images/methods/cards/<slug>.png`. Look at every
PNG with `Read` before using it.

## 5. Write the page

Start from the skeleton in section 9 of the standard. The example file is `examples/methods/<slug>/<Name>Example.cs`;
the page shows it from the first `using` line, and the `text` block under it is pasted from a real run. Put a
`<!-- from: <path>; run: <command> -->` comment directly above every output block, measured table or paragraph,
and figure. Display math is `$$…$$`; inline math `$…$`.

## 6. Build and look

```bash
docfx docs/website-src/docfx.json                                 # metadata + build, pinned DocFX 2.78.4
python -I -m http.server 8765 --directory docs/website            # in the background
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --hide-scrollbars \
  --window-size=1280,3600 --virtual-time-budget=12000 --screenshot=<scratchpad>/page.png \
  http://127.0.0.1:8765/docs/methods/<slug>.html
```

A content-only build (copy `docs/website-src` to the scratchpad, drop the `metadata` section of `docfx.json`) is
faster and enough to check a page; the API links then warn. Look at the screenshot: MathJax typeset (no raw `$$`),
pictures under the cap, the output block, the source line, the credit quote. The DocFX footer sits at the bottom
of the window, so crop at the last content row, not the window's bottom.

## 7. Wire it up and finish

- Index: a contents link (`<a href="#card-<slug>">`), a card (`id="card-<slug>"`) in the `os-papers` grid, and ✅ in
  the lineage table. Menu: `docs/website-src/docs/toc.yml`.
- `examples/methods/README.md`: the page's files and run lines.
- Commit with explicit paths (parallel sessions share the index): page, images, examples, audit, README, code
  doc fixes. Then a dated Changelog line in the catalog (`optunasharp/optunasharp.md`).
- Show the owner the page's new audit rows.

## Traps met so far

- `string.Create(CultureInfo.InvariantCulture, $"…" + x)` fails with CS1620: `string.Create` takes one literal
  interpolated string, not a concatenation.
- An ES sampler's optimizer state is in the trials' system attrs (`<prefix>:optimizer:<chunk>`, a tag line then
  JSON): read it to diagnose a stall instead of guessing.
- Headless Chrome follows the OS theme; on this PC the screenshots come out dark. That is what most readers see.
- Optuna-style per-trial INFO logging floods an example's output: set `OptunaLogging.SetVerbosity(LogLevel.Warning)`.
- A number the program does not print (how many warnings, which seeds stalled) is not yet a number the page may
  quote: make the kept code print it first. Warnings are counted with an `ILogHandler` registered through
  `OptunaLogging.AddHandler` after `DisableDefaultHandler()` (`examples/methods/xnes/XnesBoxCheck.cs`, `DropCounter`).
- Parallel runs that each call OpenBLAS (CMA-ES, xNES, the GP stack) print "precompiled NUM_THREADS exceeded" on
  stderr with one run per hardware thread on a 32-thread PC; cap `MaxDegreeOfParallelism` at 16 (paper audit PA-9).
- Re-check the page's own citations against the paper's table of contents before committing: the NES paper's
  natural coordinates are §3.3.1 and its invariance claim is in §6, which a first draft got wrong.
- The implementation may follow a later recipe rather than the paper (OpenAI-ES is estool's `OpenES`, with Adam
  and an annealed σ, not the paper's Algorithm 1). Fetch and read that code too before writing "Differences", and
  check every attribution: an old page credited Adam and the σ annealing to the paper's §2.1.
- When reference samplers converge to 1e-30 and the method under study does not, a shared log axis squeezes the
  method's variants into one line: fit each panel's axis to the method's curves and let the references leave it
  (`examples/methods/openai-es/draw_openai_es.py`, `zoom`).
- A bit-exact port of a reference library inherits that library's own departures from the paper. AGE-MOEA's port is
  pymoo's, and pymoo's is a translation of the author's PlatEMO code with two bugs (a `range(1, n)` one front short,
  a `meshgrid` that reads the matrix transposed). When the paper's runs used a platform (PlatEMO, the authors'
  repository), read the platform's code for the method and for its operators, and reproduce the paper's table with
  both: the paper's numbers may come from the platform's operator (PlatEMO's original SBX, clipped) rather than the
  bounded SBX the port uses (`examples/methods/age-moea/AgeMoeaRuns.cs`, paper audit PA-32, PA-33, PA-40).
- To test a correction without touching `src/`, copy the internal loop and the function into the kept program
  (friend assembly) with a switch, and make the program check the copy against the library bit for bit with the
  switch off before it measures anything (`AgeMoeaRuns.cs`, its first printed line).
- Many runs in `Parallel.ForEach` can still use only a few cores: LINQ and per-iteration arrays in hot loops keep
  the workstation garbage collector stopping every thread (AGE-MOEA's runs used 3 of 32 cores). Use plain loops
  there and `#:property ServerGarbageCollection=true`, and check the speed-up changed no number (a `--from-csv`
  reprint of an earlier run, or a short run diffed against a reference).
- A `--from-csv` mode that reprints the tables from the run's per-run CSV lets the tables be reformatted or extended
  without a long rerun; the page then quotes the reprint, which a fresh run prints too.
- Table labels with spaces ("MaF1, M = 3") break over two lines in the narrow first column: print them with no-break
  spaces (`(char)0xA0`, never a literal: it is invisible in the source).
- While a long run of a file-based app is going, `dotnet run` of the same `.cs` fails (MSB3027: the running process
  holds the DLLs of its runfile folder, `%TEMP%\dotnet\runfile\<name>-<hash>`). Editing the source is safe for the
  running process, which was compiled at launch; test the edit on a scratch copy instead (an absolute `#:project`
  path, and `SignAssembly` plus `AssemblyOriginatorKeyFile` for the friend assembly, since a copy outside the
  repository does not inherit `Directory.Build.props`), then reprint the finished run's tables with `--from-csv`.
- A Python script that pastes page text holding LaTeX must use raw strings: in a plain string `\tau`, `\text` and
  `\times` become a tab and `\rceil` a carriage return, silently (the TuRBO page's first fill). Check a filled page
  for control characters before building it.
- A long measurement should print or write as it goes, or be cheap to resume: TuRBO's 840 runs took 3 h 15 min and
  wrote nothing until the end. Launch such a run detached (`Start-Process`) and wait on its process with
  `Wait-Process -Timeout`, not with sleeps.
- A paper's worked example can be reproduced digit for digit through the library's own kernels (friend assembly):
  AGE-MOEA-2's §2.2 and §3.1.1 numbers come out to 15 digits, and doing so found that the two sections used two
  different points A, one misprinted in Figure 1 (`examples/methods/age-moea-2/AgeMoea2Geometry.cs`).
- Read the authors' experiment driver (the demo or script that made the paper's table), not only their library: it
  can set the problem up differently from the paper's text in a way that decides the result. REMBO's Branin demo
  evaluates Branin at the unclipped `A y`, where a study must clip into the box, and only that reproduces Table 1
  with `d = 4` (paper audit PA-54). To find such a cause, drive the library's own optimizer directly on both setups
  (friend assembly), after checking that the direct driver reproduces the study's runs value for value
  (`examples/methods/rembo/RemboProjection.cs`, `--check`), and add a third setup that changes one thing at a time.
- An unclipped objective can have more optima than the clipped one (Branin's minimum recurs outside its box): when a
  comparison changes the domain, check what else it changes before naming the cause.
- Paste a program's printed tables into the page with a script (`--from-csv` to a file, then replace each block by
  its heading), never by retyping: the no-break spaces and hyphens that keep table cells on one line are invisible in
  the tool output and are lost when copied by hand.
- Many allocation-heavy runs in one process can stall or swamp the machine: REMBO's Gaussian process allocates tens of
  GB per run, and 20 workers under the server collector grew to 28 GB while the PC ran out of memory. Watch a long
  run's working set and the free memory in its first minutes (`Get-Process`, `Win32_OperatingSystem`); run such work
  as several single-worker processes (`RemboProjection.cs --shard`). A process started with `Start-Process` inherits
  the shell's output pipe, so a Bash call that started it does not return: redirect the launcher's own output to a
  file.
