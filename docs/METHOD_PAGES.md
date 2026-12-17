# Paper pages: the standard for the Methods section

Every page under [`docs/website-src/docs/methods/`](website-src/docs/methods/) documents one published method,
and every page under [`docs/website-src/docs/our-methods/`](website-src/docs/our-methods/) one OptunaSharp
original. A written page is a **paper page**: the paper retold in C#. It follows the form of NumSharp's
[Articles](https://scisharp.github.io/NumSharp/docs/articles/index.html) (SciSharp/NumSharp `89fd31a9`):
a title and subtitle, an opening picture drawn from the page's own runs, the idea retold, code followed by the
output it really prints, and the source credited in a quote at the bottom. Paper pages add a source line under
the title, because the paper is the page's subject. The owner chose this form, MathJax for formulas and the
card index in an HTML question round on 2026-12-17, with real DocFX builds of each option.

This file is the minimum. A page can always add sections its method or its readers need. It can never leave out a
required part.

The [`method-pages`](../.claude/skills/method-pages/SKILL.md) skill carries the same rules as a working procedure.
The [in-code documentation standard](DOCUMENTATION.md) covers source code; this file covers the website.

## 1. Workflow

The order is part of the standard. A paper page is written only after its paper has been read whole.

1. **Get the paper.** Fetch and convert it with the local paper gateway (the `paper-gateway` skill;
   `python -I docs/papers/paper-gateway/gateway.py fetch <url-or-doi> --convert`). The paper archive (`docs/papers/`)
   is git-ignored and lives on the owner's machine, so the page cites the canonical DOI, arXiv or journal page, never
   a local file.
2. **Read the whole paper.** Read every page, including the appendices and the experiment sections. Open the page
   images wherever a formula, a table or a figure matters: the extracted text does not prove formula semantics.
   Note where each fact is (section, algorithm, equation, table, figure, page).
3. **Audit the implementation against the paper.** Compare the algorithm boxes, the equations, the defaults, the
   initialization, the stopping or restart rules and the constraint handling with the code. Record every
   mismatch in the [paper audit](qa/PAPER_AUDIT.md), and record any other problem found on the way there too:
   wrong documentation, a wrong claim on a page, a bug, a behavior that hurts users. A behavior mismatch is the
   owner's decision; it is reported, not silently "fixed". Wrong citations in comments and docs are corrected.
   Show the owner the audit's new rows when the page is done.
4. **Measure the claims.** Every claim the page makes about performance, from the paper or from our own text, is
   re-run in C# on OptunaSharp: at least 10 seeds, medians with their interquartile range, the dimension and the
   budget stated. Say what the runs show. A claim the runs contradict is corrected on the page, never kept.
5. **Write the page** in the structure of section 2.
6. **Keep the code** (section 4) and link every number on the page to it with an HTML comment.
7. **Draw the pictures** from the page's own runs (section 5).
8. **Build and look.** Build the site with the pinned DocFX (2.78.4, as `docs.yml`), with no new warning, and look
   at the rendered page: the formulas typeset, the pictures under the height cap, the output blocks correct.
9. **Wire it up**: the Methods index card and table mark, and `docs/toc.yml` (section 6).

## 2. The structure of a paper page

The parts below are required, in this order. Section names are fixed so readers and tools find them.

1. **Front matter.** YAML with `title` (the H1's text) and `description` (the subtitle's text).
2. **Title.** `# <Name> (<year>)`, the year of the cited paper. The menu label and the index row use the same
   name and year.
3. **Subtitle.** `<p class="os-article-sub">…</p>`: one sentence saying what the method does, in plain words.
4. **Source line.** `<p class="os-article-source">Authors, <a href="…">Title</a>, Venue Volume (Year): the parts
   used</p>`. Name the part of the paper the page implements (for example "separable NES, §3.5, Algorithm 6").
   Up to three authors are named; with more, the line reads "First author et al." (the credit quote at the bottom
   names them all).
5. **Opening picture.** A `<figure class="os-figure">` drawn from the page's own runs, with a caption that says
   what it shows and that it comes from the page's runs (section 5).
6. **Lead.** One paragraph: what the method is, where it sits among its relatives, and when it is the right
   choice.
7. **`## The idea`.** The paper retold: the problem it solves, the mechanism, the algorithm or update rule as
   display math, and the paper's defaults. Every equation, default and quoted result names its place in the paper
   (§, Algorithm, Eq., Table, Figure).
8. **`## <Name> in OptunaSharp`.** The class, how it runs inside Optuna's ask-and-tell loop, what it evolves and
   what it hands to another sampler, where its state lives (resumable or in memory), and how it is validated
   (bit-exact against Optuna or a reference implementation, or behaviorally, with the test classes named). Then a
   runnable example and, right after it, a `text` block with exactly what the example prints (section 3).
9. **`## Defaults: the paper and OptunaSharp`.** A table with one row per parameter: the paper's value and where
   it is stated, OptunaSharp's default and its constructor argument, and a note where they differ or where the
   paper gives none. When the paper gives no values but its authors released code, the Note column may quote that
   code's configuration, linked and named as the code's, not the paper's (OpenAI-ES quotes the Humanoid
   configuration of `evolution-strategies-starter`).
10. **`## What our runs show`.** The measurement of section 1.4: what was run (problems, dimension, budget,
    seeds, samplers compared), the printed result, and for each claim whether the runs confirm it, confirm it in
    part, or contradict it. Results are medians with interquartile ranges, except when a run reproduces one of the
    paper's tables: then it reports the paper's own statistics (NSGA-II's Tables II and III give the mean and the
    variance of ten runs) and prints the paper's numbers beside ours, from constants in the kept code.
11. **`## Differences from the paper`.** Every way the implementation departs from the paper: what the paper
    does (with its place), what OptunaSharp does, why, and the effect. Box clamping, integer snapping, a numerical
    floor, a missing restart or a skipped variant all count. "None" is allowed only when the audit found none.
12. **`## Relationship to the lineage`.** Bullets that start with **From**, **To**, **Beside** or **Versus**, each
    linking a method page and saying what is inherited and what changes.
13. **`## See also`.** Related method pages with their years, then the guide pages, then the
    [API reference](website-src/api/index.md), separated by ` · `.
14. **Credit quote,** last: `> Based on <authors>, “<title>”, <venue> <volume> (<year>) <pages>: <the parts
    used>.` with the title linked to the canonical page.

Conditional parts, required when their condition holds:

- **A counterpart map.** When Optuna or OptunaHub ships a method of the same name that OptunaSharp does not
  follow, the "in OptunaSharp" section carries a table mapping their parameters and defaults to ours (QA-70).
- **Variants.** A variant the class implements (TuRBO-m, IPOP) gets its own `##` section after
  "in OptunaSharp", with its own example and output.

Anything else a method needs is welcome: a mechanism diagram, a knob reference, implementation notes, the history
of a behavior change, a worked example.

### Our Methods pages

OptunaSharp originals follow the same structure with these changes:

- The source line reads `An OptunaSharp original, built on <link to the host method page>`.
- `## The problem it solves` comes before "The idea", with a short snippet that shows the gap.
- The defaults table has the columns "OptunaSharp default" and "why" (there is no paper).
- `## Parity & isolation` follows "in OptunaSharp": how the original stays out of the bit-exact ports.
- "Differences from the paper" becomes `## Differences from the host`, measured against the method it extends.
- The lineage names **Prior art**, and the credit quote names the host papers: `> Built on …`.

### Stubs

A method that ships without a written page keeps a stub, exactly:

```markdown
# <Name> (<year>)

> 🚧 **Stub** — a full write-up (idea, pseudocode, OptunaSharp usage) is coming. Back to the [Methods overview](index.md).

**Paper:** [<Short citation>](<canonical URL>)
```

A stub may carry a counterpart map. A page leaves the stub form only when it meets this whole standard.

## 3. Code on the page

- The example uses the public API only and runs as shown. The page shows the file's code from its first `using`
  line; the `#:project` and `#:property` lines above it are not shown.
- One blank line after the `using` lines; no other blank lines in a short example. Lines stay within about
  80 characters, the width of the docs column.
- An example that would print a line per trial sets `OptunaLogging.SetVerbosity(LogLevel.Warning)` first.
- The `text` block under the example holds exactly what the file prints. It is pasted from a run, never typed.
- Every output block, every table or paragraph of measured numbers and every picture is preceded by an HTML
  comment that names the code that produced it and how to run it:

  ```html
  <!-- from: examples/methods/snes/SnesExample.cs; run: dotnet run -c Release examples/methods/snes/SnesExample.cs -->
  ```

  The comment is invisible on the site and lets anyone re-run the number. A number without such a comment does not
  belong on a paper page.

## 4. Where the code lives

All code behind a page is kept in [`examples/methods/<slug>/`](../examples/methods/), where `<slug>` is the page's
file name:

- `<Name>Example.cs`: the page's example, a .NET 10 file-based app (`#:project ../../../src/…`).
- `<Name>Runs.cs`: the measurement of "What our runs show"; it writes a CSV and prints the summary the page quotes.
- `draw_<slug>.py`: the pictures (the opening chart and the card still), drawn from the CSV with matplotlib.

The C# files follow the [`examples-writing`](../.claude/skills/examples-writing/SKILL.md) conventions (a `source:`
line naming the paper and the page, lowercase inline comments). CI's [`examples.yml`](../.github/workflows/examples.yml)
compiles every `.cs` file under `examples/`, so the code keeps building as the API changes.
[`examples/methods/README.md`](../examples/methods/README.md) lists each page's files and their run lines.

## 5. Formulas and pictures

- **Formulas** are MathJax LaTeX, `$…$` inline and `$$…$$` for display; the DocFX modern template typesets them.
  Unicode is fine for a symbol in running prose (`O(d)`, σ); code identifiers stay in backticks.
- **Pictures** come from the page's own runs, never from the paper: redraw a paper figure from our own data when
  one is needed. One look per page: matplotlib, a white background, dotted grid lines, one colour per method kept
  across every picture of the page.
- The opening picture is landscape, drawn 1400 px wide, and shows at most about 560 px tall in the 690 px docs
  column (the CSS caps it there and links the full-size file).
- Each page also gets a **card still**, 800 × 450 px (16:9), for the Methods index.
- Files: `docs/website-src/images/methods/<slug>/` for the page, `docs/website-src/images/methods/cards/<slug>.png`
  for the card.

## 6. The Methods index and the menu

The [Methods overview](website-src/docs/methods/index.md) has three parts:

1. **Contents of the written pages**: one link per written page. A click scrolls to that page's card and highlights
   it for a few seconds (`os-flash`, driven by `templates/optunasharp/public/main.js`).
2. **Written pages as cards**: the card still, the title with its year, and the subtitle. Each card has the id
   `card-<slug>`.
3. **All methods by lineage**: the tables, grouped by lineage and newest first, with ✅ (written) or 🚧 (stub) and
   the paper.

`docs/toc.yml` lists every method page under its role and lineage, with the same name and year as its title.

## 7. Links and wording

- Concepts link to Wikipedia; products and libraries to their official sites; OptunaSharp classes to the API
  reference or their guide; other methods to their method pages.
- Plain, active sentences. No marketing words; results are attributed ("the paper reports", "our runs show").
- Present the method as the paper defines it, and OptunaSharp's choices as choices.

## 8. Checklist

- [ ] The whole paper was read; the pages read are listed in the audit row.
- [ ] The audit lists every mismatch and every other problem found; the owner was shown the new rows.
- [ ] Front matter, title with year, subtitle, source line, opening picture, lead.
- [ ] The idea with display math and paper locations.
- [ ] In OptunaSharp: class, loop, state, validation, example, its exact output.
- [ ] Defaults: the paper and OptunaSharp.
- [ ] What our runs show: ≥ 10 seeds, medians and IQR (or the paper's statistics beside its numbers when
      reproducing its table), budget and dimension, each claim judged.
- [ ] Differences from the paper.
- [ ] Relationship to the lineage, See also, the credit quote last.
- [ ] Every number and picture preceded by a `<!-- from: …; run: … -->` comment naming kept code.
- [ ] Code in `examples/methods/<slug>/`, listed in its README; pictures and card in `images/methods/`.
- [ ] Index card, contents link and table mark; menu entry.
- [ ] DocFX 2.78.4 builds with no new warning; the rendered page was looked at.

## 9. Skeleton

The skeleton's own code blocks are fenced with three backticks, so it is shown inside a four-backtick fence.

````markdown
---
title: "<Name> (<year>)"
description: "<one-sentence subtitle>"
---

# <Name> (<year>)

<p class="os-article-sub"><one-sentence subtitle></p>

<p class="os-article-source"><Authors>, <a href="<canonical URL>"><Title></a>, <Venue> <Volume> (<Year>): <parts used></p>

<!-- from: examples/methods/<slug>/<Name>Runs.cs, examples/methods/<slug>/draw_<slug>.py; run: … -->
<figure class="os-figure"><a class="os-figure-full" href="~/images/methods/<slug>/<picture>.png" title="Open the full-size picture"><img src="~/images/methods/<slug>/<picture>.png" alt="<what it shows>"></a><figcaption><what it shows> (this page's runs, below).</figcaption></figure>

<Lead paragraph.>

## The idea

<Retold mechanism; display math with $$…$$; paper locations.>

## <Name> in OptunaSharp

<Class, loop, state, validation.>

```csharp
<the example, from its first using line>
```

<!-- from: examples/methods/<slug>/<Name>Example.cs; run: dotnet run -c Release examples/methods/<slug>/<Name>Example.cs -->
```text
<exactly what it prints>
```

## Defaults: the paper and OptunaSharp

| Parameter | The paper | OptunaSharp | Note |
|---|---|---|---|

## What our runs show

<!-- from: examples/methods/<slug>/<Name>Runs.cs; run: … -->
```text
<the printed summary>
```

<Each claim, judged.>

## Differences from the paper

- **<Topic>.** The paper <…> (<place>); OptunaSharp <…>, because <…>; effect: <…>.

## Relationship to the lineage

- **From [<Method> (<year>)](<slug>.md):** <…>

## See also

[<Method> (<year>)](<slug>.md) · [<Guide>](../<guide>.md) · the [API reference](../../api/index.md)

> Based on <authors>, “[<title>](<canonical URL>)”, <venue> <volume> (<year>) <pages>: <parts used>.
````
