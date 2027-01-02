"""Draw the OpenAI-ES method page's pictures from the curves OpenAiEsRuns.cs writes.

The opening chart: three panels in one landscape row (the shifted sphere, Rosenbrock and the noisy shifted sphere,
d = 10), each with the five samplers of OpenAiEsRuns.cs. Each line is the median over 10 seeds of the best value so
far (on the noisy sphere: the noise-free value of the trial with the best noisy value), its band the interquartile
range, on log axes. The three OpenAI-ES variants share a hue family (the default strongest, the paper's fixed σ
dashed, the unmirrored one dotted); SNES and CMA-ES are grey references. Each panel's y axis fits the OpenAI-ES
curves, so the references leave it at the bottom edge where they converge further (the page's tables give their
values).

The card still for the Methods index: 800 x 450 px, the shifted sphere alone, the default and the fixed σ in colour
and the rest in grey, on the same zoomed axis.

Usage: python -I examples/methods/openai-es/draw_openai_es.py <openai-es-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes openai-es/openai-es-runs.png and
       cards/openai-es.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

# sampler -> (colour, line style, width): the OpenAI-ES family in one hue, the references in greys
STYLE = {
    "OpenAI-ES": ("#c2255c", "-", 1.8),
    "OpenAI-ES (σ fixed)": ("#c2255c", "--", 1.2),
    "OpenAI-ES (unmirrored)": ("#f783ac", ":", 1.4),
    "SNES": ("#495057", "-", 1.0),
    "CMA-ES": ("#adb5bd", "-", 1.0),
}
PANELS = (("sphere", "Shifted sphere"), ("rosenbrock", "Rosenbrock"), ("noisy-sphere", "Noisy shifted sphere"))
FLOOR = 1e-30  # a curve that reaches exactly 0 is drawn here: a log axis has no 0


def load(path):
    """Read the thinned best-so-far curves.

    Args:
        path: the CSV OpenAiEsRuns.cs wrote (problem,sampler,seed,trial,best).

    Returns:
        (trials, curves): the kept trial numbers, ascending, and {problem: {sampler: array (seeds, n)}}.

    Raises:
        FileNotFoundError: the CSV is missing (run OpenAiEsRuns.cs first).
        ValueError: the runs do not all keep the same trial numbers.
    """
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["problem"]][r["sampler"]][int(r["seed"])][int(r["trial"])] = float(r["best"])
    kept = None
    curves = {}
    for problem, by_sampler in rows.items():
        curves[problem] = {}
        for sampler, by_seed in by_sampler.items():
            runs = []
            for seed in sorted(by_seed):
                ns = sorted(by_seed[seed])
                if kept is None:
                    kept = ns
                elif ns != kept:
                    raise ValueError(f"{problem}/{sampler}/{seed} keeps other trial numbers")
                runs.append([max(by_seed[seed][n], FLOOR) for n in ns])
            curves[problem][sampler] = np.array(runs)
    return np.array(kept), curves


def style(ax, title, size):
    """Apply the page's look: log axes, dotted grid, no top/right spines.

    Args:
        ax: the matplotlib axis.
        title: the panel title.
        size: the base font size in points.
    """
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=size + 1)
    ax.tick_params(labelsize=size - 1)
    ax.grid(True, which="major", linestyle=":", color="#adb5bd", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def zoom(ax, curves, problem):
    """Fit the y axis to the OpenAI-ES family, so its three variants can be told apart.

    SNES and CMA-ES reach 1e-30 on the noise-free problems; an axis that showed them would squeeze the OpenAI-ES
    curves into one line. Their curves are clipped at the bottom edge instead (the page's tables give their values).

    Args:
        ax: the matplotlib axis.
        curves: the curves from load().
        problem: the panel's problem key.
    """
    family = [curves[problem][s] for s in STYLE if s.startswith("OpenAI-ES")]
    low = min(np.percentile(runs, 25, axis=0).min() for runs in family)
    high = max(np.median(runs, axis=0).max() for runs in family)
    ax.set_ylim(low / 2, high * 1.5)


def chart(trials, curves, dst):
    """Draw the three-panel opening chart.

    Args:
        trials: the kept trial numbers.
        curves: the curves from load().
        dst: the PNG to write (1400 x 560 px).
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), dpi=200)
    for ax, (problem, title) in zip(axes, PANELS):
        for sampler, (color, dash, width) in STYLE.items():
            runs = curves[problem][sampler]
            if sampler.startswith("OpenAI-ES"):  # bands only for the family the page is about: five would blur
                ax.fill_between(trials, np.percentile(runs, 25, axis=0), np.percentile(runs, 75, axis=0),
                                color=color, alpha=0.12, linewidth=0)
            ax.plot(trials, np.median(runs, axis=0), color=color, linestyle=dash, linewidth=width, label=sampler)
        style(ax, title + ", d = 10", 7)
        zoom(ax, curves, problem)
        ax.set_xlabel("trial", fontsize=7)
    axes[0].set_ylabel("best value (median of 10 seeds)", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(trials, curves, dst):
    """Draw the 800 x 450 card still: the shifted sphere, the default and the fixed σ in colour, the rest in grey.

    Args:
        trials: the kept trial numbers.
        curves: the curves from load().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    for sampler, (color, dash, width) in STYLE.items():
        main = sampler in ("OpenAI-ES", "OpenAI-ES (σ fixed)")
        ax.plot(trials, np.median(curves["sphere"][sampler], axis=0), color=color if main else "#ced4da",
                linestyle=dash, linewidth=2.0 if main else 0.9, zorder=3 if main else 1, label=sampler)
    style(ax, "Shifted sphere, d = 10", 7)
    zoom(ax, curves, "sphere")
    ax.legend(fontsize=5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "openai-es"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    t, c = load(src)
    chart(t, c, os.path.join(out, "openai-es", "openai-es-runs.png"))
    card(t, c, os.path.join(out, "cards", "openai-es.png"))
    print("->", os.path.join(out, "openai-es", "openai-es-runs.png"), "and", os.path.join(out, "cards", "openai-es.png"))
