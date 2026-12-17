"""Draw the SNES method page's pictures from the curves SnesRuns.cs writes.

The page's opening chart: three panels in one landscape row (the separable ellipsoid, the rotated ellipsoid and
Rosenbrock, d = 10), each line the median best-so-far value over the 10 seeds and its band the interquartile range,
log scales on both axes so the first hundred trials and the 20,000th share one picture; a dotted line marks 2,000
trials, a typical tuning budget. The picture is 1400 px wide and shows about 300 px tall in the 690 px docs column
(the paper-page standard caps pictures at 560 px). One colour per sampler, SNES the strongest.

The card still for the Methods index: 800 x 450 px (16:9), the separable panel alone with SNES drawn over the others
in grey, because the card says what SNES is for.

Usage: python -I examples/methods/snes/draw_snes.py <snes-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes snes/snes-runs.png and cards/snes.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

COLORS = {"SNES": "#3b5bdb", "OpenAI-ES": "#868e96", "xNES": "#e8590c", "CMA-ES": "#2f9e44"}
# A log axis cannot show 0, and SNES reaches exactly 0 on the separable ellipsoid (its mean lands on the box centre,
# where the transform gives x = 0 exactly). Values below FLOOR are drawn at FLOOR; the page's caption says so.
FLOOR = 1e-30
PANELS = (("ellipsoid", "Separable ellipsoid"), ("rotated-ellipsoid", "Rotated ellipsoid"),
          ("rosenbrock", "Rosenbrock"))


def load(path):
    """Read the thinned best-so-far curves.

    Args:
        path: the CSV SnesRuns.cs wrote (problem,sampler,seed,trial,best).

    Returns:
        (trials, curves): the kept trial numbers, ascending, and {problem: {sampler: array (seeds, len(trials))}}.

    Raises:
        FileNotFoundError: the CSV is missing (run SnesRuns.cs first).
        ValueError: the runs do not all keep the same trial numbers.
    """
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in csv.DictReader(open(path, encoding="utf-8")):
        rows[r["problem"]][r["sampler"]][int(r["seed"])][int(r["trial"])] = float(r["best"])
    trials = None
    curves = {}
    for problem, by_sampler in rows.items():
        curves[problem] = {}
        for sampler, by_seed in by_sampler.items():
            runs = []
            for seed in sorted(by_seed):
                kept = sorted(by_seed[seed])
                if trials is None:
                    trials = kept
                elif kept != trials:
                    raise ValueError(f"{problem}/{sampler}/{seed} keeps other trial numbers")
                runs.append([by_seed[seed][n] for n in kept])
            curves[problem][sampler] = np.array(runs)
    return np.array(trials), curves


def style(ax, title, size):
    """Apply the page's one look to an axis: log scales, dotted grid, no top/right spines.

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


def chart(trials, curves, dst):
    """Draw the three-panel opening chart.

    Args:
        trials: the kept trial numbers.
        curves: the curves from load().
        dst: the PNG to write.
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), dpi=200)
    for ax, (problem, title) in zip(axes, PANELS):
        for sampler, color in COLORS.items():
            runs = np.maximum(curves[problem][sampler], FLOOR)
            ax.fill_between(trials, np.percentile(runs, 25, axis=0), np.percentile(runs, 75, axis=0),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(trials, np.median(runs, axis=0), color=color, label=sampler,
                    linewidth=1.7 if sampler == "SNES" else 1.1)
        ax.axvline(2000, color="#868e96", linestyle=":", linewidth=0.9)
        style(ax, title, 8)
        ax.set_xlabel("trial", fontsize=7.5)
    axes[0].set_ylabel("best value (median of 10 seeds)", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(trials, curves, dst):
    """Draw the 800 x 450 card still: the separable panel, SNES in colour over the others in grey.

    Args:
        trials: the kept trial numbers.
        curves: the curves from load().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    for sampler, color in COLORS.items():
        main = sampler == "SNES"
        ax.plot(trials, np.median(np.maximum(curves["ellipsoid"][sampler], FLOOR), axis=0),
                color=color if main else "#ced4da",
                linewidth=2.2 if main else 1.0, zorder=3 if main else 1, label=sampler)
    style(ax, "Separable ellipsoid, d = 10", 7)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "snes"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    t, c = load(src)
    chart(t, c, os.path.join(out, "snes", "snes-runs.png"))
    card(t, c, os.path.join(out, "cards", "snes.png"))
    print("->", os.path.join(out, "snes", "snes-runs.png"), "and", os.path.join(out, "cards", "snes.png"))
