"""Draw the xNES method page's pictures from the curves XnesBoxCheck.cs writes.

The opening chart: two panels in one landscape row (the separable and the rotated ellipsoid, d = 10), each with the
three ways XnesBoxCheck.cs runs the optimizer: without the box (the paper's xNES), clamped to the unit box and told
the drawn point (XnesSampler since QA-91), and clamped and told the clamped point (XnesSampler before QA-91). Each
line is the median best-so-far value over 10 seeds, its band the interquartile range, on log axes. The "no box"
lines of the two panels nearly coincide: that is the paper's rotation invariance; the clamped lines stall.

The card still for the Methods index: 800 x 450 px, the rotated panel alone, "no box" in colour and the two clamped
ways in grey.

Usage: python -I examples/methods/xnes/draw_xnes.py <xnes-box.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes xnes/xnes-box.png and cards/xnes.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

# One colour per mode, kept across both panels and the card; the paper's algorithm is the strongest colour.
MODES = {"no box": "#e8590c", "clamp, tell drawn": "#3b5bdb", "clamp, tell clamped": "#868e96"}
LABELS = {"no box": "no box (the paper)", "clamp, tell drawn": "box, told the drawn point (today)",
          "clamp, tell clamped": "box, told the clamped point (before QA-91)"}
PANELS = ("Separable ellipsoid", "Rotated ellipsoid")


def load(path):
    """Read the thinned best-so-far curves.

    Args:
        path: the CSV XnesBoxCheck.cs wrote (problem,mode,seed,evaluation,best).

    Returns:
        (evaluations, curves): the kept evaluation numbers, ascending, and {problem: {mode: array (seeds, n)}}.

    Raises:
        FileNotFoundError: the CSV is missing (run XnesBoxCheck.cs first).
        ValueError: the runs do not all keep the same evaluation numbers.
    """
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in csv.DictReader(open(path, encoding="utf-8")):
        rows[r["problem"]][r["mode"]][int(r["seed"])][int(r["evaluation"])] = float(r["best"])
    kept = None
    curves = {}
    for problem, by_mode in rows.items():
        curves[problem] = {}
        for mode, by_seed in by_mode.items():
            runs = []
            for seed in sorted(by_seed):
                ns = sorted(by_seed[seed])
                if kept is None:
                    kept = ns
                elif ns != kept:
                    raise ValueError(f"{problem}/{mode}/{seed} keeps other evaluation numbers")
                runs.append([by_seed[seed][n] for n in ns])
            curves[problem][mode] = np.array(runs)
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


def chart(evaluations, curves, dst):
    """Draw the two-panel opening chart.

    Args:
        evaluations: the kept evaluation numbers.
        curves: the curves from load().
        dst: the PNG to write (1400 x 600 px).
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=200, sharey=True)
    for ax, problem in zip(axes, PANELS):
        for mode, color in MODES.items():
            runs = curves[problem][mode]
            ax.fill_between(evaluations, np.percentile(runs, 25, axis=0), np.percentile(runs, 75, axis=0),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(evaluations, np.median(runs, axis=0), color=color, label=LABELS[mode],
                    linewidth=1.7 if mode == "no box" else 1.1)
        style(ax, problem + ", d = 10", 8)
        ax.set_xlabel("evaluation", fontsize=7.5)
    axes[0].set_ylabel("best value (median of 10 seeds)", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(evaluations, curves, dst):
    """Draw the 800 x 450 card still: the rotated panel, the paper's xNES in colour, the clamped ways in grey.

    Args:
        evaluations: the kept evaluation numbers.
        curves: the curves from load().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    for mode, color in MODES.items():
        main = mode == "no box"
        ax.plot(evaluations, np.median(curves["Rotated ellipsoid"][mode], axis=0),
                color=color if main else "#ced4da", linewidth=2.2 if main else 1.0, zorder=3 if main else 1,
                label=LABELS[mode])
    style(ax, "Rotated ellipsoid, d = 10", 7)
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "xnes"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    e, c = load(src)
    chart(e, c, os.path.join(out, "xnes", "xnes-box.png"))
    card(e, c, os.path.join(out, "cards", "xnes.png"))
    print("->", os.path.join(out, "xnes", "xnes-box.png"), "and", os.path.join(out, "cards", "xnes.png"))
