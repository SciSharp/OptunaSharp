"""Draw the NSGA-II method page's pictures from the populations NsgaiiRuns.cs writes.

The opening chart: three panels in one landscape row (ZDT1, ZDT3 and ZDT6 of the paper's Table I), each with the true
Pareto front as a line and, for seed 0, the population the paper measures (the elite set after the last of 250 or
500 generations): NSGAIISampler with the paper's settings in colour, with Optuna's defaults as open grey rings.

The card still for the Methods index: 800 x 450 px, the ZDT3 panel alone.

Usage: python -I examples/methods/nsga-ii/draw_nsga_ii.py <nsga-ii-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes nsga-ii/nsga-ii-fronts.png and cards/nsga-ii.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

PANELS = ("ZDT1", "ZDT3", "ZDT6")
PAPER, DEFAULTS = "paper settings", "defaults"
COLOUR = "#1971c2"


def load(path):
    """Read the measured populations and the sampled fronts.

    Args:
        path: the CSV NsgaiiRuns.cs wrote (problem,way,seed,f1,f2; the front rows have way "front" and seed -1).

    Returns:
        {(problem, way, seed): ([f1...], [f2...])}, the fronts under (problem, "front", -1).

    Raises:
        FileNotFoundError: the CSV is missing (run NsgaiiRuns.cs first).
    """
    points = defaultdict(lambda: ([], []))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs, ys = points[(r["problem"], r["way"], int(r["seed"]))]
            xs.append(float(r["f1"]))
            ys.append(float(r["f2"]))
    return points


def panel(ax, points, problem, size, legend):
    """Draw one problem: the front, the paper-settings population and the defaults population of seed 0.

    Args:
        ax: the matplotlib axis.
        points: the data from load().
        problem: the problem's name.
        size: the base font size in points.
        legend: whether this panel carries the legend.
    """
    fx, fy = points[(problem, "front", -1)]
    # ZDT3's front is disconnected: draw it as dots so no line bridges the gaps
    if problem == "ZDT3":
        ax.plot(fx, fy, ".", color="#868e96", markersize=1.2, label="true front", zorder=1)
    else:
        ax.plot(fx, fy, "-", color="#868e96", linewidth=0.9, label="true front", zorder=1)
    dx, dy = points[(problem, DEFAULTS, 0)]
    ax.scatter(dx, dy, s=9, facecolors="none", edgecolors="#adb5bd", linewidths=0.6,
               label="defaults (population 50)", zorder=2)
    px, py = points[(problem, PAPER, 0)]
    ax.scatter(px, py, s=7, color=COLOUR, label="paper settings (population 100)", zorder=3)
    ax.set_title(problem, fontsize=size + 1)
    ax.set_xlabel("f1", fontsize=size)
    ax.set_ylabel("f2", fontsize=size)
    ax.tick_params(labelsize=size - 1)
    ax.grid(True, linestyle=":", color="#dee2e6", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(fontsize=size - 1.5, frameon=False, loc="upper right")


def chart(points, dst):
    """Draw the three-panel opening chart.

    Args:
        points: the data from load().
        dst: the PNG to write (1400 x 520 px).
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), dpi=200)
    for i, (ax, problem) in enumerate(zip(axes, PANELS)):
        panel(ax, points, problem, 7, legend=(i == 0))
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(points, dst):
    """Draw the 800 x 450 card still: ZDT3.

    Args:
        points: the data from load().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    panel(ax, points, "ZDT3", 7, legend=True)
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "nsga-ii"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    data = load(src)
    chart(data, os.path.join(out, "nsga-ii", "nsga-ii-fronts.png"))
    card(data, os.path.join(out, "cards", "nsga-ii.png"))
    print("->", os.path.join(out, "nsga-ii", "nsga-ii-fronts.png"), "and", os.path.join(out, "cards", "nsga-ii.png"))
