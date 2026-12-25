"""Draw the NSGA-III method page's pictures from the populations NsgaiiiRuns.cs writes.

The opening chart: two 3-D panels in one landscape row, DTLZ1 and DTLZ2 with three objectives as in the paper's
Figs. 5 and 8, each with NSGAIIISampler's final population for seed 0 with the paper's settings (population 92 and
91 reference points) in colour, Optuna's defaults (population 50, 10 reference points) as open grey rings, and the
true front drawn as a light mesh: the triangle f1 + f2 + f3 = 0.5 for DTLZ1, the unit sphere's octant for DTLZ2.

The card still for the Methods index: 800 x 450 px, the DTLZ2 panel alone.

Usage: python -I examples/methods/nsga-iii/draw_nsga_iii.py <nsga-iii-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes nsga-iii/nsga-iii-fronts.png and
       cards/nsga-iii.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

COLOUR = "#2f9e44"
CASES = (("DTLZ1, M = 3", "DTLZ1, three objectives"), ("DTLZ2, M = 3", "DTLZ2, three objectives"))


def load(path):
    """Read seed 0's final populations.

    Args:
        path: the CSV NsgaiiiRuns.cs wrote ("case",way,f1,f2,f3).

    Returns:
        {(case, way): array (n, 3)}.

    Raises:
        FileNotFoundError: the CSV is missing (run NsgaiiiRuns.cs first).
    """
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["case"], r["way"])].append((float(r["f1"]), float(r["f2"]), float(r["f3"])))
    return {k: np.array(v) for k, v in rows.items()}


def front(ax, case):
    """Draw the true front as a light wireframe.

    Args:
        ax: the 3-D axis.
        case: the case's name (DTLZ1 or DTLZ2).
    """
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 13))
    if case.startswith("DTLZ1"):
        # the triangle f1 + f2 + f3 = 0.5, parametrized over the unit square and folded onto it
        a, b = u * (1 - v), u * v
        x, y, z = 0.5 * a, 0.5 * b, 0.5 * (1 - a - b)
    else:
        a, b = u * np.pi / 2, v * np.pi / 2
        x, y, z = np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)
    ax.plot_wireframe(x, y, z, color="#ced4da", linewidth=0.4)


def panel(ax, data, case, title, size):
    """Draw one case: the front, the defaults' population and the paper settings' population.

    Args:
        ax: the 3-D axis.
        data: the data from load().
        case: the case's name in the CSV.
        title: the panel title.
        size: the base font size in points.
    """
    front(ax, case)
    d = data[(case, "defaults")]
    p = data[(case, "paper settings")]
    # the defaults' population can sit far from the front on DTLZ1: keep the view on the front's own box
    limit = 0.6 if case.startswith("DTLZ1") else 1.15
    d = d[np.all(d <= limit, axis=1)]
    ax.scatter(d[:, 0], d[:, 1], d[:, 2], s=10, facecolors="none", edgecolors="#868e96", linewidths=0.5,
               label="defaults (population 50)", depthshade=False)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=6, color=COLOUR, label="paper settings (population 92)", depthshade=False)
    ax.set_title(title, fontsize=size + 1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_zlim(0, limit)
    ax.view_init(elev=25, azim=45)
    ax.tick_params(labelsize=size - 2)
    for setter, name in ((ax.set_xlabel, "f1"), (ax.set_ylabel, "f2"), (ax.set_zlabel, "f3")):
        setter(name, fontsize=size - 1)


def chart(data, dst):
    """Draw the two-panel opening chart.

    Args:
        data: the data from load().
        dst: the PNG to write (1400 x 680 px).
    """
    fig = plt.figure(figsize=(7.0, 3.4), dpi=200)
    for i, (case, title) in enumerate(CASES):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        panel(ax, data, case, title, 7)
        if i == 0:
            ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(data, dst):
    """Draw the 800 x 450 card still: DTLZ2.

    Args:
        data: the data from load().
        dst: the PNG to write.
    """
    fig = plt.figure(figsize=(4.0, 2.25), dpi=200)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    panel(ax, data, CASES[1][0], CASES[1][1], 6)
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "nsga-iii"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    loaded = load(src)
    chart(loaded, os.path.join(out, "nsga-iii", "nsga-iii-fronts.png"))
    card(loaded, os.path.join(out, "cards", "nsga-iii.png"))
    print("->", os.path.join(out, "nsga-iii", "nsga-iii-fronts.png"), "and", os.path.join(out, "cards", "nsga-iii.png"))
