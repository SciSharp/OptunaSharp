"""Draw the AGE-MOEA method page's pictures from the files AgeMoeaRuns.cs writes.

The opening chart: three 3-D panels in one landscape row, MaF1 (a linear front, inverted), MaF2 (concave) and MaF3
(convex) with three objectives, the three geometries the paper's Table 3 spans. Each panel shows the final population
of AGE-MOEA as the paper defines it (its survival with the original SBX, the "as the paper, PlatEMO's operator" way)
in colour and of NSGA-III (NSGAIIISampler) as open grey rings, both with Table 1's settings, over the true front drawn
as a light mesh. Each is its way's median run among the runs that reached the true front (AgeMoeaRuns.cs picks them);
the title carries the exponent p that AGE-MOEA's last generation estimated (Eq. 8). On the convex MaF3 this redraws
the paper's Fig. 2 from our runs.

The card still for the Methods index: 800 x 450 px, the MaF3 panel alone.

Usage: python -I examples/methods/age-moea/draw_age_moea.py <age-moea-runs.csv> [out-dir]
       (reads <age-moea-runs>-fronts.csv beside it; out-dir defaults to docs/website-src/images/methods; writes
       age-moea/age-moea-fronts.png and cards/age-moea.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

COLOUR = "#1971c2"
AGE_WAY = "AGE-MOEA as the paper, PlatEMO's operator"  # the method as the paper defines it, in this page's code
CASES = (("MaF1, M = 3", "MaF1: linear, inverted"),
         ("MaF2, M = 3", "MaF2: concave"),
         ("MaF3, M = 3", "MaF3: convex"))


def load(runs_path):
    """Read the median runs' final populations and their exponents p.

    Args:
        runs_path: the runs CSV AgeMoeaRuns.cs wrote ("case","way",seed,igd,p,cut_beyond_first); the populations
            are read from the "-fronts" CSV beside it ("case","way",seed,f1,f2,f3).

    Returns:
        ({(case, way): array (n, 3)}, {(case, way, seed): p}).

    Raises:
        FileNotFoundError: a CSV is missing (run AgeMoeaRuns.cs first).
    """
    stem, ext = os.path.splitext(runs_path)
    p = {}
    with open(runs_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p[(r["case"], r["way"], int(r["seed"]))] = float(r["p"])
    rows = defaultdict(list)
    seeds = {}
    with open(stem + "-fronts" + ext, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["case"], r["way"])].append((float(r["f1"]), float(r["f2"]), float(r["f3"])))
            seeds[(r["case"], r["way"])] = int(r["seed"])
    shown_p = {k: p[(k[0], k[1], s)] for k, s in seeds.items()}
    return {k: np.array(v) for k, v in rows.items()}, shown_p


def front(ax, case):
    """Draw the problem's true front as a light wireframe.

    Args:
        ax: the 3-D axis.
        case: the case's name (MaF1, MaF2 or MaF3).
    """
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 13))
    if case.startswith("MaF1"):
        # one minus the unit simplex: the triangle through (0, 1, 1), (1, 0, 1) and (1, 1, 0)
        a, b = u * (1 - v), u * v
        x, y, z = 1 - a, 1 - b, a + b
    elif case.startswith("MaF2"):
        # the unit sphere where both angles lie in [π/8, 3π/8]
        t1, t2 = (u / 2 + 0.25) * np.pi / 2, (v / 2 + 0.25) * np.pi / 2
        x, y, z = np.cos(t1) * np.cos(t2), np.cos(t1) * np.sin(t2), np.sin(t1)
    else:
        # DTLZ2's sphere with the first two objectives to the fourth power and the last squared
        t1, t2 = u * np.pi / 2, v * np.pi / 2
        x, y, z = (np.cos(t1) * np.cos(t2)) ** 4, (np.cos(t1) * np.sin(t2)) ** 4, np.sin(t1) ** 2
    ax.plot_wireframe(x, y, z, color="#ced4da", linewidth=0.4)


def panel(ax, data, shown_p, case, title, size):
    """Draw one case: the front, NSGA-III's population and AGE-MOEA's population.

    Args:
        ax: the 3-D axis.
        data: the populations from load().
        shown_p: the exponents from load().
        case: the case's name in the CSV.
        title: the panel title.
        size: the base font size in points.
    """
    front(ax, case)
    limit = 1.15
    nsga3 = data[(case, "NSGA-III")]
    age = data[(case, AGE_WAY)]
    # a member still behind the front can sit outside the front's box: keep the view on the box
    nsga3 = nsga3[np.all(nsga3 <= limit, axis=1)]
    age = age[np.all(age <= limit, axis=1)]
    ax.scatter(nsga3[:, 0], nsga3[:, 1], nsga3[:, 2], s=10, facecolors="none", edgecolors="#868e96",
               linewidths=0.5, label="NSGA-III", depthshade=False)
    ax.scatter(age[:, 0], age[:, 1], age[:, 2], s=6, color=COLOUR, label="AGE-MOEA", depthshade=False)
    ax.set_title(f"{title} (AGE-MOEA's p = {shown_p[(case, AGE_WAY)]:.2f})", fontsize=size + 1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_zlim(0, limit)
    ax.view_init(elev=25, azim=45)
    ax.set_box_aspect(None, zoom=0.86)  # leave room inside the panel for the axis labels
    ax.tick_params(labelsize=size - 2)
    for setter, name in ((ax.set_xlabel, "f1"), (ax.set_ylabel, "f2"), (ax.set_zlabel, "f3")):
        setter(name, fontsize=size - 1)


def chart(data, shown_p, dst):
    """Draw the three-panel opening chart.

    Args:
        data: the populations from load().
        shown_p: the exponents from load().
        dst: the PNG to write (1400 x 520 px).
    """
    fig = plt.figure(figsize=(7.0, 2.6), dpi=200)
    for i, (case, title) in enumerate(CASES):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        panel(ax, data, shown_p, case, title, 6)
        if i == 0:
            ax.legend(fontsize=5, frameon=False, loc="upper left")
    # tight_layout misjudges 3-D axes and cuts the first panel's z labels; place the three panels by hand
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.93, wspace=0.02)
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(data, shown_p, dst):
    """Draw the 800 x 450 card still: MaF3.

    Args:
        data: the populations from load().
        shown_p: the exponents from load().
        dst: the PNG to write.
    """
    fig = plt.figure(figsize=(4.0, 2.25), dpi=200)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    panel(ax, data, shown_p, CASES[2][0], CASES[2][1], 6)
    ax.legend(fontsize=5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "age-moea"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    populations, exponents = load(src)
    chart(populations, exponents, os.path.join(out, "age-moea", "age-moea-fronts.png"))
    card(populations, exponents, os.path.join(out, "cards", "age-moea.png"))
    print("->", os.path.join(out, "age-moea", "age-moea-fronts.png"), "and", os.path.join(out, "cards", "age-moea.png"))
