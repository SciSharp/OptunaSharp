"""Draw the REMBO method page's pictures from the CSVs RemboRuns.cs and RemboProjection.cs write.

The opening chart, three panels side by side, each the median optimality gap (the best value found minus Branin's
minimum) against the number of evaluations, on a log scale:
  1. the paper's Figure 4 (left) rerun in a study: Branin hidden in D = 25 parameters, REMBO with d = 2 and k = 4
     (Table 1's best) and with d = 4 and one embedding, GP-BO and random search, 10 runs each (RemboRuns.cs);
  2. the same with the objective rotated (Figure 4, middle);
  3. REMBO's own optimizer with d = 4 and one embedding (k = 1) on three objectives, 50 runs each
     (RemboProjection.cs): Branin read at the unclipped A y (the authors' demo), at the clipped p_X(A y) plus a slope
     outside the box, and at p_X(A y) itself (what a study evaluates).

The card still for the Methods index: 800 x 450 px, the first panel alone.

Usage: python -I examples/methods/rembo/draw_rembo.py <rembo-runs.csv> <rembo-projection.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes rembo/rembo-branin.png and cards/rembo.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import matplotlib.ticker  # noqa: E402,F401  (the tick locators and formatters, reached as matplotlib.ticker)
import numpy as np  # noqa: E402

# the study ways as RemboRuns.cs names them, with their label, colour, line style and width: REMBO in blues, the
# paper's Figure 4 ways (REMBO with d = 2 and k = 4, REMBO with d = 4, standard Bayesian optimization, random search)
STUDY_WAYS = (("REMBO d = 2, k = 4", "REMBO, d = 2, k = 4", "#1971c2", "-", 1.8),
              ("REMBO d = 4, k = 1", "REMBO, d = 4, k = 1", "#74c0fc", "-", 1.5),
              ("GP-BO", "GP-BO", "#e8590c", "-", 1.3),
              ("Random", "Random search", "#adb5bd", "-", 1.2))
# the objectives as RemboProjection.cs names them, with their label, colour, line style and width; "with the
# projection" is what a study evaluates, so it keeps the light blue of REMBO with d = 4 in the other panels
OBJECTIVES = (("without it", "without the projection (the authors' demo)", "#2f9e44", "-", 1.4),
              ("with a slope outside", "projected, with a slope outside the box", "#5f3dc4", "--", 1.4),
              ("with the projection", "with the projection (a study)", "#74c0fc", "-", 1.5))
# the configuration the third panel shows
PROJECTION_D, PROJECTION_K = 4, 1


def load_study(path):
    """Read every study run's best-so-far gap curve.

    Args:
        path: the CSV RemboRuns.cs wrote ("problem","way",seed,gap@10,gap@20,...).

    Returns:
        ({(problem, way): array (runs, points)}, the evaluation count at each point).

    Raises:
        FileNotFoundError: the CSV is missing (run RemboRuns.cs first).
    """
    curves = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        evaluations = np.array([int(h.split("@")[1]) for h in header[3:]])
        for row in reader:
            curves[(row[0], row[1])].append([float(v) for v in row[3:]])
    return {k: np.array(v) for k, v in curves.items()}, evaluations


def load_projection(path):
    """Read every RemboProjection.cs run's best-so-far gap curve.

    Args:
        path: the CSV RemboProjection.cs wrote ("objective","kernel",d,k,seed,outside,gap@10,gap@20,...).

    Returns:
        ({(objective, kernel, d, k): array (runs, points)}, the evaluation count at each point).

    Raises:
        FileNotFoundError: the CSV is missing (run RemboProjection.cs first).
    """
    curves = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        evaluations = np.array([int(h.split("@")[1]) for h in header[6:]])
        for row in reader:
            curves[(row[0], row[1], int(row[2]), int(row[3]))].append([float(v) for v in row[6:]])
    return {k: np.array(v) for k, v in curves.items()}, evaluations


def style(ax, title, size, ylabel):
    """Give a panel the page's look: a log axis with plain 1-2-5 ticks, dotted grid lines, labels.

    Args:
        ax: the axis.
        title: the panel's title.
        size: the base font size in points.
        ylabel: whether this panel carries the y label.
    """
    ax.set_yscale("log")
    # decades only, written plainly (0.001, 0.1, 10): the gaps span seven decades
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 500)
    ax.set_title(title, fontsize=size + 1)
    ax.set_xlabel("evaluations", fontsize=size)
    if ylabel:
        ax.set_ylabel("median optimality gap", fontsize=size)
    ax.grid(True, which="major", linestyle=":", linewidth=0.5)
    ax.tick_params(labelsize=size - 1)


def study_panel(ax, curves, evaluations, problem, title, size, ylabel=True):
    """Draw one problem's median gap curves for the study ways.

    Args:
        ax: the axis.
        curves: the curves from load_study().
        evaluations: the evaluation count at each curve point.
        problem: the problem's name in the CSV ("D = 25" or "D = 25, rotated").
        title: the panel's title.
        size: the base font size in points.
        ylabel: whether this panel carries the y label.
    """
    for way, label, colour, line, width in STUDY_WAYS:
        # a gap of exactly 0 cannot sit on a log axis; the floor is far below every plotted median
        median = np.maximum(np.median(curves[(problem, way)], axis=0), 1e-12)
        ax.plot(evaluations, median, color=colour, linestyle=line, linewidth=width, label=label)
    style(ax, title, size, ylabel)
    ax.legend(fontsize=size - 1.5, frameon=False, loc="lower left")


def projection_panel(ax, curves, evaluations, size):
    """Draw REMBO's optimizer on the three objectives for one (d, k).

    Args:
        ax: the axis.
        curves: the curves from load_projection().
        evaluations: the evaluation count at each curve point.
        size: the base font size in points.
    """
    for objective, label, colour, line, width in OBJECTIVES:
        runs = curves[(objective, "low-dimensional", PROJECTION_D, PROJECTION_K)]
        median = np.maximum(np.median(runs, axis=0), 1e-12)
        ax.plot(evaluations, median, color=colour, linestyle=line, linewidth=width, label=label)
    style(ax, f"REMBO's optimizer, d = {PROJECTION_D}, k = {PROJECTION_K}", size, ylabel=False)
    ax.legend(fontsize=size - 1.5, frameon=False, loc="lower left")


def chart(study, study_evaluations, projection, projection_evaluations, dst):
    """Draw the three-panel opening chart.

    Args:
        study: the curves from load_study().
        study_evaluations: their evaluation counts.
        projection: the curves from load_projection().
        projection_evaluations: their evaluation counts.
        dst: the PNG to write (1400 x 520 px).
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), dpi=200, sharey=True)
    study_panel(axes[0], study, study_evaluations, "D = 25", "Branin in D = 25", 6)
    study_panel(axes[1], study, study_evaluations, "D = 25, rotated", "Branin in D = 25, rotated", 6, ylabel=False)
    projection_panel(axes[2], projection, projection_evaluations, 6)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(study, study_evaluations, dst):
    """Draw the 800 x 450 card still: the first panel alone.

    Args:
        study: the curves from load_study().
        study_evaluations: their evaluation counts.
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    study_panel(ax, study, study_evaluations, "D = 25", "Branin in D = 25", 6)
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    study_csv, projection_csv = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "rembo"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    study_curves, study_points = load_study(study_csv)
    projection_curves, projection_points = load_projection(projection_csv)
    chart(study_curves, study_points, projection_curves, projection_points,
          os.path.join(out, "rembo", "rembo-branin.png"))
    card(study_curves, study_points, os.path.join(out, "cards", "rembo.png"))
    print("->", os.path.join(out, "rembo", "rembo-branin.png"), "and", os.path.join(out, "cards", "rembo.png"))
