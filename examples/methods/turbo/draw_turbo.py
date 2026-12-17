"""Draw the TuRBO method page's pictures from the curves CSV TurboRuns.cs writes.

The opening chart: the paper's Appendix A experiment (Figure 8) redrawn from this page's runs, one panel per test
function (10-D Ackley, Levy and Rastrigin, the 6-D Hartmann function) in a 2 x 2 grid: each way's median regret (the
best value found minus the function's minimum) over its 30 runs against the number of trials, on a log scale.

The card still for the Methods index: 800 x 450 px, the Ackley panel alone.

Usage: python -I examples/methods/turbo/draw_turbo.py <turbo-runs-curves.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes turbo/turbo-appendix-a.png and cards/turbo.png)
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

# the ways as TurboRuns.cs names them, with their colour, line style and width: TuRBO in blues, the baselines apart
WAYS = (("TuRBO-1", "#1971c2", "-", 1.8),
        ("TuRBO-1, best observation as centre", "#74c0fc", "--", 1.3),
        ("TuRBO-5", "#5f3dc4", "-", 1.5),
        ("GP-BO", "#e8590c", "-", 1.3),
        ("CMA-ES", "#2f9e44", "-", 1.3),
        ("TPE", "#868e96", "-", 1.1),
        ("Random", "#ced4da", "-", 1.1))
PROBLEMS = ("Ackley, d = 10", "Levy, d = 10", "Rastrigin, d = 10", "Hartmann, d = 6")


def load(path):
    """Read every run's best-so-far regret curve.

    Args:
        path: the curves CSV TurboRuns.cs wrote ("problem","way",seed,regret@10,regret@20,...).

    Returns:
        ({(problem, way): array (runs, points)}, the trial count at each point).

    Raises:
        FileNotFoundError: the CSV is missing (run TurboRuns.cs first).
    """
    curves = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        trials = np.array([int(h.split("@")[1]) for h in header[3:]])
        for row in reader:
            curves[(row[0], row[1])].append([float(v) for v in row[3:]])
    return {k: np.array(v) for k, v in curves.items()}, trials


def panel(ax, curves, trials, problem, size, legend):
    """Draw one function's median regret curves.

    Args:
        ax: the axis.
        curves: the curves from load().
        trials: the trial count at each curve point.
        problem: the function's name in the CSV.
        size: the base font size in points.
        legend: whether this panel carries the legend.
    """
    for way, colour, style, width in WAYS:
        runs = curves[(problem, way)]
        # a regret of exactly 0 cannot sit on a log axis; the floor is far below every plotted median
        median = np.maximum(np.median(runs, axis=0), 1e-12)
        ax.plot(trials, median, color=colour, linestyle=style, linewidth=width, label=way)
    ax.set_yscale("log")
    # ticks at 1, 2 and 5 of every decade, written plainly: a panel spanning less than a decade (Rastrigin) otherwise
    # gets matplotlib's large "6 x 10^1" minor labels
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, trials[-1])
    ax.set_title(problem, fontsize=size + 1)
    ax.set_xlabel("trials", fontsize=size)
    ax.set_ylabel("median regret", fontsize=size)
    ax.grid(True, which="major", linestyle=":", linewidth=0.5)
    ax.tick_params(labelsize=size - 1)
    if legend:
        ax.legend(fontsize=size - 1.5, frameon=False, loc="lower left")


def chart(curves, trials, dst):
    """Draw the 2 x 2 opening chart.

    Args:
        curves: the curves from load().
        trials: the trial count at each curve point.
        dst: the PNG to write (1400 x 1000 px).
    """
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), dpi=200)
    for i, (ax, problem) in enumerate(zip(axes.ravel(), PROBLEMS)):
        panel(ax, curves, trials, problem, 6, legend=i == 0)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(curves, trials, dst):
    """Draw the 800 x 450 card still: the Ackley panel.

    Args:
        curves: the curves from load().
        trials: the trial count at each curve point.
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    panel(ax, curves, trials, PROBLEMS[0], 6, legend=True)
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "turbo"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    all_curves, points = load(src)
    chart(all_curves, points, os.path.join(out, "turbo", "turbo-appendix-a.png"))
    card(all_curves, points, os.path.join(out, "cards", "turbo.png"))
    print("->", os.path.join(out, "turbo", "turbo-appendix-a.png"), "and", os.path.join(out, "cards", "turbo.png"))
