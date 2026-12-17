"""Draw the SMS-EMOA method page's pictures from the populations SmsEmoaRuns.cs writes.

The opening chart: two panels in one landscape row, the paper's §3.1 study redone: the EBN problems with γ = 4 (a
convex front with a knee) and γ = 0.5 (concave), 20 variables, 20,000 trials, seed 0. Each panel draws the true front
as a line, SMS-EMOA's final population of 100 in colour and NSGA-II's as open grey rings, so where each algorithm puts
its points can be compared: SMS-EMOA after the hypervolume, NSGA-II after the crowding distance.

The card still for the Methods index: 800 x 450 px, the γ = 4 panel alone.

Usage: python -I examples/methods/sms-emoa/draw_sms_emoa.py <sms-emoa-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes sms-emoa/sms-emoa-ebn.png and cards/sms-emoa.png)
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

PANELS = (("EBN, γ = 4", "EBN, γ = 4: convex, with a knee"), ("EBN, γ = 0.5", "EBN, γ = 0.5: concave"))
COLOUR = "#e8590c"


def load(path):
    """Read the EBN populations (seed 0) and fronts.

    Args:
        path: the CSV SmsEmoaRuns.cs wrote ("problem",way,seed,f1,f2; front rows have way "front" and seed -1).

    Returns:
        {(problem, way): ([f1...], [f2...])} for the EBN problems.

    Raises:
        FileNotFoundError: the CSV is missing (run SmsEmoaRuns.cs first).
    """
    points = defaultdict(lambda: ([], []))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["problem"].startswith("EBN") or r["seed"] not in ("0", "-1"):
                continue
            xs, ys = points[(r["problem"], r["way"])]
            xs.append(float(r["f1"]))
            ys.append(float(r["f2"]))
    return points


def panel(ax, points, problem, title, size, legend):
    """Draw one EBN problem: its front, SMS-EMOA's population and NSGA-II's.

    Args:
        ax: the matplotlib axis.
        points: the data from load().
        problem: the problem's name in the CSV.
        title: the panel title.
        size: the base font size in points.
        legend: whether this panel carries the legend.
    """
    fx, fy = points[(problem, "front")]
    ax.plot(fx, fy, "-", color="#868e96", linewidth=0.9, label="true front", zorder=1)
    nx, ny = points[(problem, "NSGA-II")]
    ax.scatter(nx, ny, s=11, facecolors="none", edgecolors="#adb5bd", linewidths=0.6, label="NSGA-II", zorder=2)
    sx, sy = points[(problem, "SMS-EMOA")]
    ax.scatter(sx, sy, s=7, color=COLOUR, label="SMS-EMOA", zorder=3)
    ax.set_title(title, fontsize=size + 1)
    ax.set_xlabel("f1", fontsize=size)
    ax.set_ylabel("f2", fontsize=size)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=size - 1)
    ax.grid(True, linestyle=":", color="#dee2e6", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(fontsize=size - 1.5, frameon=False, loc="upper right")


def chart(points, dst):
    """Draw the two-panel opening chart.

    Args:
        points: the data from load().
        dst: the PNG to write (1400 x 680 px).
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), dpi=200)
    for i, (ax, (problem, title)) in enumerate(zip(axes, PANELS)):
        panel(ax, points, problem, title, 7, legend=(i == 0))
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(points, dst):
    """Draw the 800 x 450 card still: the γ = 4 panel.

    Args:
        points: the data from load().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    panel(ax, points, PANELS[0][0], PANELS[0][1], 7, legend=True)
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "sms-emoa"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    data = load(src)
    chart(data, os.path.join(out, "sms-emoa", "sms-emoa-ebn.png"))
    card(data, os.path.join(out, "cards", "sms-emoa.png"))
    print("->", os.path.join(out, "sms-emoa", "sms-emoa-ebn.png"), "and", os.path.join(out, "cards", "sms-emoa.png"))
