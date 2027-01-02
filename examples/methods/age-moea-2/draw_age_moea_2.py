"""Draw the AGE-MOEA-2 method page's pictures from the files AgeMoea2Geometry.cs and AgeMoea2Runs.cs write.

The opening chart, two panels in one landscape row:
  (a) the exponent p each estimate finds at every point of the unit curves ||a||_p = 1 (p = 0.5, 1, 2 and 4) in the
      quadrant, by the point's angle: AGE-MOEA's Eq. 4 is exact only on the bisector, AGE-MOEA-2's Newton-Raphson
      (pymoo's find_zero, which OptunaSharp ports) at every point; Figure 1's points A (as drawn), B and C are marked
      on the circle p = 2;
  (b) the hypervolume of the final populations on WFG1-9 with three objectives: each way's median over its runs
      divided by the paper's median for AGE-MOEA-II (Table 2), the bar spanning the interquartile range, likewise
      divided.

The card still for the Methods index: 800 x 450 px, panel (a) alone.

Usage: python -I examples/methods/age-moea-2/draw_age_moea_2.py <curves.csv> <age-moea-2-runs.csv> [out-dir]
       (out-dir defaults to docs/website-src/images/methods; writes age-moea-2/age-moea-2-geometry-hv.png and
       cards/age-moea-2.png)
"""
import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no window: render straight to files
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
import numpy as np  # noqa: E402

NEWTON = "#1971c2"  # AGE-MOEA-2's estimate, and AGE-MOEA-2 as the paper defines it
EQ4 = "#868e96"  # AGE-MOEA's estimate
# the ways of panel (b), as AgeMoea2Runs.cs names them, with their colour, marker and legend label
WAYS = (("AGE-MOEA-2 as the paper, PlatEMO's operator", NEWTON, "o", "AGE-MOEA-2 as the paper (PlatEMO's operator)"),
        ("AGE-MOEA-2", "#e8590c", "D", "AGE-MOEA-2 as shipped (pymoo's survival and loop)"),
        ("AgeMoea2Sampler", "#2f9e44", "s", "AgeMoea2Sampler"),
        ("NSGA-III", "#495057", "o", "NSGA-III (NSGAIIISampler)"))
# the paper's Table 2: AGE-MOEA-II's median HV on WFG1-9 with three objectives (AgeMoea2Runs.cs prints them too)
PAPER = (4.6969e-1, 8.8293e-1, 3.3085e-1, 5.1827e-1, 5.0723e-1, 4.9923e-1, 5.3535e-1, 4.8645e-1, 4.8294e-1)


def load_curves(path):
    """Read the estimates along the unit curves.

    Args:
        path: the curves CSV AgeMoea2Geometry.cs wrote (p,angle_degrees,eq4,newton).

    Returns:
        {p: (angles, eq4, newton)} with numpy arrays.

    Raises:
        FileNotFoundError: the CSV is missing (run AgeMoea2Geometry.cs with a path first).
    """
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[float(r["p"])].append((float(r["angle_degrees"]), float(r["eq4"]), float(r["newton"])))
    return {p: tuple(np.array(c) for c in zip(*v)) for p, v in rows.items()}


def load_runs(path):
    """Read every run's hypervolume.

    Args:
        path: the runs CSV AgeMoea2Runs.cs wrote (problem,"way",seed,hv,p).

    Returns:
        {(problem number, way): [hv, ...]}.

    Raises:
        FileNotFoundError: the CSV is missing (run AgeMoea2Runs.cs first).
    """
    hv = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hv[(int(r["problem"][3:]), r["way"])].append(float(r["hv"]))
    return hv


def curves_panel(ax, curves, size, prefix):
    """Draw panel (a): Eq. 4 and Newton-Raphson along the unit curves, with Figure 1's points.

    Args:
        ax: the axis.
        curves: the estimates from load_curves().
        size: the base font size in points.
        prefix: the text before the title, "(a) " in the chart and nothing on the card.
    """
    for p, (angle, eq4, newton) in sorted(curves.items()):
        ax.plot(angle, eq4, color=EQ4, linestyle="--", linewidth=1.0)
        ax.plot(angle, newton, color=NEWTON, linewidth=1.4)
        ax.text(89.5, p, f" p = {p:g}", fontsize=size - 1, va="center", ha="left", color="#212529")
    # Figure 1's points on the circle p = 2: A as drawn, (π - 0.4)/2, B at π/8 and C at π/16
    for name, angle in (("A", math.degrees((math.pi - 0.4) / 2)), ("B", 22.5), ("C", 11.25)):
        eq4 = math.log(2) / (math.log(2) - math.log(math.cos(math.radians(angle)) + math.sin(math.radians(angle))))
        ax.plot([angle, angle], [eq4, 2], color="#adb5bd", linewidth=0.6, linestyle=":")
        ax.plot(angle, eq4, "o", color=EQ4, markersize=3)
        ax.annotate(name, (angle, eq4), textcoords="offset points", xytext=(3, -9), fontsize=size - 1)
    ax.plot([], [], color=NEWTON, linewidth=1.4, label="Newton-Raphson (AGE-MOEA-2)")
    ax.plot([], [], color=EQ4, linestyle="--", linewidth=1.0, label="Eq. 4 (AGE-MOEA)")
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_ylim(0.2, 5)
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("angle of the point on the curve (degrees)", fontsize=size)
    ax.set_ylabel("estimated p", fontsize=size)
    ax.set_title(prefix + "the exponent found at each point of $\\|a\\|_p = 1$", fontsize=size + 1)
    ax.grid(True, linestyle=":", linewidth=0.5)
    ax.tick_params(labelsize=size - 1)
    ax.legend(fontsize=size - 1, frameon=False, loc="lower center")


def hv_panel(ax, hv, size):
    """Draw panel (b): each way's median HV over the paper's AGE-MOEA-II median, WFG1-9.

    Args:
        ax: the axis.
        hv: the hypervolumes from load_runs().
        size: the base font size in points.
    """
    offsets = np.linspace(-0.27, 0.27, len(WAYS))
    for (way, colour, marker, label), dx in zip(WAYS, offsets):
        xs, mids, lows, highs = [], [], [], []
        for problem in range(1, 10):
            q1, q2, q3 = np.percentile(hv[(problem, way)], [25, 50, 75])
            paper = PAPER[problem - 1]
            xs.append(problem + dx)
            mids.append(q2 / paper)
            lows.append((q2 - q1) / paper)
            highs.append((q3 - q2) / paper)
        hollow = way == "NSGA-III"
        ax.errorbar(xs, mids, yerr=[lows, highs], fmt=marker, color=colour, markersize=3.5, elinewidth=0.8,
                    markerfacecolor="none" if hollow else colour, label=label)
    ax.axhline(1.0, color="#212529", linewidth=0.8, linestyle=":", label="the paper's AGE-MOEA-II (Table 2)")
    ax.set_xticks(range(1, 10))
    ax.set_xticklabels([f"WFG{i}" for i in range(1, 10)])
    ax.set_xlim(0.5, 9.5)
    ax.set_ylabel("median HV / the paper's median", fontsize=size)
    ax.set_title("(b) hypervolume on WFG1-9, three objectives", fontsize=size + 1)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5)
    ax.tick_params(labelsize=size - 1)
    ax.legend(fontsize=size - 1.5, frameon=False, loc="lower right")


def chart(curves, hv, dst):
    """Draw the two-panel opening chart.

    Args:
        curves: the estimates from load_curves().
        hv: the hypervolumes from load_runs().
        dst: the PNG to write (1400 x 560 px).
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=200, gridspec_kw={"width_ratios": [1, 1.25]})
    curves_panel(left, curves, 6, "(a) ")
    hv_panel(right, hv, 6)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


def card(curves, dst):
    """Draw the 800 x 450 card still: panel (a).

    Args:
        curves: the estimates from load_curves().
        dst: the PNG to write.
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.25), dpi=200)
    curves_panel(ax, curves, 6, "")
    fig.tight_layout()
    fig.savefig(dst, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join("docs", "website-src", "images", "methods")
    os.makedirs(os.path.join(out, "age-moea-2"), exist_ok=True)
    os.makedirs(os.path.join(out, "cards"), exist_ok=True)
    estimates = load_curves(sys.argv[1])
    chart(estimates, load_runs(sys.argv[2]), os.path.join(out, "age-moea-2", "age-moea-2-geometry-hv.png"))
    card(estimates, os.path.join(out, "cards", "age-moea-2.png"))
    print("->", os.path.join(out, "age-moea-2", "age-moea-2-geometry-hv.png"), "and",
          os.path.join(out, "cards", "age-moea-2.png"))
