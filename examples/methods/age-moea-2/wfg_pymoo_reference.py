"""AGE-MOEA-2 method page: pymoo's WFG1-9 on fixed points, the independent check of AgeMoea2Runs.cs's WFG port.

source: https://doi.org/10.1109/TEVC.2005.861417 (Huband, Hingston, Barone and While, "A Review of Multiobjective Test
        Problems and a Scalable Test Problem Toolkit", 2006: the WFG toolkit); pymoo 0.6.1.3 pymoo/problems/many/wfg.py
        (an implementation written apart from PlatEMO's, which AgeMoea2Runs.cs ports)

Writes the decision vectors and pymoo's objective values of WFG1 to WFG9 (three objectives, n = 100 variables, k = 4
position variables: pymoo requires at least 4 for three objectives, while the page's runs use PlatEMO's K = M - 1 = 2)
to a JSON file that ``AgeMoea2Runs.cs --check-wfg`` reads: 200 random points of the box z_i in [0, 2i], then 50 whose
distance variables sit at their optimum, 0.35 of their range. The JSON keys are ``x``, ``wfg1`` to ``wfg9`` and
``random`` (how many of the points are the random ones).

Run:  python -I examples/methods/age-moea-2/wfg_pymoo_reference.py wfg-pymoo.json
"""
import json
import sys

import numpy as np
from pymoo.problems.many.wfg import WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9


def main(path):
    """Evaluate the nine problems on the fixed points and write them with the points to ``path``.

    Args:
        path: The JSON file to write.

    Returns:
        None.

    Raises:
        OSError: When the file cannot be written.
    """
    rng = np.random.RandomState(7)
    n, m, k = 100, 3, 4
    upper = 2.0 * np.arange(1, n + 1)
    random_points = rng.random_sample((200, n)) * upper
    # the same box, but with every distance variable at 0.35 of its range: the true front of WFG1 to WFG7
    near = rng.random_sample((50, n)) * upper
    near[:, k:] = 0.35 * upper[k:]
    x = np.vstack([random_points, near])
    out = dict(x=x.tolist(), random=len(random_points))
    for i, cls in enumerate([WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9], start=1):
        problem = cls(n_var=n, n_obj=m, k=k, l=n - k)
        out[f"wfg{i}"] = problem.evaluate(x).tolist()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1])
