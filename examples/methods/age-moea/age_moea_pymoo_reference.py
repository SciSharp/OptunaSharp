"""AGE-MOEA method page: the pymoo side of AgeMoeaPymooCheck.cs.

source: https://doi.org/10.1145/3321707.3321839 (Panichella, GECCO 2019: Algorithms 1-2)
        https://github.com/anyoptimization/pymoo (pymoo 0.6.1.3, pymoo/algorithms/moo/age.py: AGEMOEA, the code
        OptunaSharp's AgeMoeaSurvival ports)
        https://scisharp.github.io/OptunaSharp/docs/methods/age-moea.html (the page)

Runs pymoo's own AGEMOEA with its default operators on the box problem of OptunaSharp's AGE-MOEA-2 parity suite
(test/OptunaSharp.Tests.Interop/AgeMoea2ParityTests.cs: the objectives sum(x^2), sum((x - 1)^2) and sum((x - 0.5)^2))
and writes every generation's objective values to a JSON file. Python's float repr round-trips, so the C# side can
compare the numbers bit for bit. Needs pymoo 0.6.1.3 and numba.

  Run:  python -I examples/methods/age-moea/age_moea_pymoo_reference.py age-moea-pymoo.json
"""

import json
import sys

import numpy as np
from pymoo.algorithms.moo.age import AGEMOEA
from pymoo.core.problem import Problem


class Box(Problem):
    """The parity suite's box problem: two or three quadratic objectives on the unit box."""

    def __init__(self, n_var, n_obj):
        """Declare the box.

        Args:
            n_var: the number of decision variables, each in [0, 1].
            n_obj: 2 or 3, how many of the three objectives to use.
        """
        super().__init__(n_var=n_var, n_obj=n_obj, xl=np.zeros(n_var), xu=np.ones(n_var))

    def _evaluate(self, X, out, *args, **kwargs):
        """Evaluate a batch: numpy's own row sums, which the C# side reproduces with its pairwise sum.

        Args:
            X: the decision vectors, one row per individual.
            out: pymoo's output dictionary; receives "F", one row of objectives per individual.
            *args: unused, part of pymoo's signature.
            **kwargs: unused, part of pymoo's signature.
        """
        cols = [np.sum(X ** 2, axis=1), np.sum((X - 1.0) ** 2, axis=1), np.sum((X - 0.5) ** 2, axis=1)]
        out["F"] = np.column_stack(cols[:self.n_obj])


def main():
    """Run the three configurations and write their generations to the path given on the command line."""
    runs = []
    # seed, variables, objectives, population, generations
    for seed, n_var, n_obj, pop_size, n_gen in [(0, 6, 2, 20, 30), (1, 6, 3, 24, 30), (2, 10, 3, 40, 40)]:
        algorithm = AGEMOEA(pop_size=pop_size)
        algorithm.setup(Box(n_var, n_obj), termination=("n_gen", n_gen), seed=seed, verbose=False)
        generations = []
        while algorithm.has_next():
            algorithm.next()
            generations.append(algorithm.pop.get("F").tolist())
        runs.append(dict(seed=seed, n_var=n_var, n_obj=n_obj, pop_size=pop_size, n_gen=n_gen, F=generations))
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        json.dump(runs, out, allow_nan=False)


if __name__ == "__main__":
    main()
