"""Generate the CatCMAwM oracle: cmaes 0.13.1's CatCMAwM runs and pickles, and the reference sampler's trials.

OptunaSharp's CmaEsSampler learns categorical parameters with CatCMA with margin (Hamano et al. 2025, cmaes
0.13.1's `CatCMAwM`) unless `learnCategoricals: false` keeps Optuna's own behavior (every categorical drawn by the
independent sampler). This script records what the C# port must reproduce bit for bit, so the unit tests need no
Python (Samplers/CatCmaWmOracleTests, Samplers/CmaEsSamplerCategoricalTests):

- `optimizer_cases`: CatCMAwM runs driven exactly as the reference sampler drives it. Every ask restores the last
  stored pickle (or builds a fresh optimizer with a newly drawn seed while none is stored), a complete generation
  is told and pickled, the optimizer's generator is reseeded, and one solution is asked. Each case records the
  seeds, every asked solution (`v_raw`, `x`, `z` and the one-hot `c`), the value told for it, the SHA-256 of every
  stored pickle (the full hex for the first two), a digest of the state after every tell, and the pickle of an
  untold optimizer. Three cases hold the shapes where numpy sums pairwise and an in-order port parts once mu
  reaches 8 (one numeric coordinate at populations 32 and 24; integer grids around 0 at population 40).
- `sampler_cases`: OptunaHub's `samplers/catcmawm` CatCmawmSampler at registry commit 403c2a27 (vendored beside
  this script as optunahub_catcmawm_403c2a27.py; the registry pinned at refs/optunahub-registry predates its
  key-mapping fix) on in-memory studies: every trial's parameters and value, and the SHA-256 of every optimizer
  state it stored (CmaEsSampler must store the same bytes).
- `optuna_cases`: Optuna's own CmaEsSampler on the same categorical spaces, every trial's parameters and value:
  what CmaEsSampler reproduces with `learnCategoricals: false`.

Doubles are written with Python's repr, which .NET's double.Parse reads back to the same bits. Objectives multiply
instead of raising to powers so the C# tests compute the same bits from the same parameters.

Every optimizer this script builds has its `_funhist_values` zeroed: cmaes allocates it with `np.empty`, so an
untouched entry holds whatever memory held and would make the recorded pickles irreproducible. OptunaSharp starts
those entries at zero; nothing but `should_stop` (which the sampler never calls) reads them.

Run on Windows x64 with SciPy 1.18.1, the release OptunaSharp.Internal.ScipyCephes ports (the margin correction's
normal CDF and chi-squared quantile come from it; SciPy 1.16.3 moved three cases by 1-2 ULP), cmaes 0.13.1,
optuna 5.0.0 and NumPy 2.5.4; the script refuses other SciPy and cmaes versions. NumPy 2.5.4 is the NumPy whose
wheel bundles the OpenBLAS NumSharp 0.81.0 ships (scipy-openblas 0.3.34), so CatCMAwM's eigendecompositions match
the C# port's bit for bit; the first recording, under NumPy 2.4.4's OpenBLAS 0.3.31, left 8 of the oracle tests 1-8
ULP off once OptunaSharp moved to NumSharp 0.81.0 (re-recorded 2026-12-16). On the owner's machine the PATH python
(the interop suite's) has SciPy 1.16.3 and NumPy 2.4.2, so use an environment of its own, for example a venv with
`pip install numpy==2.5.4 scipy==1.18.1 cmaes==0.13.1` and the vendored optuna (`pip install -e refs/optuna`):
    <venv>/Scripts/python.exe test/OptunaSharp.Tests/oracle/gen_catcmawm_oracle.py
"""
import hashlib
import importlib.util
import json
import os
import pickle
import platform
import sys

import cmaes
import numpy as np
import optuna
import scipy

optuna.logging.set_verbosity(optuna.logging.CRITICAL)

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_reference_sampler():
    """Import the vendored OptunaHub CatCmawmSampler (registry commit 403c2a27).

    Returns:
        The module holding `CatCmawmSampler`.
    """
    spec = importlib.util.spec_from_file_location(
        "optunahub_catcmawm_403c2a27", os.path.join(_HERE, "optunahub_catcmawm_403c2a27.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def floats(values):
    """A numpy vector (or None) as a list of Python floats for JSON (repr round-trips every double).

    Args:
        values: A float array, or None.

    Returns:
        The list, or None.
    """
    return None if values is None else [float(v) for v in np.asarray(values, dtype=float).ravel()]


def one_hot(c):
    """A CatCMAwM one-hot categorical sample as rows of 0/1 (padding columns included).

    Args:
        c: The boolean (n_categorical, k_max) array, or None.

    Returns:
        The rows, or None.
    """
    return None if c is None else [[int(b) for b in row] for row in c]


def digest(opt):
    """The state a tell moves, for localizing a mismatch (the pickle hash is the real check).

    Args:
        opt: A told CatCMAwM.

    Returns:
        Attribute name -> value (floats, lists of floats or ints), for the attributes this optimizer has.
    """
    out = {"g": int(opt._g)}
    for key in ("_mean", "_p_sigma", "_pc", "_A", "_pmut", "_s", "_D"):
        if hasattr(opt, key) and getattr(opt, key) is not None:
            out[key] = floats(getattr(opt, key))
    for key in ("_C", "_q", "_B"):
        if hasattr(opt, key) and getattr(opt, key) is not None:
            out[key] = floats(getattr(opt, key))
    for key in ("_sigma", "_Delta", "_gamma", "_delta", "_eps"):
        if hasattr(opt, key):
            out[key] = float(getattr(opt, key))
    if hasattr(opt, "_int_succ"):
        out["_int_succ"] = [int(b) for b in opt._int_succ]
    if hasattr(opt, "_iqhist_values"):
        out["_iqhist_values"] = [float(v) for v in opt._iqhist_values]
    return out


def new_optimizer(seed, args):
    """A CatCMAwM as the reference sampler builds it, with its `np.empty` function history zeroed.

    Args:
        seed: The generator's seed.
        args: CatCMAwM's keyword arguments (spaces and population size).

    Returns:
        The optimizer; its `_funhist_values` (present when it has a Gaussian part) all zero, as OptunaSharp's.
    """
    opt = cmaes.CatCMAwM(seed=seed, **args)
    if hasattr(opt, "_funhist_values"):
        # In place: the array object (and so its dtype object in the pickle) stays the one __init__ made.
        opt._funhist_values[:] = 0.0
    return opt


def case_value(sol):
    """The value the optimizer cases tell: a bowl on the numbers plus a penalty off each categorical's first choice.

    Args:
        sol: A CatCMAwM.Solution.

    Returns:
        The value, as a Python float.
    """
    v = 0.0
    if sol.x is not None:
        for xi in sol.x:
            d = float(xi) - 0.5
            v = v + d * d
    if sol.z is not None:
        for zi in sol.z:
            d = float(zi) - 1.0
            v = v + d * d
    if sol.c is not None:
        for row in sol.c:
            v = v + (0.0 if bool(row[0]) else 3.0)
    return v


def run_optimizer_case(name, args, base_seed, generations):
    """Drive one CatCMAwM run the way the reference sampler does, recording everything the C# replay checks.

    Args:
        name: The case's name.
        args: CatCMAwM's keyword arguments (spaces and population size).
        base_seed: The seed of the generator standing in for the sampler's `_cma_rng` (init and per-ask seeds).
        generations: How many tells to record.

    Returns:
        The case as a JSON-ready dict.
    """
    rng = np.random.RandomState(base_seed)
    stored = None
    solutions = []            # (generation the solution was asked in, Solution, value)
    trials, tells = [], []
    trial = 0
    fresh = new_optimizer(1, args)
    while len(tells) < generations:
        init_seed = None
        if stored is not None:
            opt = pickle.loads(stored)
        else:
            # The sampler builds a new optimizer, drawing its seed, on every ask until the first tell stores one.
            init_seed = int(rng.randint(1, 2**31 - 2))
            opt = new_optimizer(init_seed, args)
        current = [(s, v) for (g, s, v) in solutions if g == opt.generation]
        if len(current) >= opt.population_size:
            opt.tell(list(current[: opt.population_size]))
            stored = pickle.dumps(opt)
            entry = {"trial": trial, "sha256": hashlib.sha256(stored).hexdigest(), "state": digest(opt)}
            if len(tells) < 2:
                entry["pickle"] = stored.hex()
            tells.append(entry)
        trial_seed = int(rng.randint(1, 2**16)) + trial
        opt._rng.seed(trial_seed)
        sol = opt.ask()
        value = case_value(sol)
        solutions.append((opt.generation, sol, value))
        trials.append({"init_seed": init_seed, "trial_seed": trial_seed, "generation": int(opt.generation),
                       "v_raw": floats(sol._v_raw), "x": floats(sol.x), "z": floats(sol.z), "c": one_hot(sol.c),
                       "value": value})
        trial += 1
    return {"name": name, "args": args, "base_seed": base_seed, "population_size": int(opt.population_size),
            "fresh_pickle": pickle.dumps(fresh).hex(), "fresh_seed": 1, "trials": trials, "tells": tells}


OPTIMIZER_CASES = [
    ("mixed", {"x_space": [[-2.0, 2.0], [-1.0, 3.0]], "z_space": [[0.0, 1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]],
               "c_space": [3, 2]}, 21, 7),
    ("integer_categorical", {"z_space": [[0.0, 1.0, 2.0, 3.0, 4.0], [0.01, 0.1, 1.0, 10.0], [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]],
                             "c_space": [2, 2, 3]}, 22, 8),
    ("continuous_categorical", {"x_space": [[-3.0, 3.0], [0.0, 5.0], [-1.0, 1.0]], "c_space": [4]}, 23, 7),
    ("categorical_only", {"c_space": [3, 4, 2]}, 24, 8),
    ("integer_only", {"z_space": [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0, 2.0, 3.0]]}, 25, 6),
    ("popsize_given", {"x_space": [[-2.0, 2.0]], "z_space": [[0.0, 1.0, 2.0, 3.0]], "c_space": [5],
                       "population_size": 9}, 26, 6),
    # The shapes where numpy sums pairwise, which only populations of 16 and more (mu >= 8) tell from an in-order
    # sum (found by TraderLab's assembly port, 2026-12-01):
    # - N_mi = 1 makes y_w's (1, mu) product and rank_mu's (popsize, 1, 1) stack contiguous along the population;
    # - the integer centering's bias sums a fancy-indexed (F-ordered) copy column by column, pairwise for any N_in.
    #   Its terms are int - v for the mutated rows only. They are multiples of v's ulp, so on a grid far from 0
    #   (0..1000) a sum of a few is exact in any order. Grids around 0 mix binades, and this seed's bias parts from
    #   an in-order sum at tell 6 (a scan of 12 runs found it).
    ("one_float_popsize_32", {"x_space": [[-3.0, 3.0]], "c_space": [3, 2], "population_size": 32}, 27, 10),
    ("one_integer_popsize_24", {"z_space": [[float(v) for v in range(-10, 11)]], "c_space": [3],
                                "population_size": 24}, 28, 10),
    ("integers_around_zero_popsize_40", {"x_space": [[-3.0, 3.0]],
                                         "z_space": [[float(v) for v in range(-60, 61)],
                                                     [float(v) for v in range(-30, 31)]],
                                         "population_size": 40}, 34, 10),
]


def mixed_objective(t):
    """Every kind of distribution CmaEsSampler hands CatCMAwM (the reference sampler's mapping of each).

    Args:
        t: The running trial.

    Returns:
        A bowl over the numbers plus penalties off one choice per categorical.
    """
    x = t.suggest_float("x", -5.0, 5.0)
    lx = t.suggest_float("lx", 1e-3, 10.0, log=True)
    i = t.suggest_int("i", -3, 3)
    j = t.suggest_int("j", 0, 10, step=2)
    li = t.suggest_int("li", 1, 64, log=True)
    y = t.suggest_float("y", 0.0, 1.0, step=0.25)
    c = t.suggest_categorical("c", ["a", "b", "c"])
    d = t.suggest_categorical("d", [1, 2, 3, 4])
    v = (x - 1.0) * (x - 1.0) + (lx - 1.0) * (lx - 1.0) + (i - 1.0) * (i - 1.0) + (j - 4.0) * (j - 4.0) / 4.0
    v = v + (li - 8.0) * (li - 8.0) / 16.0 + (y - 0.5) * (y - 0.5)
    return v + (0.0 if c == "b" else 3.0) + (0.0 if d == 3 else 2.0)


def kernel_objective(t):
    """Grids and categoricals only, as a kernel study's space (no continuous parameter).

    Args:
        t: The running trial.

    Returns:
        A bowl over the grids plus penalties off one choice per categorical.
    """
    a = t.suggest_int("a", 0, 9)
    b = t.suggest_int("b", 0, 9)
    e = t.suggest_int("e", 2, 20, step=3)
    c1 = t.suggest_categorical("c1", ["x", "y"])
    c2 = t.suggest_categorical("c2", [10, 20, 30])
    c3 = t.suggest_categorical("c3", [True, False])
    v = (a - 7.0) * (a - 7.0) + (b - 2.0) * (b - 2.0) + (e - 11.0) * (e - 11.0) / 9.0
    return v + (0.0 if c1 == "y" else 4.0) + (0.0 if c2 == 20 else 2.0) + (0.0 if c3 is False else 1.0)


def two_cats_objective(t):
    """Two categoricals and nothing else: CatCMAwM with no Gaussian part.

    Args:
        t: The running trial.

    Returns:
        A table of the two choices.
    """
    c1 = t.suggest_categorical("c1", ["a", "b", "c", "d"])
    c2 = t.suggest_categorical("c2", ["p", "q", "r"])
    return (0.0 if c1 == "c" else 5.0) + (0.0 if c2 == "p" else 1.0) + (1.5 if c1 == "a" and c2 == "r" else 0.0)


def float_cat_objective(t):
    """Two continuous floats and one categorical: the continuous penalty path.

    Args:
        t: The running trial.

    Returns:
        A bowl whose center moves with the categorical.
    """
    x = t.suggest_float("x", -3.0, 3.0)
    y = t.suggest_float("y", -3.0, 3.0)
    c = t.suggest_categorical("c", ["left", "mid", "right"])
    cx = -2.0 if c == "left" else (0.0 if c == "mid" else 2.0)
    return (x - cx) * (x - cx) + (y + 1.0) * (y + 1.0) + (0.0 if c == "right" else 0.5)


def single_cat_objective(t):
    """One categorical alone: the reference sampler leaves a one-parameter space to the independent sampler.

    Args:
        t: The running trial.

    Returns:
        A value by choice.
    """
    c = t.suggest_categorical("c", ["a", "b", "c"])
    return 0.0 if c == "b" else 1.0


def numeric_objective(t):
    """A numeric-only space: CmaEsSampler samples it with CatCMA under ``catCmaEverySpace`` (TraderLab's hybrid).

    Args:
        t: The running trial.

    Returns:
        A bowl over a float, a log float, an int and a stepped float.
    """
    x = t.suggest_float("x", -3.0, 3.0)
    lx = t.suggest_float("lx", 0.01, 100.0, log=True)
    n = t.suggest_int("n", 0, 20)
    s = t.suggest_float("s", -1.0, 1.0, step=0.1)
    return (x - 0.5) * (x - 0.5) + (lx - 2.0) * (lx - 2.0) / 10.0 + (n - 13.0) * (n - 13.0) / 4.0 + (s - 0.3) * (s - 0.3)


def neg_float_cat_objective(t):
    """`float_cat_objective` negated, for a study that maximizes (the sampler tells CatCMAwM the negated value).

    Args:
        t: The running trial.

    Returns:
        Minus the float_cat value.
    """
    return -float_cat_objective(t)


# (objective name, objective, seed, trials, direction): the C# tests define each objective by its name.
SAMPLER_CASES = [
    ("mixed", mixed_objective, 0, 100, "minimize"),
    ("mixed", mixed_objective, 7, 100, "minimize"),
    ("kernel", kernel_objective, 0, 90, "minimize"),
    ("kernel", kernel_objective, 7, 90, "minimize"),
    ("two_cats", two_cats_objective, 0, 60, "minimize"),
    ("float_cat", float_cat_objective, 3, 70, "minimize"),
    ("neg_float_cat", neg_float_cat_objective, 11, 60, "maximize"),
    ("single_cat", single_cat_objective, 5, 20, "minimize"),
    ("numeric", numeric_objective, 4, 90, "minimize"),
]

# Optuna's own CmaEsSampler on categorical spaces: what OptunaSharp's `learnCategoricals: false` must reproduce.
# (objective name, objective, seed, trials, with_margin)
OPTUNA_CASES = [
    ("mixed", mixed_objective, 0, 60, False),
    ("kernel", kernel_objective, 7, 60, True),
]


def json_value(v):
    """A trial parameter as JSON keeps it (str, int, float, bool or None).

    Args:
        v: The parameter.

    Returns:
        The same value as a plain Python object.

    Raises:
        TypeError: A parameter of another type (the objectives above suggest none).
    """
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    raise TypeError(f"unexpected parameter {v!r}")


def stored_state_hashes(study, prefix):
    """The SHA-256 of every optimizer state the study's trials store, by trial number.

    Args:
        study: A finished study.
        prefix: The state chunks' key prefix (the reference sampler's `cma:optimizer`).

    Returns:
        A list of {"trial", "sha256"} for the trials holding a state, in trial order.
    """
    out = []
    for t in study.trials:
        chunks = {k: v for k, v in t.system_attrs.items() if k.startswith(prefix + ":")}
        if chunks:
            text = "".join(chunks[f"{prefix}:{i}"] for i in range(len(chunks)))
            out.append({"trial": t.number, "sha256": hashlib.sha256(bytes.fromhex(text)).hexdigest()})
    return out


def trial_records(study):
    """Every trial's parameters and value, JSON-ready.

    Args:
        study: A finished study.

    Returns:
        One {"params", "value"} per trial, in trial order.
    """
    return [{"params": {k: json_value(v) for k, v in t.params.items()}, "value": float(t.value)}
            for t in study.trials]


def run_sampler_case(module, name, objective, seed, n_trials, direction):
    """Optimize one objective with the reference CatCmawmSampler and record every trial and every stored state.

    The reference builds its optimizers inside the sampler, so `cmaes.CatCMAwM.__init__` is wrapped for the run to zero
    the `np.empty` function history as `new_optimizer` does; the class itself (and so the pickle's class reference) is
    unchanged, and nothing the sampler computes reads those entries.

    Args:
        module: The vendored OptunaHub module.
        name: The objective's name (the C# tests define the same objective by it).
        objective: The objective.
        seed: The sampler's seed.
        n_trials: The trial count.
        direction: "minimize" or "maximize".

    Returns:
        The case as a JSON-ready dict.
    """
    original_init = cmaes.CatCMAwM.__init__

    def zeroing_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if hasattr(self, "_funhist_values"):
            self._funhist_values[:] = 0.0

    cmaes.CatCMAwM.__init__ = zeroing_init
    try:
        study = optuna.create_study(sampler=module.CatCmawmSampler(seed=seed), direction=direction)
        study.optimize(objective, n_trials=n_trials)
    finally:
        cmaes.CatCMAwM.__init__ = original_init
    return {"objective": name, "seed": seed, "n_trials": n_trials, "direction": direction,
            "trials": trial_records(study), "states": stored_state_hashes(study, "cma:optimizer")}


def run_optuna_case(name, objective, seed, n_trials, with_margin):
    """Optimize one objective with Optuna's own CmaEsSampler (categorical parameters drawn independently).

    Args:
        name: The objective's name.
        objective: The objective.
        seed: The sampler's seed.
        n_trials: The trial count.
        with_margin: Optuna's `with_margin` argument.

    Returns:
        The case as a JSON-ready dict.
    """
    study = optuna.create_study(sampler=optuna.samplers.CmaEsSampler(seed=seed, with_margin=with_margin))
    study.optimize(objective, n_trials=n_trials)
    return {"objective": name, "seed": seed, "n_trials": n_trials, "with_margin": with_margin,
            "trials": trial_records(study)}


def main():
    """Write catcmawm_oracle.json beside this script.

    Raises:
        SystemExit: SciPy is not 1.18.1 or cmaes not 0.13.1 (the releases the C# port reproduces bit for bit).
    """
    # A different SciPy changes the margin correction's last bits, a different cmaes the algorithm or its pickle; an
    # oracle from either would fail the C# tests for reasons that are not bugs.
    if scipy.__version__ != "1.18.1":
        raise SystemExit(f"OptunaSharp ports SciPy 1.18.1's cephes; this is SciPy {scipy.__version__}")
    if cmaes.__version__ != "0.13.1":
        raise SystemExit(f"OptunaSharp ports cmaes 0.13.1's CatCMAwM; this is cmaes {cmaes.__version__}")
    module = load_reference_sampler()
    oracle = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "cmaes": cmaes.__version__, "optuna": optuna.__version__,
                     "reference_sampler": "optunahub-registry 403c2a27 samplers/catcmawm"},
        "optimizer_cases": [run_optimizer_case(*c) for c in OPTIMIZER_CASES],
        "sampler_cases": [run_sampler_case(module, *c) for c in SAMPLER_CASES],
        "optuna_cases": [run_optuna_case(*c) for c in OPTUNA_CASES],
    }
    path = os.path.join(_HERE, "catcmawm_oracle.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(oracle, fh, separators=(",", ":"))
        fh.write("\n")
    print(f"wrote {path}: {len(oracle['optimizer_cases'])} optimizer cases, "
          f"{len(oracle['sampler_cases'])} sampler cases, {len(oracle['optuna_cases'])} Optuna cases "
          f"({os.path.getsize(path):,} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
