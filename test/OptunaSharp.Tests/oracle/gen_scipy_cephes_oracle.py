"""Record SciPy's ndtr, chi2.ppf(df=1), gammaincinv, gammainc and gammaincc over a fixed input set, as bit patterns.

OptunaSharp.Internal.ScipyCephes ports SciPy 1.18.1's xsf cephes code line for line (cmaes' CMAwM margin correction
calls scipy.stats.norm.cdf and scipy.stats.chi2.ppf(df=1)); Internal/ScipyCephesOracleTests replays this corpus with
no Python at test time, bit for bit. The inputs are drawn so every branch the port covers runs: ndtr's erf, erfc and
underflow ranges; gammaincinv's DiDonato-Morris first guesses (a from 1e-6 to 0.9) and both tails (p above 0.9 goes
through gammainccinv); gammainc / gammaincc's series, continued fraction and complement paths.

The corpus is a win-amd64 pin. SciPy's cephes code calls the platform's exp / log / pow (the UCRT on Windows, glibc on
Linux), which .NET's Math also calls, so a replay matches on the platform that recorded it; the bits of another
platform's libm may differ in the last place.

Run on Windows in the repo's main Python env (SciPy 1.18.1):
    python test/OptunaSharp.Tests/oracle/gen_scipy_cephes_oracle.py
"""
import json
import os
import platform
import random
import struct

import numpy as np
import scipy
import scipy.special as sc
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scipy_cephes.json")


def bits(x):
    """Encode a float64 as its IEEE-754 bit pattern, so the C# replay reads back the exact value (NaN payloads and
    the sign of zero included), which a decimal repr would not guarantee across formatters.

    Args:
        x: The value to encode; a Python float or a NumPy float64 scalar.

    Returns:
        The big-endian bit pattern as 16 lowercase hex digits (``"3ff0000000000000"`` for ``1.0``).
    """
    return struct.pack(">d", float(x)).hex()


def ndtr_inputs(rng):
    """Arguments for ndtr: the erf range (|x| < sqrt 2), erfc's two rational ranges, the underflow tail, specials.

    Args:
        rng: The seeded generator.

    Returns:
        The arguments.
    """
    xs = [0.0, -0.0, 1e-300, -1e-300, 1.4142135623730951, -1.4142135623730951, 11.313708498984761, -11.313708498984761,
          37.5, -37.5, 38.6, -38.6, 40.0, -40.0, float("inf"), float("-inf"), float("nan")]
    for i in range(1500):
        k = i % 5
        if k == 0:
            xs.append(rng.uniform(-1.5, 1.5))
        elif k == 1:
            xs.append(rng.uniform(-12.0, 12.0))
        elif k == 2:
            xs.append(rng.uniform(-40.0, 40.0))
        elif k == 3:
            xs.append(rng.choice((-1.0, 1.0)) * 10 ** rng.uniform(-300, 1.7))
        else:
            xs.append(rng.gauss(0.0, 3.0))
    return xs


def chi2_inputs(rng):
    """Probabilities for chi2.ppf(df=1): both tails at every scale, around gammaincinv's 0.9 switch, specials.

    Args:
        rng: The seeded generator.

    Returns:
        The probabilities.
    """
    qs = [0.0, 1.0, -0.1, 1.1, float("nan"), 5e-324, 1e-300, 0.5, 0.9, np.nextafter(0.9, 1.0), np.nextafter(0.9, 0.0),
          1.0 - 2.0 ** -53, 1.0 - 2.0 ** -52, 0.2539, 0.3385, 0.746, 0.66]
    for i in range(1500):
        k = i % 4
        if k == 0:
            qs.append(rng.random())
        elif k == 1:
            qs.append(1.0 - 10 ** rng.uniform(-16, 0))
        elif k == 2:
            qs.append(10 ** rng.uniform(-300, 0))
        else:
            qs.append(rng.uniform(0.85, 0.95))
    return qs


def main():
    """Write the corpus.

    Raises:
        SystemExit: The SciPy is not the 1.18.1 the port reproduces, or the machine is not win-amd64.
    """
    if scipy.__version__ != "1.18.1":
        raise SystemExit(f"the port reproduces SciPy 1.18.1's xsf; this is {scipy.__version__}")
    if platform.system() != "Windows" or platform.machine() not in ("AMD64", "x86_64"):
        raise SystemExit("the corpus is a win-amd64 pin (the cephes code calls the platform libm)")
    rng = random.Random(20261125)
    xs = ndtr_inputs(rng)
    qs = chi2_inputs(rng)
    corpus = {
        "meta": {"scipy": scipy.__version__, "numpy": np.__version__, "platform": platform.platform(),
                 "xsf": "f7b85f505a94fd398024478d2e747b01dd2d7a6d"},
        "ndtr": [[bits(x), bits(sc.ndtr(x))] for x in xs],
        "chi2_ppf_df1": [[bits(q), bits(stats.chi2.ppf(q, df=1))] for q in qs],
        "gammaincinv": [],
        "gammainc": [],
        "gammaincc": [],
    }
    for a in (1e-6, 0.05, 0.2, 0.5, 0.9):
        for i in range(300):
            k = i % 3
            p = rng.random() if k == 0 else (10 ** rng.uniform(-300, 0) if k == 1 else 1.0 - 10 ** rng.uniform(-16, 0))
            corpus["gammaincinv"].append([bits(a), bits(p), bits(sc.gammaincinv(a, p))])
    for a in (0.2, 0.5, 0.9):
        for i in range(200):
            k = i % 4
            # Around x = a (the Lanczos window of igam_fac), below 0.5, between 0.5 and 1.1, and above 1.1.
            x = (a * rng.uniform(0.6, 1.4), rng.uniform(1e-6, 0.5), rng.uniform(0.5, 1.1), rng.uniform(1.1, 60.0))[k]
            corpus["gammainc"].append([bits(a), bits(x), bits(sc.gammainc(a, x))])
            corpus["gammaincc"].append([bits(a), bits(x), bits(sc.gammaincc(a, x))])
    with open(OUT, "w", encoding="utf-8", newline="\n") as out:
        json.dump(corpus, out, separators=(",", ":"))
        out.write("\n")
    print(f"wrote {OUT}: {len(corpus['ndtr'])} ndtr, {len(corpus['chi2_ppf_df1'])} chi2.ppf, "
          f"{len(corpus['gammaincinv'])} gammaincinv, {len(corpus['gammainc'])} gammainc / gammaincc each")


if __name__ == "__main__":
    main()
