"""Offline reproducibility probe for the public sim384 direction design."""

from hashlib import sha256
from importlib import metadata
import json
import os
import platform
import sys

import numpy as np
import scipy

from .benchmark import power, type1
from .continuous import sample
from .continuous._design import seed

TRIALS = 12
SEED = 173
METHOD = "sim384-sign-replay"
# Linux x86-64, Python 3.12, NumPy 2.2.6 with OpenBLAS 0.3.29, SciPy 1.17.1.
EXPECTED = {
    "samples": "6de5497264bdf19b44c4c2c9a560556137114b64ddff54e671210eb4b9ce1d3b",
    "samples_fixed_8": "404b079a26b5a25088582d32271007ed8f24ff86741d044c00c593ef8152fbba",
    "pvalues_1": "cc0c83439e7ce70ac5f8b739ca77ad6cf745fb82d590b97bda8326eaf0a5d0fa",
    "decisions_1": "9b1249c198a989af95fdfcc53a221f92160dcadcb2fc7233f785991b15fee608",
}


def _environment():
    """Collect numeric library metadata without usernames, paths or host names."""

    def package(name):
        """Read an installed version when the distribution is present."""
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    libraries = {}
    for lib in (np, scipy):
        build = lib.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
        libraries[lib.__name__] = {
            k: build.get(k) for k in ("name", "version", "openblas configuration")
        }
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        byteorder=sys.byteorder,
        numpy=np.__version__,
        scipy=scipy.__version__,
        citbench=package("citbench"),
        matplotlib=package("matplotlib"),
        blas=libraries,
        thread_settings={
            k: os.getenv(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS",
            )
        },
    )


def _sign_replay(x, y, z, *, rng):
    """Use the known null residual signs and the four recoverable candidate indices."""
    m = np.tanh(z @ ((-1.0) ** np.arange(z.shape[1])) / np.sqrt(z.shape[1]))
    ranks = 2 * (x - z).argmax(axis=1) - 3
    observed = abs(ranks @ np.where(y > m, 1, -1))
    signs = 2 * rng.integers(2, size=(99, len(y))) - 1
    return (1 + np.count_nonzero(abs(signs @ ranks) >= observed)) / 100


def _digest(*arrays):
    """Hash shape-tagged little-endian arrays in C order."""
    result = sha256()
    for array in arrays:
        data = np.asarray(array, dtype=array.dtype.newbyteorder("<"))
        result.update(f"{data.dtype.str}:{data.shape}:".encode("ascii"))
        result.update(data.tobytes(order="C"))
    return result.hexdigest()


def self_test():
    """Return JSON-ready diagnostics for a small, paired null and alternative run.

    'drift' means only unrounded floating-point bytes differ. 'fail' means a
    rounded sample, p-value, decision or worker check differs. Neither outcome
    identifies a cause. Inspect the environment and stream keys before use.
    """
    arrays = [v for level in (0.0, 0.5) for v in sample("sim384", "direction", level, trial=0)]
    observed = {
        "samples": _digest(*arrays),
        "samples_fixed_8": _digest(*(np.rint(a * 1e8).astype("<i8") for a in arrays)),
    }
    for workers in (1, 2):
        args = dict(methods={METHOD: _sign_replay}, seed=SEED, trials=TRIALS, workers=workers)
        values = np.stack([type1(**args).pvalues, power(eta=0.5, **args).pvalues])
        observed[f"pvalues_{workers}"] = _digest(values)
        observed[f"decisions_{workers}"] = _digest(values <= 0.05)
    checks = {k: observed[k] == v for k, v in EXPECTED.items()}
    for key in ("pvalues", "decisions"):
        checks[key + "_parallel"] = observed[key + "_1"] == observed[key + "_2"]
    status = "pass"
    if not all(checks.values()):
        status = (
            "drift" if {k for k, passed in checks.items() if not passed} == {"samples"} else "fail"
        )
    stream = int.from_bytes(sha256(METHOD.encode()).digest()[:8], "big")
    streams = dict(
        panel="sim384",
        mechanism="direction",
        phase="main",
        levels=[0.0, 0.5],
        n=128,
        alpha=0.05,
        trials=TRIALS,
        sample_trial=0,
        workers=[1, 2],
        generator=type(np.random.default_rng(0).bit_generator).__name__,
        data_keys=[f"cz-pair-v1/sim384/main/{i}" for i in range(TRIALS)],
        data_seeds_hex=[f"{seed('sim384', 'main', i):032x}" for i in range(TRIALS)],
        method=METHOD,
        method_keys=[[SEED, i, str(stream)] for i in range(TRIALS)],
    )
    return dict(
        status=status,
        environment=_environment(),
        streams=streams,
        fingerprints=observed,
        expected=EXPECTED.copy(),
        checks=checks,
    )


if __name__ == "__main__":
    report = self_test()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["status"] == "pass" else 1)
