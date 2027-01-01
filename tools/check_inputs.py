"""Exercise each frozen design supplied by the caller without exporting private inputs."""

from pathlib import Path
import sys

import numpy as np

from citbench import compare, dummy
from citbench.examples import ridge_gcm


def signed_check(x, y, z):
    """Check the public array contract on the way to the example test."""
    if x.shape != z.shape or len(z) != 128 or not np.isin(2 * y - 1, [-1, 1]).all():
        raise ValueError("Unexpected vector shape or unsigned binary contrast")
    return ridge_gcm(x, y, z)


def main(directory):
    """Check all trial IDs and both controls across the four paired strengths."""
    files = sorted(Path(directory).glob("*.npz"))
    if not files:
        raise FileNotFoundError("Supply a directory with pinned binary inputs")
    for path in files:
        methods = {"ridge_gcm": signed_check, "dummy": dummy}
        for level in (0, 0.25, 0.5, 1):
            result = compare(
                methods, panel=path.stem, eta=level, input_path=path, trials=1000, workers=2
            )
            if result.decisions.shape != (1000, 57) or len(result.differences("ridge_gcm")) != 56:
                raise ValueError(f"Incomplete comparison for {path.stem}")
            if level == 0:
                paired = result.evaluation.pvalues[:, 1]
            else:
                np.testing.assert_array_equal(result.evaluation.pvalues[:, 1], paired)
        print("PASS", path.stem, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
