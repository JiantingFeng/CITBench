"""Extract only binary decisions and design metadata from a trusted thesis checkout."""

import csv
import os
from pathlib import Path
import sys

import numpy as np


def pack(repo, output):
    """Recheck the trusted source archive before exporting its binary decisions."""
    study = repo / "experiments/citdata_thesis/more_ci_20261226"
    os.chdir(study)
    sys.path.insert(0, str(study))
    sys.argv = ["unify.py", "../highz_20261226", "--check"]
    import unify

    unify.main()
    methods, events, dims, keys = unify.pool()
    array = np.stack([[events[k, m] for m in methods] for k in keys])
    if array.shape != (12, 55, 1000, 4) or not np.isin(array, [0, 1]).all():
        raise ValueError("Unexpected trial structure")
    with (study / "unified/type_i_power.csv").open() as f:
        for row in csv.DictReader(f):
            counts = events[row["key"], row["method"]].sum(axis=0)
            for term, count in zip(unify.TERMS, counts, strict=True):
                if int(row[term + "_count"]) != count:
                    raise ValueError(row)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            decisions=np.packbits(array, axis=2),
            keys=keys,
            dims=[dims[k] for k in keys],
            methods=list(methods),
            labels=list(methods.values()),
            pairs=unify.COMPARE,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    pack(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
