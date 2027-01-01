"""Paired continuous-Z experiments from the thesis (continuous_z_v1)."""

import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from .._trials import batches
from ._design import K, LEVELS, MECH, N, TESTS, one
from ._summary import summarize
from ._views import PINS, certify, load, sha

PANELS = ("sim384", "arxiv", "sim1024", "coco")
REPETITIONS = {"demo": 4, "pilot": 50, "main": 1000}


def _protocol(panel, phase):
    """Validate the panel and phase and return the fixed experimental design."""
    if not __debug__:
        raise RuntimeError("CITBench continuous checks require assertions. Disable Python -O.")
    if panel not in PANELS or phase not in REPETITIONS:
        raise ValueError(f"Choose panel from {PANELS} and phase from {tuple(REPETITIONS)}.")
    return dict(
        panel=panel,
        phase=phase,
        n=N,
        B=K - 1,
        repetitions=REPETITIONS[phase],
        levels=list(LEVELS),
        mechanisms=list(MECH),
        statistics=list(TESTS),
        alpha=0.05,
        input=list(PINS[panel]) if panel in PINS else None,
        seed_scheme="cz-pair-v1/PCG64",
    )


def _csv(rows):
    """Serialize an ordered table with the original CSV dialect and field order."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def sample(panel, mechanism, level, *, trial=0, phase="main", input_path=None):
    """Generate one (X, Y, Z) for an external CI test, reusing the trial key.

    X and Z are (128, p), Y is (128,). Reuse trial and phase to pair levels.
    The real panels require the same frozen input as run(). No test is run.
    """
    design = _protocol(panel, phase)
    if mechanism not in MECH or level not in LEVELS:
        raise ValueError(f"Choose mechanism from {MECH} and level from {LEVELS}.")
    if not isinstance(trial, int) or not 0 <= trial < design["repetitions"]:
        raise ValueError("trial must be a zero-based index within the phase.")
    if (input_path is not None) != (panel in PINS):
        raise ValueError("Supply input_path only for arxiv and coco, where it is required.")
    archive = load(panel, input_path) if panel in PINS else None
    return one(panel, phase, trial, archive, sample_cell=(mechanism, level))


def run(panel, out, *, phase="main", input_path=None, workers=1, progress=None):
    """Write a fresh out/results/phase/panel and return its three summary tables.

    The main and pilot streams match the frozen trial keys. Demo uses independent
    keys for a quick pipeline check. Real panels require the exact prepared NPZ.
    Set workers above one to run trials in parallel within each 50-trial block.
    Progress counts complete paired trials. Use progress=False for silent runs.
    Trial order and random streams are fixed. Use single-threaded BLAS when
    running multiple workers to avoid oversubscribing the CPU.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    design = _protocol(panel, phase)
    if (input_path is not None) != (panel in PINS):
        raise ValueError("Supply input_path only for arxiv and coco, where it is required.")
    dest = Path(out) / "results" / phase / panel
    dest.mkdir(parents=True, exist_ok=False)
    archive = None
    if panel in PINS:
        design["geometry"] = certify(panel, input_path)
        archive = load(panel, input_path)
    sources = sorted(Path(__file__).parent.glob("*.py"))
    sources.extend(
        Path(__file__).parents[1] / name
        for name in ("statistics.py", "calibration.py", "_trials.py")
    )
    design.update(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        package_files={p.name: sha(p) for p in sources},
    )
    (dest / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    n = design["repetitions"]

    def trial(index):
        """Apply the same floating-point safeguards in every worker thread."""
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            return one(panel, phase, index, archive)

    for start, rows in batches(trial, n, workers, progress, f"{panel} / {phase}", size=50):
        data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        with (dest / f"{start:04}.npz").open("xb") as block:
            np.savez_compressed(block, **data)
    manifest = {"sha256": {p.name: sha(p) for p in sorted(dest.iterdir())}}
    tables, _ = _read(panel, out, phase, manifest=manifest)
    for name, rows in tables.items():
        with (dest / f"{name}.csv").open("xb") as stream:
            stream.write(_csv(rows))
    (dest / "complete.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return tables


def _read(panel, study, phase, *, manifest=None):
    """Verify the block manifests and summarize trial arrays in index order."""
    expected = _protocol(panel, phase)
    dest = Path(study) / "results" / phase / panel
    if manifest is None:
        manifest = json.loads((dest / "complete.json").read_text())
    hashes = manifest["sha256"]
    names = [f"{r:04}.npz" for r in range(0, expected["repetitions"], 50)]
    if set(hashes) != {"design.json", *names}:
        raise ValueError(f"Incomplete or unexpected block list at {dest}")
    for name in ["design.json", *names]:
        if sha(dest / name) != hashes[name]:
            raise ValueError(f"Checksum mismatch for {dest / name}")
    design = json.loads((dest / "design.json").read_text())
    for key, value in expected.items():
        if design[key] != value:
            raise ValueError(f"Protocol mismatch for {key} at {dest}")
    blocks = []
    for name in names:
        with np.load(dest / name, allow_pickle=False) as block:
            blocks.append(dict(block))
    data = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    if len(data["count"]) != expected["repetitions"]:
        raise ValueError(f"Wrong trial count at {dest}")
    return summarize(data, panel), data["half"]


def replay(panel, study, *, phase="main"):
    """Recompute the rates, paired differences and moments from stored trials."""
    tables, _ = _read(panel, study, phase)
    return tables


def collect(study, *, check=True):
    """Rebuild all three main CSVs as bytes. By default compare to study/tables."""
    combined = {"rates": [], "moments": [], "paired": []}
    for panel in PANELS:
        tables, widths = _read(panel, study, "main")
        pooled = np.sqrt((widths**2).sum(0)) / len(widths)
        for row, half in zip(tables["moments"], pooled.ravel(), strict=True):
            row.update(conditional_lo=row["estimate"] - half, conditional_hi=row["estimate"] + half)
        for key, rows in tables.items():
            combined[key].extend(rows)
    result = {f"continuous_{key}.csv": _csv(rows) for key, rows in combined.items()}
    if check:
        for name, raw in result.items():
            if (Path(study) / "tables" / name).read_bytes() != raw:
                raise ValueError(f"Recomputed {name} differs from archive")
    return result
