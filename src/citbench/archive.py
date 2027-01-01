"""Read-only recomputation from a trusted, separate thesis checkout."""

from collections import defaultdict
import csv
from io import BytesIO, StringIO
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

STUDIES = Path("experiments/citdata_thesis")


def thesis_repo(root=None):
    """Resolve an explicit root, CITBENCH_REPO, or a parent of the working directory."""
    root = root or os.environ.get("CITBENCH_REPO")
    candidates = [Path(root).expanduser().resolve()] if root else [Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / STUDIES).is_dir():
            return candidate
    raise FileNotFoundError(
        f"Set CITBENCH_REPO to the trusted thesis checkout containing {STUDIES}"
    )


def _run(root, folder, *args):
    """Run an archived verifier with its original imports and working directory."""
    directory = thesis_repo(root) / STUDIES / folder
    if not (directory / args[0]).is_file():
        raise FileNotFoundError(f"Restore {directory} and its archived data before replay")
    # The original scripts use assertions and sibling imports. Keep their cwd
    # and interpreter flags separate from those of the notebook kernel.
    command = [sys.executable, "-E", "-B", *args]
    return subprocess.run(
        command, cwd=directory, check=True, text=True, stdout=subprocess.PIPE
    ).stdout.strip()


def replay_highz(repo=None):
    """Recount stored p-values, verify binomial limits and recompute Holm adjustments."""
    return _run(repo, "highz_20261226", "verify_release.py")


def replay_more_ci(repo=None):
    """Rebuild unified tables in memory and compare bytes with their archived versions."""
    return _run(repo, "more_ci_20261226", "unify.py", "../highz_20261226", "--check")


def _read(root, name):
    """Read study bytes from the checkout or from HEAD for sparse checkouts."""
    path = STUDIES / name
    if (root / path).is_file():
        return (root / path).read_bytes()
    if (root / ".git").exists():
        return subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{path.as_posix()}"])
    raise FileNotFoundError(f"Restore {path} or supply a thesis clone with Git history")


def _rows(root, name):
    """Iterate over an archived UTF-8 CSV as dictionaries keyed by its header."""
    return csv.DictReader(StringIO(_read(root, name).decode("utf-8")))


def _compare(actual, expected, key):
    """Check numerical agreement and identify the affected cell on failure."""
    np.testing.assert_allclose(
        actual,
        np.asarray(expected, dtype=float),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=False,
        err_msg=str(key),
    )


def replay_continuous(repo=None):
    """Recount main-study rejections and discordant pairs, preserving trial order."""
    root = thesis_repo(repo)
    folder = "continuous_z_v1"
    mechanisms = ("linear", "cubic", "direction", "reversal", "equal_score", "amplitude")
    methods = ("kernel", "score", "rank_sign", "rank_size", "rank_corrected", "orth_sign")
    rates, pairs = {}, {}
    for panel in ("sim384", "arxiv", "sim1024", "coco"):
        blocks = []
        for start in range(0, 1000, 50):
            path = f"{folder}/results/main/{panel}/{start:04}.npz"
            with np.load(BytesIO(_read(root, path)), allow_pickle=False) as data:
                blocks.append(data["count"])
        ranks = np.concatenate(blocks)
        if ranks.shape != (1000, 6, 4, 6) or not np.all((ranks >= 1) & (ranks <= 200)):
            raise ValueError(f"Unexpected replay ranks in {panel}")
        if not np.all(ranks[:, :, 0] == ranks[:, :1, 0]):
            raise ValueError(f"Unmatched null draws in {panel}")
        for i, mechanism in enumerate(mechanisms):
            for j, level in enumerate((0.0, 0.25, 0.5, 1.0)):
                key = (panel, mechanism, level)
                reject = ranks[:, i, j] <= 10  # 5% of 200 exchangeable columns
                for method, k in zip(methods, reject.sum(axis=0), strict=True):
                    rates[(*key, method)] = [128, 1000, k, k / 1000]
                if mechanism in ("direction", "amplitude"):
                    a, b = reject[:, 2], reject[:, 3]
                    u, v = int((a & ~b).sum()), int((b & ~a).sum())
                    pairs[key] = [128, 1000, u, v, (u - v) / 1000]
    result = {}
    for name, expected, columns in (
        ("rates", rates, ("count", "rate")),
        ("paired", pairs, ("sign_only", "size_only", "sign_less_size")),
    ):
        result[name] = len(expected)
        for row in _rows(root, f"{folder}/tables/continuous_{name}.csv"):
            key = (row["panel"], row["mechanism"], float(row["level"]))
            if name == "rates":
                key += (row["method"],)
            _compare(expected.pop(key), [row[c] for c in ("n", "reps", *columns)], key)
        if expected:
            raise ValueError(f"Missing {name} rows, starting with {next(iter(expected))}")
    return result


def replay_supplement(repo=None):
    """Recompute selected descriptive summaries from saved unit-level results."""
    root = thesis_repo(repo)
    result = {}
    groups = defaultdict(dict)

    def add(key, unit, value):
        """Record one result per sampling unit in the current setting."""
        if unit in groups[key]:
            raise ValueError(f"Duplicate unit in {key}")
        groups[key][unit] = value

    def check_groups(label, table, keys, fields):
        """Check each count, mean and sample deviation and detect unmatched groups."""
        if not groups:
            raise ValueError(f"Empty {label} study")
        result[label] = len(groups)
        for row in _rows(root, table):
            key = tuple(row[c] for c in keys)
            values = list(groups.pop(key).values())
            _compare(
                [len(values), np.mean(values), np.std(values, ddof=1)],
                [row[c] for c in fields],
                key,
            )
        if groups:
            raise ValueError(f"Missing summary for {next(iter(groups))}")

    sim = "simulation_analysis_v1"
    keys = ("arm", "family", "n", "condition", "model", "metric")
    for row in _rows(root, f"{sim}/dataset_functionals.csv"):
        add(tuple(row[c] for c in keys), row["unit"], float(row["value"]))
    check_groups(
        "simulation", f"{sim}/summary.csv", keys, ("independent_units", "mean", "sample_sd")
    )

    image = "image_analysis_v1"
    keys = ("attribute", "training_fraction", "metric")
    for row in _rows(root, f"{image}/partition_metrics.csv"):
        x, z, xz = (float(row[c]) for c in ("X", "Z", "XZ"))
        values = dict(
            X=x,
            Z=z,
            XZ=xz,
            secondary_given_related=z - xz,
            related_given_secondary=x - xz,
            orientation_difference=z - x,
        )
        key = tuple(row[c] for c in keys)
        for quantity, value in values.items():
            add((*key, quantity), row["repetition"], value)
    check_groups(
        "image",
        f"{image}/all_summary_statistics.csv",
        (*keys, "quantity"),
        ("partitions", "mean", "partition_sd"),
    )

    text = "text_analysis_v1/analysis_v4"
    for row in _rows(root, f"{text}/paired_context_losses.csv"):
        gain = float(row["z_loss"]) - float(row["xz_loss"])
        add((row["cell_id"], row["draw"], row["metric"]), row["group_id"], gain)
    check_groups(
        "text",
        f"{text}/all_per_draw_results.csv",
        ("id", "draw", "metric"),
        ("groups", "mean_gain", "group_sd"),
    )
    return result
