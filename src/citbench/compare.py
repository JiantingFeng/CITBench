"""Attach a new CI method to matched, versioned benchmark trials."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import continuous as cz
from .benchmark import power, type1, summarize
from .reference import _load

HERE = Path(__file__).parent
RANKS = "ebcf06d92d7c4f3d623bce52cae34b7c64173907f34bc5f4a5cdcd8315196c05"


@dataclass(frozen=True)
class Comparison:
    """One null or alternative evaluation with columns aligned to summary rows."""

    rows: list
    decisions: np.ndarray
    evaluation: object

    def differences(self, method):
        """Return paired rejection differences and discordant counts, without ranking."""
        names = [r["method"] for r in self.rows]
        a = self.decisions[:, names.index(method)]
        out = []
        for name, b in zip(names, self.decisions.T, strict=True):
            if name != method:
                u, v = int((a & ~b).sum()), int((b & ~a).sum())
                out.append(dict(a=method, b=name, a_only=u, b_only=v, diff=(u - v) / len(a)))
        return out


def _frozen(panel, path, j, trials):
    """Reject data substitutions before pairing a method with the 55 stored tests."""
    pins = json.loads((HERE / "inputs.json").read_text())
    if panel not in pins:
        raise ValueError(f"Choose from {cz.PANELS} or {tuple(pins)}")
    if path is None or sha256(Path(path).read_bytes()).hexdigest() != pins[panel]:
        raise ValueError(f"Provide the frozen {panel}.npz with SHA-256 {pins[panel]}")
    with np.load(path, allow_pickle=False) as f:
        x, z, y, selected, order = (f[k] for k in ("x", "z", "y", "selected", "order"))

    # Preserve binary labels under signed contrasts such as 2*y - 1.
    y = y.astype(np.int64, copy=False)

    def draw(eta, trial):
        """Use the archived within-trial permutation and same-source selection."""
        idx = order[trial]
        return x[selected[trial, idx, j]], y[trial, idx], z[idx]

    meta, bits = _load()
    events = bits[meta["keys"].index(panel), :, :trials, j].T
    return draw, meta["methods"], [v[1] for v in meta["labels"]], events


def compare(
    methods=None,
    *,
    panel="sim384",
    mechanism="direction",
    eta=0.0,
    trials=1000,
    workers=1,
    progress=None,
    seed=0,
    input_path=None,
):
    """Compare one or multiple methods at a single strength and alpha .05.

    Pass a callable or a mapping of names to callables. Omit methods to read
    baseline decisions alone. Progress tracks custom trials only. With eta=0 only Type I error is evaluated.
    Positive eta evaluates only power. Trial prefixes always start at zero.
    A single callable matching a baseline name gets a ``new_`` prefix. For paired
    streams across different panels, pass an explicit mapping with unique names.
    """
    if (
        type(trials) is not int
        or not 1 <= trials <= 1000
        or isinstance(eta, (bool, np.bool_))
        or eta not in cz.LEVELS
    ):
        raise ValueError("Use 1..1000 trials and eta in (0, .25, .5, 1)")
    j = cz.LEVELS.index(eta)
    if panel in cz.PANELS:
        i = cz.MECH.index(mechanism)
        path = HERE / "ranks.npz"
        if sha256(path.read_bytes()).hexdigest() != RANKS:
            raise ValueError("Continuous rank checksum mismatch")
        with np.load(path, allow_pickle=False) as ranks:
            events = ranks[panel][:trials, i, j, :] <= 10
        names = list(cz.TESTS)
        info = ["Y", "score+Y", "rank+Y", "rank+Y", "rank+direction+Y", "contrast+Y"]
        if methods is not None:
            cz._protocol(panel, "main")
            if (panel in cz.PINS) != (input_path is not None):
                raise ValueError("Only real panels require a frozen input_path")
            bank = cz.load(panel, input_path) if input_path is not None else None

            def draw(level, trial):
                """Generate the matching trial without evaluating the reference tests."""
                return cz.one(panel, "main", trial, bank, sample_cell=(mechanism, level))
    else:
        if mechanism != "direction":
            raise ValueError("The binary panel name already determines its mechanism")
        if methods is None:
            meta, bits = _load()
            names = meta["methods"]
            info = [v[1] for v in meta["labels"]]
            events = bits[meta["keys"].index(panel), :, :trials, j].T
        else:
            draw, names, info, events = _frozen(panel, input_path, j, trials)
    result = None
    if methods is not None:
        kwargs = dict(trials=trials, workers=workers, seed=seed, progress=progress)
        # Replaying an archived configuration must not overwrite its reference column.
        if callable(methods) and getattr(methods, "__name__", None) in names:
            methods = {"new_" + methods.__name__: methods}
        if not callable(methods) and set(names).intersection(methods):
            raise ValueError("Give custom methods distinct names")
        result = (
            power(methods, draw=draw, eta=eta, **kwargs)
            if eta
            else type1(methods, draw=draw, **kwargs)
        )
        events = np.column_stack((events, result.pvalues <= 0.05))
        names.extend(result.methods)
        info.extend(["custom"] * len(result.methods))
    rows = [
        dict(
            panel=panel,
            mechanism=mechanism if panel in cz.PANELS else panel,
            information=access,
            **summarize(name, col, eta, 0.05, 128),
        )
        for name, access, col in zip(names, info, events.T, strict=True)
    ]
    events.setflags(write=False)
    return Comparison(rows, events, result)
