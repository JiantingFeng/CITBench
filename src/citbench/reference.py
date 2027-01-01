"""Thesis replay at alpha .05 from bit-packed trial decisions, without embeddings."""

from functools import cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.stats import beta

DIGEST = "51141789952f74ecd87ba652e2c712a044abb6b239e7c1e8c184bff4cd187cf6"
TERMS = ("type_i_error", "power_eta_025", "power_eta_050", "power_eta_100")
ETA = ("0", "1/4", "1/2", "1")
N = 1000


def _load():
    """Verify the packaged decisions and decode the trial axis."""
    raw = Path(__file__).with_name("reference.npz").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Reference archive checksum mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        data = {key: f[key].tolist() for key in f.files if key != "decisions"}
        events = np.unpackbits(f["decisions"], axis=2).astype(bool)
    return data, events


@cache
def _bounds(count, family):
    """Compute the multiplicity-adjusted binomial interval."""
    tail = 0.025 / family
    lo = beta.ppf(tail, count, N - count + 1) if count else 0.0
    hi = beta.isf(tail, count + 1, N - count) if count < N else 1.0
    return float(lo), float(hi)


def rates():
    """One row per design and method. Limits are simultaneous across 2,640 rates."""
    data, events = _load()
    rows = []
    for i, key in enumerate(data["keys"]):
        for j, method in enumerate(data["methods"]):
            label, info = data["labels"][j]
            row = dict(
                key=key,
                n=128,
                dz=data["dims"][i],
                alpha=0.05,
                trials=N,
                method=method,
                label=label,
                information=info,
            )
            for term, count in zip(TERMS, events[i, j].sum(axis=0).tolist(), strict=True):
                lo, hi = _bounds(count, 2640)
                row[term] = count / N
                row[term + "_count"] = count
                row[term + "_sim95_lo"] = lo
                row[term + "_sim95_hi"] = hi
                if term == "type_i_error":
                    row["type_i_vs_alpha_sim95"] = (
                        "above" if lo > 0.05 else "below" if hi < 0.05 else "includes"
                    )
            rows.append(row)
    return rows


def paired():
    """Selected differences with simultaneous limits across all 71,280 pairs."""
    data, events = _load()
    rows = []
    for i, key in enumerate(data["keys"]):
        for j, eta in enumerate(ETA):
            for a, b in data["pairs"]:
                x, y = (events[i, data["methods"].index(m), :, j] for m in (a, b))
                u, v = int((x & ~y).sum()), int((y & ~x).sum())
                lo, hi = _bounds(u, 2 * 71280)
                left, right = _bounds(v, 2 * 71280)
                rows.append(
                    dict(
                        key=key,
                        eta=eta,
                        a=a,
                        b=b,
                        count_a=int(x.sum()),
                        count_b=int(y.sum()),
                        a_only=u,
                        b_only=v,
                        diff=(u - v) / N,
                        sim_lo=lo - right,
                        sim_hi=hi - left,
                        family_size=71280,
                    )
                )
    return rows
