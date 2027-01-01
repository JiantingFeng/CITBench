"""Run paired checks. Every replication regenerates its entire design from its own key."""

import hashlib
from ..statistics import continuous_scores
from ..calibration import tail_counts
import numpy as np
from scipy.special import ndtr, ndtri

N = 128
K = 200
Q = ndtri(0.75)
LEVELS = (0.0, 0.25, 0.5, 1.0)
MECH = ("linear", "cubic", "direction", "reversal", "equal_score", "amplitude")
TESTS = ("kernel", "score", "rank_sign", "rank_size", "rank_corrected", "orth_sign")
ROWS = np.arange(N)


def seed(panel, phase, r):
    """Derive the original 128-bit seed for a panel, phase and trial index."""
    return int.from_bytes(
        hashlib.sha256(f"cz-pair-v1/{panel}/{phase}/{r}".encode()).digest()[:16], "big"
    )


def center(t):
    """Subtract the within-source mean across candidate slots."""
    return t - t.mean(1, keepdims=True)


def scaled(t):
    """Standardize each source's scores under uniform candidate selection."""
    u = center(t)
    return u / np.sqrt((u * u).mean(1, keepdims=True))


def bounded(t):
    """Scale each row by its largest absolute entry."""
    return t / abs(t).max(1, keepdims=True)


def unit(t):
    """Normalize each embedding to Euclidean length one."""
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def prepare(panel, rng, archive):
    """Generate the full conditioning vectors, candidate scores and contrasts."""
    if archive is None:
        p = int(panel[3:])
        k = {384: 4, 1024: 5}[p]
        z = rng.normal(size=(N, p))
        t = np.broadcast_to(np.linspace(-1, 1, k), (N, k))
        d = np.where(z[:, -1] > 0, 1.0, -1.0)
        x = None
    else:
        a, b, x = archive
        u = rng.random((N, 1))
        assert np.all(u > 0)
        z = (1 - u) * a + u * b
        p = z.shape[1]
        # Verify direction using the returned vector, not a latent sign.
        recovered = ((z - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
        assert np.max(abs(recovered - u[:, 0])) < 1e-12
        d = np.where(recovered > 0.5, 1.0, -1.0)
        t = np.einsum("nkp,np->nk", x, unit(z))
    m = np.tanh(z @ ((-1.0) ** np.arange(p)) / (np.sqrt(p) if x is None else 1.0))
    k = t.shape[1]
    gaps = np.diff(np.sort(t, axis=1), axis=1)
    assert gaps.min() > 0
    rank = (2 * t.argsort(1).argsort(1) + 1 - k) / k
    v = scaled(t)
    resid = center(v * v) - (v**3).mean(1, keepdims=True) * v
    c = bounded(resid)
    assert np.max(abs(c.mean(1))) < 1e-10 and np.max(abs((c * v).mean(1))) < 1e-10
    assert np.all((c * v * v).mean(1) > 0)
    return z, x, t, d, m, rank, v, c, gaps.min()


def one(panel, phase, r, archive, *, sample_cell=None):
    """Return one paired trial grid or a single cell's observed X, Y and Z."""
    rng = np.random.default_rng(seed(panel, phase, r))
    z, x, t, d, m, a, v, c, gap = prepare(panel, rng, archive)
    if sample_cell is None:
        zunit = unit(z)
        zg = zunit @ zunit.T
    k = t.shape[1]
    uniform = rng.random(N)
    j0 = (k * uniform).astype(int)
    # The first row has the same random stream with or without the null draws.
    y = rng.normal(size=(K if sample_cell is None else 1, N)) + m
    base = y - m
    direction = np.where(base > 0, 1.0, -1.0)
    size = np.where(abs(base) > Q, 1.0, -1.0)
    sign0 = direction[0].copy()
    size0 = size[0].copy()
    v0 = base[0]
    records = []
    for name in MECH:
        if sample_cell is not None and sample_cell[0] != name:
            continue
        isreg = name in ("linear", "cubic")
        coeff = {"direction": a, "reversal": a * d[:, None], "equal_score": c, "amplitude": a}.get(
            name
        )
        f = v if name == "linear" else scaled(v**3)
        first, second = (a, a)
        if isreg:
            first = second = bounded(f)
        elif name == "reversal":
            second = coeff
        elif name == "equal_score":
            first, second = bounded(v), c
        second_sign = name in ("reversal", "equal_score")
        b = size0 if name == "amplitude" else sign0
        f2max = np.stack([abs(h).max(1) for h in (first, second)])
        half = np.sqrt(2 * np.log(2 * 2 / 0.05) * (f2max**2).sum(1)) / N
        for eta in LEVELS:
            if sample_cell is not None and sample_cell[1] != eta:
                continue
            if isreg:
                j = j0
                shift = eta * f
                residual = v0 if eta == 0 else (m + shift[ROWS, j] + v0) - m
                sign = 2 * ndtr(shift) - 1
                sizeprob = 1 - 2 * (ndtr(Q - shift) - ndtr(-Q - shift))
                expected = np.array([(first * sign).mean(), (second * sizeprob).mean()])
                strength = eta**2
            else:
                weights = (1 + eta * coeff * b[:, None]) / k
                assert weights.min() >= 0 and np.max(abs(weights.sum(1) - 1)) < 1e-10
                j = (
                    j0
                    if eta == 0
                    else (uniform[:, None] >= np.cumsum(weights, axis=1)[:, :-1]).sum(1)
                )
                residual = v0
                expected = eta * np.array(
                    [
                        (first * coeff).mean() if name != "amplitude" else 0.0,
                        (second * coeff).mean() if name != "direction" else 0.0,
                    ]
                )
                strength = eta**2 * (coeff**2).mean()
            assert not np.any((residual == 0) | (abs(residual) == Q))
            direction[0] = np.where(residual > 0, 1.0, -1.0)
            size[0] = np.where(abs(residual) > Q, 1.0, -1.0)
            observed = np.array(
                [
                    (first[ROWS, j] * direction[0]).mean(),
                    (second[ROWS, j] * (direction[0] if second_sign else size[0])).mean(),
                ]
            )
            if x is None:
                xx = z.copy()
                xx[ROWS, j] += np.sqrt(z.shape[1])
                assert np.array_equal((xx - z).argmax(1), j)
            else:
                xx = x[ROWS, j]
            if sample_cell is not None:
                response = m + shift[ROWS, j] + v0 if isreg and eta else y[0]
                return xx, response, z
            scores = continuous_scores(
                zg, xx, direction, t[ROWS, j], a[ROWS, j], d, c[ROWS, j], size
            )
            count = tail_counts(scores, atol=1e-11).astype(np.uint8)
            records.append(
                (count, observed, expected, half, strength, j.astype("u1"), residual.copy())
            )
    out = {}
    for key, col in zip(
        ("count", "estimate", "target", "half", "strength", "selected", "residual"),
        zip(*records),
        strict=True,
    ):
        w = np.array(col)
        assert np.isfinite(w).all()
        out[key] = w.reshape((len(MECH), len(LEVELS)) + w.shape[1:])
    assert np.all(out["count"][:, 0] == out["count"][0, 0])
    for field in ("selected", "residual"):
        assert np.all(out[field][:, 0] == out[field][0, 0])
    out["gap"] = gap
    return out
