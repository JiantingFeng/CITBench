"""Pre-outcome check on the research host. Exact rational nonintersection certificate."""

import hashlib, itertools
from fractions import Fraction
import numpy as np

PINS = {
    "arxiv": ("text", "ae6d27d07410b19874effbfb8cf862bc00f97f7949bc376e3cfcca443d54560c"),
    "coco": ("image", "cd683927037b4323cbdcc6a443dec751e7a526e950e5eaa129b041debf827db3"),
}


def sha(file):
    """Return a file's SHA-256 digest as hexadecimal text."""
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(panel, path):
    """Verify the frozen panel and load its two views and candidate embeddings."""
    _, pin = PINS[panel]
    assert sha(path) == pin
    with np.load(path, allow_pickle=False) as inp:
        a, b, x, ids = (inp[key] for key in ("z0", "z1", "x", "ids"))
    assert len(set(ids)) == len(a) == 128
    assert x.shape == (128, 4 if panel == "arxiv" else 5, a.shape[1]) and a.shape == b.shape
    for v in a, b, x:
        assert np.isfinite(v).all() and np.max(abs(np.linalg.norm(v, axis=-1) - 1)) < 1e-12
    return a, b, x


def certify(panel, path):
    """Certify disjoint source lines and distinct endpoint scores exactly."""
    a, b, x = load(panel, path)
    d = b - a
    # A nonzero three-coordinate determinant certifies skew affine lines in R^p.
    q = [[Fraction(v) for v in row[:3]] for row in a]
    h = [[Fraction(v) - w for v, w in zip(row[:3], start)] for row, start in zip(b, q)]
    assert all(any(v) for v in h)
    near = np.inf
    for i, j in itertools.combinations(range(len(a)), 2):
        l, m, n = h[i]
        r, s, t = h[j]
        u, v, w = [e - f for e, f in zip(q[i], q[j])]
        assert l * (s * w - t * v) - m * (r * w - t * u) + n * (r * v - s * u) != 0
        # Numerically estimate a lower bound by extending segments to whole lines.
        mat = np.stack((d[i], d[j]), axis=1)
        diff = a[i] - a[j]
        near = min(near, np.linalg.norm(diff - mat @ np.linalg.lstsq(mat, diff, rcond=None)[0]))
    # Exact dot products at z0 show each score difference has at most one zero.
    crossings = 0
    min_gap = np.inf
    for i, sub in enumerate(x):

        def ints(arr):
            """Represent binary floating-point coordinates over one denominator."""
            pairs = [float(t).as_integer_ratio() for t in arr]
            scale = max(d for _, d in pairs)
            return [n * (scale // d) for n, d in pairs], scale

        def scores(z):
            """Evaluate the current source's candidate dot products exactly."""
            p, den = ints(z)
            ans = []
            for row in sub:
                r, s = ints(row)
                ans.append(Fraction(sum(g * f for g, f in zip(p, r)), den * s))
            assert len(set(ans)) == len(sub)
            return ans

        left, right = scores(a[i]), scores(b[i])
        for j, k in itertools.combinations(range(len(sub)), 2):
            da, db = left[j] - left[k], right[j] - right[k]
            crossings += int(da * db < 0)
            min_gap = min(min_gap, float(abs(da)), float(abs(db)))
    assert near > 1e-9 and np.min((a * b).sum(1)) > -0.99
    return dict(
        panel=panel,
        input=PINS[panel][1],
        p=a.shape[1],
        k=x.shape[1],
        sources=len(a),
        skew_pairs=8128,
        min_line_distance_float=near,
        min_endpoint_gap=min_gap,
        interior_pair_crossings=crossings,
        min_endpoint_distance=np.linalg.norm(d, axis=1).min(),
        first_scores_at_midpoint=(x[0] @ ((a[0] + b[0]) / np.linalg.norm(a[0] + b[0]))).tolist(),
    )
