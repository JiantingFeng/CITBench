"""Statistics before calibration. Larger magnitudes indicate stronger evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import pdist, squareform


def _center(k):
    """Double-center a symmetric Gram matrix."""
    m = k.mean(axis=0)
    return k - m - m[:, None] + m.mean()


def _kernel(a):
    """Gaussian Gram matrix using the median positive squared distance."""
    # Subtract coordinates directly. A fixed cutoff can erase an entire
    # kernel when measurements are expressed in smaller units.
    distances = pdist(a, metric="sqeuclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite squared distance. Check input scale and missing data.")
    nz = distances[distances > 0]
    d = squareform(distances)
    return np.exp(-0.5 * d / (np.median(nz) if nz.size else 1.0))


@dataclass(frozen=True)
class Quadratic:
    """Observed quadratic statistic and matrix defining its estimated null mixture."""

    value: float
    matrix: np.ndarray

    @property
    def moments(self):
        """Return the trace and twice the squared Frobenius norm."""
        return float(self.matrix.trace()), float(2 * np.sum(self.matrix**2))

    @property
    def weights(self):
        """Return the nonnegative eigenvalues of the estimated mixture matrix."""
        values = np.linalg.eigvalsh((self.matrix + self.matrix.T) / 2)
        if values.min() < -1e-9 * max(1.0, abs(values).max()):
            raise ValueError("Null mixture matrix must be positive semidefinite")
        return np.maximum(values, 0.0)


def _prepare_kci(x, z, ridge):
    """Cache the response-independent operators for a complete CRT batch."""
    x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2
        or z.ndim != 2
        or len(x) != len(z)
        or len(z) < 2
        or not x.shape[1]
        or not z.shape[1]
    ):
        raise ValueError("Expected aligned X and Z matrices with at least two rows")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive")
    n = len(z)
    kx, kz = _kernel(x), _kernel(z)
    r = _center(ridge * solve(_center(kz) + ridge * np.eye(n), np.eye(n), assume_a="pos"))
    return r, r @ (kx * kz) @ r


def _kci_scores(operators, responses):
    """Evaluate the same kernel statistic for the observed and resampled responses."""
    r, rx = operators
    v = np.asarray(responses, dtype=float)
    if v.ndim != 2 or v.shape[1] != len(r) or not np.isfinite(v).all():
        raise ValueError("Expected finite scalar responses aligned with Z")
    # R annihilates the constant vector. Remove offsets before multiplication.
    u = (v - v[:, :1]) @ r
    return 2 * np.einsum("ij,ij->i", u @ rx, u) / len(r), u[0]


def kci(x, y, z, *, ridge=0.001):
    """Compute the study's KCI statistic with a linear scalar response kernel.

    Supply X and Z as row-aligned arrays and Y as a vector. The factor of two
    corresponds to the centered binary delta kernel. For continuous Y this
    linear kernel can miss dependence that preserves the conditional mean.
    The return value provides value, moments and weights for separate calibration.
    """
    operators = _prepare_kci(x, z, ridge)
    scores, u = _kci_scores(operators, np.asarray(y)[None, :])
    matrix = 2 * operators[1] * u[:, None] * u / len(u)
    return Quadratic(float(scores[0]), matrix)


def continuous_scores(zg, x, s1, t, a, d, c, s2):
    """Compute the six paired scores from the observed and null residual signs.

    Supply a normalized Z Gram matrix, selected X vectors, sign and magnitude
    matrices s1 and s2, and row vectors for score, rank, direction and contrast.
    Rows index replays, columns follow continuous.TESTS. No tail is taken here.
    """
    norm = x / np.linalg.norm(x, axis=1, keepdims=True)
    gram = zg * (norm @ norm.T)
    quad = np.sum((s1 @ gram) * s1, axis=1)
    multi = abs(s1 @ np.stack((t, a, a * d, c)).T)
    return np.column_stack((quad, multi[:, :2], abs(s2 @ a), multi[:, 2:]))


def ridge_score(x, y, z):
    """Illustrative scalar GCM using the first X coordinate and all Z columns.

    Fits ridge regressions on one half, then tests a residual product on the
    other. The normal approximation can be poorly calibrated. This adapter
    makes no general finite-sample guarantee and is not a thesis baseline.
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if (
        y.ndim != 1
        or x.ndim != 2
        or z.ndim != 2
        or not x.shape[1]
        or not z.shape[1]
        or not len(x) == len(y) == len(z)
    ):
        raise ValueError("Ridge GCM needs aligned X, scalar Y and a full Z matrix")
    if not all(np.isfinite(v).all() for v in (x, y, z)):
        raise ValueError("Ridge GCM requires finite data")
    split = len(z) // 2
    if split < 3:
        raise ValueError("Use at least six rows")
    target = np.column_stack((x[:, 0], y))
    features = z - z[:split].mean(axis=0)
    target = target - target[:split].mean(axis=0)
    train = features[:split]
    gram = train @ train.T
    penalty = max(np.trace(gram) / split, 1e-8)
    coef = np.linalg.solve(gram + penalty * np.eye(split), target[:split])
    residual = target[split:] - features[split:] @ (train.T @ coef)
    product = residual[:, 0] * residual[:, 1]
    sd = product.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(product.mean() * np.sqrt(len(product)) / sd)
