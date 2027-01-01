"""Convert an observed statistic and a specified null reference into a p-value."""

import numpy as np
from scipy.special import erfc, gammaincc


def normal(z):
    """Two-sided normal tail for a signed, already standardized statistic."""
    if not np.isfinite(z):
        raise ValueError("Expected a finite standardized statistic")
    return float(erfc(abs(z) / np.sqrt(2)))


def gamma(value, mean, variance):
    """Upper Gamma tail matching a positive null mean and variance (shape, scale)."""
    if not np.isfinite([value, mean, variance]).all() or min(mean, variance) <= 0:
        raise ValueError("Gamma calibration requires finite inputs and positive null moments")
    return float(gammaincc(mean**2 / variance, max(value, 0.0) * mean / variance))


def spectral(value, weights, *, rng, draws=199):
    """Simulate a weighted sum of independent chi-squares with one degree of freedom."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Supply a nonempty vector of finite nonnegative weights")
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    return crt(value, rng.chisquare(1, size=(draws, len(w))) @ w)


def tail_counts(scores, *, atol=0.0):
    """Count upper-tail draws along axis zero, including the observed first row."""
    values = np.asarray(scores, dtype=float)
    if values.ndim == 0 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite observed score and at least one null draw")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    return np.count_nonzero(values >= values[0] - atol, axis=0)


def crt(value, null, *, atol=0.0):
    """Upper-tail randomization p-value. Pass only the resampled scores in null."""
    if np.ndim(value) or np.ndim(null) != 1:
        raise ValueError("Expected a scalar statistic and a vector of null scores")
    values = np.concatenate(([value], null))
    return float(tail_counts(values, atol=atol) / len(values))
