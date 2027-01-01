"""Compose a deterministic statistic and an explicit calibration rule."""

import numpy as np

from .base import Calibration, Statistic
from .calibration import crt, gamma, normal, spectral
from .statistics import Quadratic, kci, _prepare_kci, _kci_scores


def test(statistic, calibration, *, sample_y=None, draws=199):
    """Make a p-value adapter for type1, power or compare.

    A statistic takes (x, y, z). Use a signed z-score for 'normal', a
    Quadratic for 'gamma' or 'spectral', and a scalar upper-tail score or
    Quadratic for 'crt'. A CRT needs sample_y(z, rng) returning one independent
    vector from the conditional null law. A callable calibration accepts the
    statistic result and a keyword rng. Randomized calls require a generator.
    """
    return Test(statistic, calibration, sample_y=sample_y, draws=draws)


class Test:
    """A reusable statistic and calibration, also constructed by citbench.test.

    Supply functions or instances of Statistic and Calibration. For a built-in
    calibration use "normal", "gamma", "spectral" or "crt". The configured test
    is callable with (x, y, z, rng=...) and can be passed to type1 and power.
    """

    def __init__(self, statistic, calibration, *, sample_y=None, draws=199):
        """Check the combination before any trials start."""
        if isinstance(statistic, type) or isinstance(calibration, type):
            raise TypeError("Instantiate statistic and calibration classes before passing them")
        if not callable(statistic):
            raise TypeError("Supply a statistic function")
        custom = callable(calibration)
        if not custom and calibration not in ("normal", "gamma", "spectral", "crt"):
            raise ValueError("Choose normal, gamma, spectral, crt or a callable")
        if (calibration == "crt") != (sample_y is not None) or (
            sample_y is not None and not callable(sample_y)
        ):
            raise ValueError("Only crt requires a callable sample_y(z, rng)")
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
            raise ValueError("draws must be a positive integer")
        self.statistic = statistic
        self.calibration = calibration
        self.sample_y = sample_y
        self.draws = draws
        name = (
            type(statistic).__name__
            if isinstance(statistic, Statistic)
            else getattr(statistic, "__name__", "statistic")
        )
        rule = (
            type(calibration).__name__
            if isinstance(calibration, Calibration)
            else getattr(calibration, "__name__", "custom")
            if custom
            else calibration
        )
        self.__name__ = f"{name}_{rule}"

    def __call__(self, x, y, z, *, rng=None):
        """Evaluate one dataset, keeping the statistic fixed across null replays."""
        statistic, calibration = self.statistic, self.calibration
        sample_y, draws = self.sample_y, self.draws
        if calibration in ("crt", "spectral") and rng is None:
            raise ValueError("Supply rng for randomized calibration")
        if calibration == "crt":
            y = np.asarray(y)
            null = [np.asarray(sample_y(np.array(z, copy=True), rng)).copy() for _ in range(draws)]
            if any(row.shape != y.shape or not np.isfinite(row).all() for row in null):
                raise ValueError("Null draws must be finite and match the observed Y shape")
            atol = 0.0
            if statistic is kci:
                responses = np.stack([y, *null]).astype(float, copy=False)
                # Reproduce the binary tie tolerance while respecting changes
                # of units and treating all response vectors symmetrically.
                atol = 1e-12 * np.ptp(responses) ** 2
                scores, _ = _kci_scores(_prepare_kci(x, z, 0.001), responses)
            else:
                results = [
                    statistic(np.array(x, copy=True), response.copy(), np.array(z, copy=True))
                    for response in [y, *null]
                ]
                scores = [r.value if isinstance(r, Quadratic) else float(r) for r in results]
            return crt(scores[0], scores[1:], atol=atol)
        result = statistic(x, y, z)
        if callable(calibration):
            p = calibration(result, rng=rng)
            if np.ndim(p) or np.asarray(p).dtype.kind not in "iuf" or not 0 <= p <= 1:
                raise ValueError("A calibrator must return one p-value")
            return float(p)
        if calibration == "normal":
            if isinstance(result, Quadratic):
                raise TypeError("Normal calibration requires a standardized scalar")
            return normal(result)
        if not isinstance(result, Quadratic):
            raise TypeError("This calibration needs a Quadratic statistic")
        if calibration == "gamma":
            mean, variance = result.moments
            if mean == variance == result.value == 0:
                return 1.0
            return gamma(result.value, mean, variance)
        return spectral(result.value, result.weights, rng=rng, draws=draws)
