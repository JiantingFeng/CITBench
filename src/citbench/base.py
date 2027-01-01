"""Optional class interfaces. Plain functions follow the same calling conventions."""

from abc import ABC, abstractmethod


class Dataset(ABC):
    """A known-truth generator for the draw argument of type1 and power.

    Implement draw and pass the instance directly. Use the trial index for
    independent datasets and reuse it across paired strengths.
    """

    @abstractmethod
    def draw(self, eta, trial):
        """Return aligned (X, Y, Z) arrays for one trial. Zero strength is the null."""

    def __call__(self, eta, trial):
        """Delegate dataset generation to draw."""
        return self.draw(eta, trial)


class Statistic(ABC):
    """An uncalibrated score. Apply the same rule to observed and null draws."""

    @abstractmethod
    def compute(self, x, y, z):
        """Return a statistic or a summary needed by the chosen calibration."""

    def __call__(self, x, y, z):
        """Evaluate the statistic on one dataset."""
        return self.compute(x, y, z)


class Calibration(ABC):
    """Convert a statistic to one p-value under explicit null assumptions."""

    @abstractmethod
    def pvalue(self, result, *, rng):
        """Return a scalar in [0, 1]. Use the supplied generator for random draws."""

    def __call__(self, result, *, rng=None):
        """Apply this reference law to a statistic result."""
        return self.pvalue(result, rng=rng)
