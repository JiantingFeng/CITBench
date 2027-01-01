"""Small adapters demonstrating the public test interface."""

import numpy as np

from .base import Dataset
from .calibration import normal
from .statistics import ridge_score


def ridge_gcm(x, y, z):
    """Apply a two-sided normal approximation to the split-sample ridge score.

    This illustration uses the first X coordinate and all Z columns.
    Its calibration can be poor. It is separate from the archived GCM tests.
    """
    return normal(ridge_score(x, y, z))


def dummy(x, y, z, *, rng):
    """Return one Uniform[0, 1) p-value without inspecting X, Y or Z.

    A pipeline control with rejection probability alpha under every law.
    CITBench supplies rng. For direct calls pass a NumPy Generator.
    """
    return float(rng.random())


class Reflection(Dataset):
    """Teaching design with two candidates per source, Z and its reflection.

    Each trial has 128 independent rows and 384 conditioning coordinates.
    The sign matches the fair binary label with probability (1 + eta) / 2.
    """

    def __init__(self, seed=2027):
        """Set a data seed independently of the test's calibration seed."""
        self.seed = seed

    def draw(self, eta, trial):
        """Use the trial index to pair the labels and vectors across strengths."""
        if not 0 <= eta <= 1:
            raise ValueError("Use a strength between 0 and 1.")
        rng = np.random.default_rng([self.seed, trial])
        z = rng.normal(size=(128, 384))
        y = rng.integers(2, size=len(z))
        agree = rng.random(len(z)) < (1 + eta) / 2
        sign = np.where(agree, 2 * y - 1, 1 - 2 * y)
        return sign[:, None] * z, y, z
