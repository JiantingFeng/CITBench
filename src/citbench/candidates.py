"""A fixed set of sources with equally weighted within-source candidate slots."""

from numbers import Integral, Real

import numpy as np
from scipy.stats import rankdata
from .base import Dataset


def _numeric(values, ndim, name):
    """Copy a finite real array and check its requested number of dimensions."""
    array = np.array(values, copy=True)
    if (
        array.ndim != ndim
        or not array.size
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be a nonempty finite real {ndim}-D array")
    return array


class CandidateBank(Dataset):
    r"""Sample one independent row per source, conditioning on the entire vector Z.

    For source :math:`i`, draw a fair binary response :math:`Y` and select slot
    :math:`j` with probability :math:`(1+\eta(2Y-1)a_{ij})/k`. The centered
    midrank scores sum to zero, so each slot has uniform marginal probability.
    At zero strength the joint law factors. For :math:`\eta>0`,

    .. math::

        E[(2Y-1)a\mid Z_i] = \frac{\eta}{k}\sum_{j=1}^{k} a_{ij}^2.

    This quantity is positive wherever scores vary. Distinct contexts and equal
    scores for identical embeddings within a source make the selected score a
    function of the observed :math:`(X,Z)`.
    """

    def __init__(self, z, x, scores, *, source_ids, candidate_sources):
        """Check source membership, support and ties before freezing the arrays."""
        self.z = _numeric(z, 2, "z")
        self.x = _numeric(x, 3, "x")
        self.scores = _numeric(scores, 2, "scores")
        self.n, self.k = self.scores.shape
        if self.x.shape[:2] != (self.n, self.k) or len(self.z) != self.n:
            raise ValueError("Expected z[n,p], x[n,k,d] and scores[n,k]")
        if len(np.unique(self.z, axis=0)) != self.n:
            raise ValueError("Each source must have a distinct conditioning vector")

        ids = self.source_ids = np.array(source_ids, copy=True)
        parents = self.candidate_sources = np.array(candidate_sources, copy=True)
        if ids.shape != (self.n,) or parents.shape != self.scores.shape:
            raise ValueError("Expected source_ids[n] and candidate_sources[n,k]")
        for keys in (ids, parents):
            if keys.dtype.kind not in "iuUS" or (
                keys.dtype.kind in "US" and not np.char.str_len(np.char.strip(keys)).all()
            ):
                raise ValueError("Source IDs must be integers or nonempty strings")
        if len(np.unique(ids)) != self.n:
            raise ValueError("Source IDs must be unique")
        if not np.array_equal(parents, np.broadcast_to(ids[:, None], parents.shape)):
            raise ValueError("Every candidate must belong to its row's source")

        for group, values in zip(self.x, self.scores, strict=True):
            _, first, index = np.unique(group, axis=0, return_index=True, return_inverse=True)
            if not np.array_equal(values, values[first][index.ravel()]):
                raise ValueError("Identical within-source embeddings must have equal scores")
        ranks = rankdata(self.scores, method="average", axis=1)
        self.a = (2 * ranks - 1 - self.k) / self.k
        if not self.a.any():
            raise ValueError("At least one source must have varying scores")
        for array in (self.z, self.x, self.scores, ids, parents, self.a):
            array.setflags(write=False)

    @classmethod
    def load(cls, path):
        """Load only the five required NPZ arrays. Pickled data are disabled."""
        with np.load(path, allow_pickle=False) as data:
            fields = ("z", "x", "scores", "source_ids", "candidate_sources")
            missing = set(fields).difference(data.files)
            if missing:
                raise ValueError(f"Missing fields: {sorted(missing)}")
            return cls(**{key: data[key] for key in fields})

    def sample(self, eta, *, trial, seed=0):
        """Return X[n,d], binary Y[n] and Z[n,p]. Pair strengths by trial and seed."""
        if isinstance(eta, bool) or not isinstance(eta, Real) or not 0 <= eta <= 1:
            raise ValueError("eta must lie in [0, 1]")
        for value in (seed, trial):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("seed and trial must be nonnegative integers")
        stream = np.random.SeedSequence(int(seed), spawn_key=(int(trial),))
        rng = np.random.default_rng(stream)
        y = rng.integers(2, size=self.n)
        weights = (1 + float(eta) * (2 * y[:, None] - 1) * self.a) / self.k
        cutoffs = np.cumsum(weights, axis=1)[:, :-1]
        chosen = (rng.random((self.n, 1)) >= cutoffs).sum(axis=1)
        return self.x[np.arange(self.n), chosen], y, self.z.copy()

    def draw(self, level, trial):
        """Benchmark callback using the default seed."""
        return self.sample(level, trial=trial)
