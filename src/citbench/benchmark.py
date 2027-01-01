"""Independent null and alternative evaluation with matched trial identities."""

from dataclasses import dataclass
from hashlib import sha256
from inspect import signature
from numbers import Integral, Real

import numpy as np
from scipy.stats import binomtest

from ._trials import batches


@dataclass(frozen=True)
class Evaluation:
    """A trial-by-method p-value matrix for one specified data-generating law."""

    methods: tuple
    eta: float
    alpha: float
    n: int
    seed: int | None
    pvalues: np.ndarray
    design: str | None = None

    def __post_init__(self):
        """Reject invalid inputs before counting rejections or drawing curves."""
        if not isinstance(self.n, Integral) or isinstance(self.n, bool) or self.n < 1:
            raise ValueError("n must be a positive integer")
        _check_levels(self.eta, self.alpha)
        a = np.asarray(self.pvalues)
        if (
            not self.methods
            or len(set(self.methods)) != len(self.methods)
            or any(not isinstance(name, str) or not name.strip() for name in self.methods)
        ):
            raise ValueError("Use distinct nonempty method names")
        if (
            a.ndim != 2
            or len(a) == 0
            or a.shape[1] != len(self.methods)
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or not ((0 <= a) & (a <= 1)).all()
        ):
            raise ValueError("Expected a nonempty trial-by-method matrix of p-values in [0,1]")
        values = np.array(a, dtype=float, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "pvalues", values)
        object.__setattr__(self, "methods", tuple(self.methods))

    def summary(self):
        """Return rejection counts, rates and pointwise uncertainty by method."""
        return [
            summarize(name, col <= self.alpha, self.eta, self.alpha, self.n)
            for name, col in zip(self.methods, self.pvalues.T, strict=True)
        ]


def _check_levels(eta, alpha):
    """Validate continuous parameters without treating flags as numbers."""
    if any(
        isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in (eta, alpha)
    ):
        raise ValueError("Supply finite scalar eta and alpha")
    if eta < 0 or not 0 < alpha < 1:
        raise ValueError("Expected eta >= 0 and alpha in (0,1)")


def summarize(name, events, eta, alpha, n):
    """Pointwise exact 95% binomial limits and plug-in Monte Carlo error."""
    trials = len(events)
    count = int(events.sum())
    rate = count / trials
    ci = binomtest(count, trials).proportion_ci()
    metric = "power" if eta else "type_i_error"
    return dict(
        method=name,
        n=n,
        trials=trials,
        alpha=alpha,
        eta=eta,
        count=count,
        mcse=float(np.sqrt(rate * (1 - rate) / trials)),
        lo=ci.low,
        hi=ci.high,
        **{metric: rate},
    )


def type1(methods, *, draw=None, trials=1000, alpha=0.05, seed=0, workers=1, progress=None):
    """Estimate Type I error at alpha using only independent null datasets.

    Pass a test or a mapping of names to tests returning scalar p-values.
    Each receives X, Y, Z and optionally a keyword named rng. The default
    generator uses sim384. A custom draw(0, trial) must satisfy conditional
    independence. The seed controls test randomness. Use workers for thread-safe
    tests. Progress appears for interactive runs lasting over half a second.
    Set progress=True to force display or False to silence it. The returned
    Evaluation stores p-values in trial-by-method order.
    """
    return _evaluate(draw, methods, 0.0, trials, alpha, seed, workers, progress)


def power(methods, *, eta, draw=None, trials=1000, alpha=0.05, seed=0, workers=1, progress=None):
    """Estimate power at the specified positive alternative strength.

    The default direction mechanism allows .25, .5 and 1. Supply a generator
    draw(eta, trial) for other laws. Arguments and return type follow type1.
    Use the same test names, seed and trial indices to pair the two evaluations.
    Set progress=True to show completed datasets or False to disable the bar.
    """
    _check_levels(eta, alpha)
    if eta <= 0:
        raise ValueError("Power requires a positive alternative strength")
    return _evaluate(draw, methods, eta, trials, alpha, seed, workers, progress)


def _evaluate(draw, methods, eta, trials, alpha, seed, workers, progress):
    """Share each draw across tests and assign streams independently of scheduling."""

    _check_levels(eta, alpha)
    if (
        any(isinstance(i, bool) or not isinstance(i, Integral) for i in (trials, workers, seed))
        or seed < 0
    ):
        raise ValueError("Trials, workers and seed must be nonnegative integers")
    design = "sim384 / direction" if draw is None else None
    if draw is None:
        if trials > 1000 or eta not in (0, 0.25, 0.5, 1):
            raise ValueError(
                "Default simulation supports at most 1000 trials and strengths 0, .25, .5 or 1"
            )
        from .continuous import sample

        def draw(level, trial):
            """Use the fixed 384-dimensional simulation by default."""
            return sample("sim384", "direction", level, trial=trial)

    if callable(methods):
        methods = {getattr(methods, "__name__", "custom"): methods}
    names = tuple(methods)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Method names must be nonempty strings")
    if not names or trials < 1 or not 0 < alpha < 1 or workers < 1:
        raise ValueError("Supply methods, positive trials and workers, and alpha in (0,1)")
    streams = [int.from_bytes(sha256(name.encode()).digest()[:8], "big") for name in names]
    stochastic = ["rng" in signature(methods[name]).parameters for name in names]

    def trial(r):
        """Evaluate all methods on private copies of the same trial."""
        x, y, z = map(np.asarray, draw(eta, r))
        if (
            not x.ndim
            or not y.ndim
            or z.ndim != 2
            or not len(z)
            or not z.shape[1]
            or any(len(a) != len(z) for a in (x, y))
        ):
            raise ValueError("Supply X and Y aligned with the complete Z matrix")
        if any(a.dtype.kind in "fc" and not np.isfinite(a).all() for a in (x, y, z)):
            raise ValueError(f"Nonfinite data in trial {r}")
        values = []
        for j, name in enumerate(names):
            kw = {"rng": np.random.default_rng([seed, r, streams[j]])} if stochastic[j] else {}
            p = methods[name](x.copy(), y.copy(), z.copy(), **kw)
            if np.ndim(p) or np.asarray(p).dtype.kind not in "iuf" or not 0 <= p <= 1:
                raise ValueError(f"Invalid p-value from {name}, trial {r}, level {eta}")
            values.append(float(p))
        return len(z), values

    label = f"Power (eta={eta:g})" if eta else "Type I error"
    results = batches(trial, trials, workers, progress, label)
    sizes, values = zip(*(row for _, block in results for row in block))
    if len(set(sizes)) != 1:
        raise ValueError("Keep n fixed across trials")
    pvalues = np.asarray(values)
    return Evaluation(names, eta, alpha, sizes[0], seed, pvalues, design)
