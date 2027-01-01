"""Joint summaries from paired trial arrays, with fixed multiplicity families."""

import numpy as np
from scipy.stats import beta
from ._design import N, K, TESTS, MECH, LEVELS


def cp(x, n, alpha):
    """Compute a two-sided Clopper–Pearson interval with error probability alpha."""
    return (
        0.0 if x == 0 else beta.ppf(alpha / 2, x, n - x + 1),
        1.0 if x == n else beta.isf(alpha / 2, x + 1, n - x),
    )


def summarize(info, panel):
    """Validate paired trial arrays and tabulate rates, contrasts and moments."""
    n = len(info["count"])
    c = info["count"]
    assert c.shape == (n, 6, 4, 6) and np.all((c > 0) & (c <= K))
    assert np.all(c[:, :, 0, :] == c[:, 0:1, 0, :])
    assert np.all(info["selected"][:, :, 0, :] == info["selected"][:, 0:1, 0, :])
    assert np.max(abs(info["target"][:, :, 0])) < 1e-12
    assert np.max(abs(info["strength"][:, 2] - info["strength"][:, 5])) < 1e-12
    assert np.max(abs(info["target"][:, 2, :, 0] - info["target"][:, 5, :, 1])) < 1e-12
    reject = c <= 10
    rates, contrasts, checks = [], [], []
    for i, m in enumerate(MECH):
        for j, s in enumerate(LEVELS):
            key = dict(panel=panel, mechanism=m, level=s, n=N, reps=n)
            R = reject[:, i, j, :]
            for l, method in enumerate(TESTS):
                x = int(R[:, l].sum())
                lo, hi = cp(x, n, 0.05)
                slo, shi = cp(x, n, 0.05 / 576)
                rates.append(
                    dict(
                        **key,
                        method=method,
                        count=x,
                        rate=x / n,
                        se=np.sqrt((x / n) * (1 - x / n) / n),
                        lo=lo,
                        hi=hi,
                        sim_lo=slo,
                        sim_hi=shi,
                    )
                )
            if m in ("direction", "amplitude"):
                u = int((R[:, 2] & ~R[:, 3]).sum())
                v = int((~R[:, 2] & R[:, 3]).sum())
                a, b = cp(u, n, 0.05 / 64)
                d, e = cp(v, n, 0.05 / 64)
                contrasts.append(
                    dict(
                        **key,
                        sign_only=u,
                        size_only=v,
                        sign_less_size=(u - v) / n,
                        lo=a - e,
                        hi=b - d,
                    )
                )
            est = info["estimate"][:, i, j]
            goal = info["target"][:, i, j]
            hw = info["half"][:, i, j]
            error = est - goal
            covered = (abs(error) <= hw).all(1)
            x = int(covered.sum())
            lo, hi = cp(x, n, 0.05)
            for p in range(2):
                checks.append(
                    dict(
                        **key,
                        moment=p + 1,
                        estimate=est[:, p].mean(),
                        target=goal[:, p].mean(),
                        error=error[:, p].mean(),
                        mcse=error[:, p].std(ddof=1) / np.sqrt(n),
                        average_half=hw[:, p].mean(),
                        joint_cover=x,
                        cover_lo=lo,
                        cover_hi=hi,
                        chi2_or_snr=info["strength"][:, i, j].mean(),
                    )
                )
    return {"rates": rates, "paired": contrasts, "moments": checks}
