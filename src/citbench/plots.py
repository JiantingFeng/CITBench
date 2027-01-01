"""Monochrome CI diagnostics from trial p-values, with reproducible source tables."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .benchmark import Evaluation
from hashlib import sha256
from .compare import HERE, RANKS
from .continuous import MECH, LEVELS, TESTS


def reference(panel="sim384", mechanism="direction", methods=("rank_sign", "rank_size")):
    """Read the 200-column CRT ranks as discrete p-values for one continuous panel."""
    file = HERE / "ranks.npz"
    if sha256(file.read_bytes()).hexdigest() != RANKS:
        raise ValueError("Continuous rank checksum mismatch")
    with np.load(file, allow_pickle=False) as f:
        p = f[panel][:, MECH.index(mechanism)].astype(float) / 200
    cols = [TESTS.index(m) for m in methods]
    return [
        Evaluation(
            tuple(methods), eta, 0.05, 128, None, p[:, j, :][:, cols], f"{panel} / {mechanism}"
        )
        for j, eta in enumerate(LEVELS)
    ]


def _estimate(p, alpha):
    """Compute rejection proportion and pointwise exact 95% binomial interval."""
    count = int((p <= alpha).sum())
    ci = binomtest(count, len(p)).proportion_ci()
    return count / len(p), ci.low, ci.high


def plot(results=None, out="figures", *, design=None):
    """Export interactive HTML and static PDF, SVG, PNG and CSV diagnostics.

    Supply a null Evaluation followed by positive-strength Evaluations on the
    same design. The default compares two archived continuous-panel rank tests.
    """
    import matplotlib as mpl
    from matplotlib import pyplot as plt

    data = reference() if results is None else list(results)
    if len(data) < 2 or data[0].eta != 0 or min(np.diff([r.eta for r in data])) <= 0:
        raise ValueError("Start with a null evaluation, then increasing alternatives")
    base = data[0]
    if any(r.design != base.design for r in data):
        raise ValueError("Do not combine different designs in one curve")
    design = design or base.design or "Custom design"
    if len(set(base.methods)) != len(base.methods) or not 1 <= len(base.methods) <= 4:
        raise ValueError("Select one to four distinct methods per plot")
    for r in data:
        if (r.n, r.alpha, r.methods, r.pvalues.shape) != (
            base.n,
            base.alpha,
            base.methods,
            base.pvalues.shape,
        ):
            raise ValueError("Match sample size, level, methods and trial counts")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    style = {
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "citbench",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1,
    }
    chart = dict(
        names=base.methods, design=design, n=base.n, trials=len(base.pvalues), alpha=base.alpha
    )
    with mpl.rc_context(style):
        for kind in ("histogram", "calibration", "power"):
            fig, ax = plt.subplots(figsize=(414 / 72, 3.65))
            fig.subplots_adjust(left=0.14, right=0.96, top=0.81, bottom=0.25)
            rows = []
            for j, name in enumerate(base.methods):
                p = base.pvalues[:, j]
                if kind == "histogram":
                    # Right-closed bins include p=1. Zero goes in the first bin.
                    bins = np.arange(1, 11) / 10
                    counts = np.bincount(np.searchsorted(bins, p), minlength=10)
                    width = 0.084 / len(base.methods)
                    ax.bar(
                        bins - 0.05 + (j - (len(base.methods) - 1) / 2) * width,
                        counts / len(p),
                        width=width,
                        color="white",
                        edgecolor="black",
                        linewidth=0.8,
                        hatch=("", "///", "...", "xxx")[j],
                        label=name,
                    )
                    rows.extend((name, x, y / len(p), "", "") for x, y in zip(bins, counts))
                    continue
                if kind == "calibration":
                    x = sorted(set([0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, base.alpha]))
                    stats = [_estimate(p, a) for a in x]
                else:
                    x = [r.eta for r in data[1:]]
                    stats = [_estimate(r.pvalues[:, j], base.alpha) for r in data[1:]]
                y, lo, hi = np.asarray(stats).T
                rows.extend((name, t, *s) for t, s in zip(x, stats))
                ax.errorbar(
                    x,
                    y,
                    yerr=np.vstack((y - lo, hi - y)),
                    label=name,
                    color="black",
                    linestyle=("-", "--", ":", "-.")[j],
                    marker="os^D"[j],
                    ms=4,
                    mfc="white" if j % 2 == 0 else "black",
                    capsize=2,
                )
            if kind == "histogram":
                ax.axhline(0.1, ls=":", color=".3")
                ax.set(xlim=(0, 1), xlabel="Null p-value", ylabel="Fraction of datasets")
            elif kind == "calibration":
                ax.plot([0, max(x)], [0, max(x)], ls=":", color=".4")
                ax.set(xlabel="Nominal level", ylabel="Empirical Type I error", ylim=(0, None))
            else:
                ax.axhline(base.alpha, ls=":", color=".4")
                ax.set(
                    xticks=x,
                    xlabel="Alternative strength",
                    ylabel="Empirical power",
                    ylim=(-0.02, 1.02),
                )
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8)
            note = (
                "Dotted line: uniform bin mass"
                if kind == "histogram"
                else "Pointwise 95% binomial intervals"
            )
            fig.text(
                0.5,
                0.085,
                f"{design}    n = {base.n}    {len(base.pvalues):,} datasets per cell",
                ha="center",
                fontsize=8,
            )
            fig.text(
                0.5,
                0.036,
                f"{note}    nominal level = {base.alpha:g}" if kind == "power" else note,
                ha="center",
                fontsize=8,
            )
            for ext in ("pdf", "svg", "png"):
                fig.savefig(out / f"{kind}.{ext}", dpi=320)
            plt.close(fig)
            # Cairo embeds OpenType CFF fonts without a TrueType wrapper.
            import shutil, subprocess

            if shutil.which("inkscape"):
                subprocess.run(
                    [
                        "inkscape",
                        str((out / f"{kind}.svg").resolve()),
                        "--export-filename=" + str((out / f"{kind}.pdf").resolve()),
                    ],
                    check=True,
                    capture_output=True,
                )
            with (out / f"{kind}.csv").open("x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "method",
                        {"histogram": "bin_upper", "calibration": "alpha", "power": "eta"}[kind],
                        "fraction",
                        "lo",
                        "hi",
                    ]
                )
                writer.writerows(rows)
            chart[kind] = rows
    import json

    payload = json.dumps(chart, allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "chart.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(
        template.replace("__CITBENCH_DATA__", payload), encoding="utf-8"
    )
    return out
