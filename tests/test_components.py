"""Public class and function APIs must agree on the same trial streams."""

import numpy as np
import pytest
import citbench as cb
from citbench.examples import Reflection


class Count(cb.Statistic):
    """Count sign-label matches in the reflection design."""

    def compute(self, x, y, z):
        """Return the count and the number of trials in its binomial law."""
        return int(((np.sum(x * z, axis=1) > 0) == y).sum()), len(y)


class Exact(cb.Calibration):
    """Two-sided binomial reference for fair-label matches."""

    def pvalue(self, result, *, rng):
        """Evaluate the exact null without simulation."""
        from scipy.stats import binomtest

        return binomtest(*result, p=0.5).pvalue


@pytest.mark.parametrize("base", [cb.Dataset, cb.Statistic, cb.Calibration])
def test_abstract(base):
    """Missing implementation hooks fail at construction time."""
    with pytest.raises(TypeError):
        base()


def test_composition():
    """Allow a class, function, or a mixture without changing the answer."""
    data = Reflection()
    score, rule = Count(), Exact()
    combined = cb.test(score, rule)
    assert isinstance(combined, cb.Test)
    assert combined.statistic is score and combined.calibration is rule
    methods = {
        "classes": combined,
        "functions": cb.Test(score.compute, rule.pvalue),
        "mixed": cb.test(score, rule.pvalue),
    }
    for run, opts in [(cb.type1, {}), (cb.power, {"eta": 0.25})]:
        p = run(methods, draw=data, trials=10, workers=2, **opts).pvalues
        expected = [combined(*data.draw(opts.get("eta", 0), i)) for i in range(10)]
        for col in p.T:
            np.testing.assert_array_equal(col, expected)
    with pytest.raises(TypeError):
        cb.test(Count, Exact)


def test_randomized_class():
    """Pass the worker-independent method generator to custom calibration."""

    class Uniform(cb.Calibration):
        def pvalue(self, result, *, rng):
            return rng.random()

    method = cb.Test(Count(), Uniform())
    a = cb.type1({"a": method}, draw=Reflection(), trials=7, seed=42)
    b = cb.type1({"a": cb.dummy}, draw=Reflection().draw, trials=7, seed=42, workers=2)
    np.testing.assert_array_equal(a.pvalues, b.pvalues)
    assert issubclass(cb.CandidateBank, cb.Dataset)


def test_progress_is_optional_and_ordered(capsys):
    """Progress must not change RNG streams, trial order or standard output."""
    data = Reflection()
    quiet = cb.type1(cb.dummy, draw=data, trials=260, progress=False)
    assert capsys.readouterr().err == ""
    loud = cb.type1(cb.dummy, draw=data, trials=260, workers=3, progress=True)
    output = capsys.readouterr()
    assert not output.out and "Type I error" in output.err and "260/260" in output.err
    np.testing.assert_array_equal(quiet.pvalues, loud.pvalues)
    cb.compare(cb.dummy, trials=5, eta=0.25, progress=True)
    output = capsys.readouterr()
    assert not output.out and "Power (eta=0.25)" in output.err and "5/5" in output.err
