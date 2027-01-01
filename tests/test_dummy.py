"""Regression checks for the data-independent control."""

import numpy as np
import citbench as cb


def test_dummy_draws():
    """Consume exactly one uniform draw per call and ignore all data."""
    rng = np.random.default_rng(90)
    actual = [cb.dummy(None, None, None, rng=rng) for _ in range(30)]
    np.testing.assert_array_equal(actual, np.random.default_rng(90).random(30))


def test_dummy_pairing():
    """Pair the same method stream across strengths, order and worker counts."""
    opts = dict(trials=12, seed=42)
    null = cb.type1(cb.dummy, **opts)
    alt = cb.power({"another": cb.dummy, "dummy": cb.dummy}, eta=0.5, workers=2, **opts)
    np.testing.assert_array_equal(null.pvalues[:, 0], alt.pvalues[:, 1])
    assert not np.array_equal(null.pvalues[:, 0], alt.pvalues[:, 0])
    assert null.summary()[0]["type_i_error"] == alt.summary()[1]["power"]
    assert "dummy" not in [row["method"] for row in cb.compare().rows]
