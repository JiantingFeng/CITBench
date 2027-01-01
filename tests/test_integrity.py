"""Regression cases for numerical failures and adapter isolation."""

import numpy as np
import pytest
import citbench as cb
from citbench.plots import reference
from citbench.statistics import _kernel


def test_kci_units_and_constant_response():
    """Changing units of either variable must preserve the reference comparison."""
    rng = np.random.default_rng(55)
    z = rng.normal(size=(50, 12))
    x = rng.normal(size=(50, 2))
    y = rng.normal(size=50)
    np.testing.assert_allclose(_kernel(x), _kernel(x * 1e-8))
    np.testing.assert_allclose(_kernel(x), _kernel(x + 1e6), atol=1e-9)
    gamma = cb.test(cb.kci, "gamma")
    assert gamma(x, y, z) == pytest.approx(gamma(x * 1e-8, y, z), abs=1e-8)
    assert gamma(x, np.ones(len(y)), z) == 1.0
    assert cb.test(cb.kci, "spectral")(x, np.ones(len(y)), z, rng=rng) == 1.0

    def rank(scale):
        """Keep observed and resampled responses in the same units."""
        method = cb.test(cb.kci, "crt", sample_y=lambda z, r: scale * r.normal(size=len(z)))
        return method(x, y * scale, z, rng=np.random.default_rng(75))

    assert rank(1.0) == rank(1e-9) == 0.865


def test_crt_isolates_mutation():
    """A modifying adapter cannot alter an input or contaminate the next draw."""
    x = np.ones((10, 2))
    z = x.copy()
    y = np.arange(10)

    def sampler(z, rng):
        assert np.all(z == 1)
        z[:] = 0
        return np.arange(len(z))

    def statistic(x, y, z):
        assert np.all(x == 1) and np.all(z == 1)
        x[:] = 0
        y[:] = 0
        return 0.0

    assert (
        cb.test(statistic, "crt", sample_y=sampler, draws=2)(x, y, z, rng=np.random.default_rng(3))
        == 1.0
    )
    assert np.all(x == 1) and np.all(z == 1)
    np.testing.assert_array_equal(y, np.arange(10))


def test_invalid_values_and_shapes():
    """Invalid observations, levels and p-values must not inflate denominators."""
    for values in ([[np.nan]], [[1.2]], [[False]], [[0.1, 0.2]], []):
        with pytest.raises(ValueError):
            cb.Evaluation(("test",), 0, 0.05, 10, 0, np.array(values))
    with pytest.raises(ValueError):
        cb.type1(lambda x, y, z: np.array(False), trials=1)
    with pytest.raises(ValueError):
        cb.power(cb.dummy, eta=True, trials=1)
    with pytest.raises(ValueError):
        cb.type1(cb.dummy, draw=lambda eta, r: ([np.nan], [1], [[1]]), trials=1)
    with pytest.raises(ValueError):
        cb.ridge_score(np.ones((8, 3)), np.ones((8, 2)), np.ones((8, 4)))


def test_plot_provenance(tmp_path):
    """Honor a non-default design and reject mixed panels."""
    a = reference("sim1024", "amplitude")
    assert a[0].design == "sim1024 / amplitude"
    with pytest.raises(ValueError):
        cb.plot([a[0], reference()[1]], tmp_path / "mixed")
    html = (cb.plot(a, tmp_path / "plots") / "index.html").read_text()
    assert "sim1024 / amplitude" in html and "sim384 / direction" not in html
