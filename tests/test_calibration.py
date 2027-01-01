"""Tests for standalone statistics, null laws and paired adapters."""

import numpy as np
import pytest
from scipy.stats import chi2, norm
import citbench as cb
from citbench import calibration as cal
from citbench.examples import ridge_gcm


def test_tails():
    """Test a chi-square special case, normal tails, ties and finite resolution."""
    assert cal.gamma(4.0, 3.0, 6.0) == pytest.approx(chi2.sf(4.0, 3))
    assert cal.normal(-2) == pytest.approx(2 * norm.sf(2))
    assert cal.crt(3, [3, 4, 1]) == 0.75
    assert cal.crt(5, [3, 4, 1]) == 0.25
    assert cal.crt(1.0, [1.0 - 1e-13], atol=1e-12) == 1
    for values in ([], [np.nan]):
        with pytest.raises(ValueError):
            cal.crt(1, values)


def test_shared_statistic():
    """Compare the batched CRT with independent statistic calls using identical draws."""
    x, y, z = cb.sample("sim384", "direction", 0.5)
    score = cb.kci(x, y, z)
    np.testing.assert_allclose(score.moments, [score.weights.sum(), 2 * (score.weights**2).sum()])
    assert cb.test(cb.kci, "gamma")(x, y, z) == cal.gamma(score.value, *score.moments)
    assert cb.test(cb.ridge_score, "normal")(x, y, z) == ridge_gcm(x, y, z)

    def sample_y(z, rng):
        """Sample the exact sim384 response null."""
        return np.tanh(z @ ((-1.0) ** np.arange(384)) / np.sqrt(384)) + rng.normal(size=len(z))

    method = cb.test(cb.kci, "crt", sample_y=sample_y, draws=9)
    rng = np.random.default_rng(73)
    null = [cb.kci(x, sample_y(z, rng), z).value for _ in range(9)]
    assert method(x, y, z, rng=np.random.default_rng(73)) == cal.crt(score.value, null, atol=1e-12)
    methods = {"spectral": cb.test(cb.kci, "spectral"), "crt": method}
    a = cb.type1(methods, trials=3)
    b = cb.type1(methods, trials=3, workers=2)
    np.testing.assert_array_equal(a.pvalues, b.pvalues)


def test_incompatible():
    """Do not substitute a sampler or infer null moments from the observed value."""
    with pytest.raises(ValueError):
        cb.test(cb.kci, "crt")
    with pytest.raises(TypeError):
        cb.test(cb.ridge_score, "gamma")(*cb.sample("sim384", "direction", 0))
    with pytest.raises(ValueError):
        cb.test(cb.kci, "spectral")(*cb.sample("sim384", "direction", 0))


def test_custom_and_colliding_names():
    """Keep a named baseline intact and accept user-supplied calibration."""

    def calibrate(value, *, rng):
        """Use the supplied signed statistic and ignore unused randomness."""
        return cal.normal(value)

    custom = cb.test(cb.ridge_score, calibrate)
    data = cb.sample("sim384", "direction", 0)
    assert custom(*data) == ridge_gcm(*data)
    custom.__name__ = "score"
    result = cb.compare(custom, trials=2)
    assert result.rows[-1]["method"] == "new_score"
    assert result.rows[1]["method"] == "score"


def test_embedded_chart(tmp_path):
    """Escape arbitrary adapter names in standalone HTML data."""
    name = "</script><script>throw 1</script>"
    methods = {name: ridge_gcm}
    path = cb.plot(
        [cb.type1(methods, trials=3), cb.power(methods, eta=0.5, trials=3)],
        tmp_path / "interactive",
    )
    html = (path / "index.html").read_text()
    assert name not in html and "__CITBENCH_DATA__" not in html
    assert "Null histogram" in html and "Calibration" in html
