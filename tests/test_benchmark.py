"""Regression tests for external adapters, paired decisions and reproducibility."""

import numpy as np
import pytest
import citbench as cb
from citbench import continuous, reference
from citbench.examples import ridge_gcm


def test_separate():
    """Never draw alternatives for a null run or the null for a power run."""
    calls = []

    def draw(level, trial):
        """Record the law used for each dataset."""
        calls.append(level)
        return cb.sample("sim384", "direction", level, trial=trial)

    assert "type_i_error" in cb.type1(ridge_gcm, draw=draw, trials=2).summary()[0]
    assert calls == [0, 0]
    assert "power" in cb.power(ridge_gcm, draw=draw, eta=0.5, trials=2).summary()[0]
    assert calls == [0, 0, 0.5, 0.5]
    with pytest.raises(ValueError):
        cb.power(ridge_gcm, draw=draw, eta=0, trials=1)
    for p in (None, True, -1.0, np.nan, 1.01):
        with pytest.raises((TypeError, ValueError)):
            cb.type1(lambda x, y, z: p, draw=draw, trials=1)


def test_parallel(tmp_path):
    """Match the serial trial streams and the full-grid computations."""

    def random_test(x, y, z, rng):
        """Expose the assigned stream for a deterministic regression test."""
        return rng.random()

    a = cb.compare(random_test, trials=5)
    b = cb.compare({"other": ridge_gcm, "random_test": random_test}, trials=5, workers=2)
    np.testing.assert_array_equal(a.evaluation.pvalues[:, 0], b.evaluation.pvalues[:, 1])
    assert len(a.differences("random_test")) == 6
    assert continuous.run("sim384", tmp_path / "one", phase="demo") == continuous.run(
        "sim384", tmp_path / "two", phase="demo", workers=2
    )
    assert continuous.replay("sim384", tmp_path / "two", phase="demo") == continuous.replay(
        "sim384", tmp_path / "one", phase="demo"
    )


def test_reference():
    """Detect incomplete decision sets or accidental cross-design comparisons."""
    assert len(reference.rates()) == 660
    assert len(reference.paired()) == 1008
    assert len(cb.compare(panel="coco_balanced").rows) == 55
    with pytest.raises(ValueError):
        cb.compare(ridge_gcm, panel="coco_balanced")
    with pytest.raises(ValueError):
        cb.compare(ridge_gcm, panel="sim384", eta=0.3)


def test_sample():
    """Check single-cell observations against the unabridged paired sampler."""
    for panel in ("sim384", "sim1024"):
        grid = continuous.one(panel, "main", 0, None)
        for i, mechanism in enumerate(continuous.MECH):
            for j, eta in enumerate(continuous.LEVELS):
                x, y, z = cb.sample(panel, mechanism, eta)
                mean = np.tanh(z @ ((-1.0) ** np.arange(z.shape[1])) / np.sqrt(z.shape[1]))
                np.testing.assert_array_equal((x - z).argmax(1), grid["selected"][i, j])
                np.testing.assert_allclose(y - mean, grid["residual"][i, j], atol=1e-14)
                result = cb.compare(panel=panel, mechanism=mechanism, eta=eta, trials=1)
                np.testing.assert_array_equal(result.decisions[0], grid["count"][i, j] <= 10)


def test_plots(tmp_path):
    """Export all three diagnostics from the reference test ranks."""
    out = cb.plot(out=tmp_path / "figures")
    assert (out / "index.html").is_file()
    assert {p.name for p in out.iterdir()} == {"index.html"} | {
        f"{kind}.{ext}"
        for kind in ("histogram", "calibration", "power")
        for ext in ("csv", "pdf", "png", "svg")
    }
    with pytest.raises(FileExistsError):
        cb.plot(out=out)


def test_probe():
    """Check reference streams and consistency across worker counts."""
    from citbench.repro import self_test

    report = self_test()
    assert report["status"] in ("pass", "drift")
    assert report["checks"]["decisions_parallel"]
