import numpy as np
import pytest

from citbench.candidates import CandidateBank


@pytest.fixture
def fields():
    """Check the candidate bank contract on a fixed input."""
    return dict(
        z=np.eye(2),
        x=np.array([[[1], [1], [2]], [[3], [4], [5]]]),
        scores=np.array([[0, 0, 1], [1, 1, 1]]),
        source_ids=["a", "b"],
        candidate_sources=[["a"] * 3, ["b"] * 3],
    )


def test_midrank_and_pairing(fields, tmp_path):
    """Check the candidate bank contract on a fixed input."""
    path = tmp_path / "data.npz"
    np.savez(path, **fields, provenance="test")
    bank = CandidateBank.load(path)
    np.testing.assert_allclose(bank.a, [[-1 / 3, -1 / 3, 2 / 3], [0, 0, 0]])
    x, y, z = bank.sample(0, trial=9)
    x1, y1, z1 = bank.draw(1, 9)
    np.testing.assert_array_equal(y, y1)
    np.testing.assert_array_equal(z, z1)
    np.testing.assert_array_equal(x[1], x1[1])
    np.testing.assert_array_equal(x, bank.draw(0, 9)[0])
    assert x.shape == (2, 1) and y.shape == (2,) and z.shape == (2, 2)


@pytest.mark.parametrize(
    "key,value",
    [
        ("source_ids", ["a", "a"]),
        ("candidate_sources", [["a", "b", "a"], ["b"] * 3]),
        ("scores", [[0, 1, 2], [0, 1, 2]]),
        ("scores", [[0] * 3, [1] * 3]),
        ("scores", [[0, 0, np.nan], [1] * 3]),
        ("z", [[1, 2], [1, 2]]),
        ("x", np.ones((2, 2, 2))),
    ],
)
def test_invalid_inputs(fields, key, value):
    """Check the candidate bank contract on a fixed input."""
    with pytest.raises(ValueError):
        CandidateBank(**{**fields, key: value})


@pytest.mark.parametrize("eta,trial", [(-1, 1), (1.1, 0), (np.nan, 2), (1, -1), (0, 0.5)])
def test_invalid_draw(fields, eta, trial):
    """Check the candidate bank contract on a fixed input."""
    with pytest.raises(ValueError):
        CandidateBank(**fields).sample(eta, trial=trial)
