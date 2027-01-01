"""Check CLI validation and effective design metadata."""

import json
import sys

import numpy as np
import pytest

import citbench as cb
from citbench.__main__ import main


def invoke(monkeypatch, out, *args):
    """Run the command and return its persisted settings."""
    monkeypatch.setattr(sys, "argv", ["citbench", *args, "--out", str(out)])
    main()
    return json.loads((out / "config.json").read_text())


@pytest.mark.parametrize(
    "args",
    [
        "both --eta .3",
        "type1 --eta .5",
        "power --eta nan",
        "--trials 1001",
        "--workers 0",
        "--seed -1",
        "reproduce --trials 1",
        "plot --eta .5",
        "--panel coco_balanced",
        "--panel unknown",
        "--method citbench:__all__",
        "--bank absent --panel sim384",
        "--method dummy --method dummy",
    ],
)
def test_invalid(monkeypatch, tmp_path, args):
    """Reject incompatible options before any results are written."""
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, out, *args.split())
    assert error.value.code == 2
    assert not out.exists()


def test_type1_default(monkeypatch, tmp_path):
    """Record only the null level for a Type I run."""
    config = invoke(monkeypatch, tmp_path / "run", "type1", "--trials", "1")
    assert config["eta"] == 0 and config["levels"] == {"type1": 0}
    assert config["methods"] == ["ridge_gcm"]


def test_dummy_stream(monkeypatch, tmp_path):
    """Match the short dummy name to the Python API stream."""
    out = tmp_path / "run"
    config = invoke(
        monkeypatch,
        out,
        "--method",
        "dummy",
        "--method",
        "citbench:dummy",
        "--trials",
        "3",
        "--seed",
        "17",
    )
    assert config["methods"] == ["dummy", "citbench:dummy"]
    expected = cb.type1(cb.dummy, trials=3, seed=17).pvalues[:, 0]
    for metric in ("type1", "power"):
        with np.load(out / f"{metric}.npz") as data:
            np.testing.assert_array_equal(data["pvalues"][:, 0], expected)


def test_bank(monkeypatch, tmp_path):
    """Keep a user bank distinct from the simulated panels."""
    source = tmp_path / "bank.npz"
    np.savez(
        source,
        z=[[0], [1]],
        x=[[[0], [1]], [[2], [3]]],
        scores=[[0, 1], [0, 1]],
        source_ids=[0, 1],
        candidate_sources=[[0, 0], [1, 1]],
    )
    config = invoke(
        monkeypatch,
        tmp_path / "run",
        "--bank",
        str(source),
        "--method",
        "dummy",
        "--trials",
        "2",
        "--eta",
        ".3",
        "--seed",
        "4",
    )
    assert config["schema_version"] == 1
    assert config["panel"] is None and config["mechanism"] == "candidate_bank"
    assert config["levels"] == {"type1": 0, "power": 0.3}
    assert config["data_seed"] == 0 and config["seed"] == 4
    assert config["n"] == 2 and len(config["input_sha256"]) == 64


def test_progress_cli(monkeypatch, capsys):
    """Keep redirected result CSV free of progress messages."""
    for flag in ("--progress", "--no-progress"):
        monkeypatch.setattr(
            sys, "argv", ["citbench", "type1", "--method", "dummy", "--trials", "4", flag]
        )
        main()
        capture = capsys.readouterr()
        assert "Type I error" not in capture.out and "dummy" in capture.out
        assert ("4/4" in capture.err) == (flag == "--progress")
