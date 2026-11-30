"""Tests for the primary CV reproducibility check."""

import json

import pytest

from src.evaluation.cv_reproducibility import compare_runs, summarise


def _write(root, cid, fold, seed, val, epoch, checkpoint=False):
    run = root / cid / f"fold_{fold}" / f"seed_{seed}"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "candidate_id": cid, "best_validation_mae_m": val, "best_epoch": epoch,
        "checkpoint_saved": checkpoint,
    }))
    if checkpoint:
        (run / "trainable.pth").write_bytes(b"x")


def test_compare_and_summarise(tmp_path):
    original, repeat = tmp_path / "o", tmp_path / "r"
    for cid, val in (("A", 10.0), ("B", 20.0)):
        for fold in (0, 1):
            _write(original, cid, fold, 42, val, 5)
    _write(repeat, "A", 0, 42, 10.0, 5, checkpoint=True)
    _write(repeat, "A", 1, 42, 10.5, 6, checkpoint=True)
    _write(repeat, "B", 0, 42, 20.0, 5, checkpoint=True)
    _write(repeat, "B", 1, 42, 20.0, 5)

    summary = summarise(compare_runs(original, repeat), expected_runs=4)
    assert summary["runs_compared"] == 4
    assert summary["checkpoints_saved"] == 3
    assert summary["max_absolute_difference_m"] == pytest.approx(0.5)
    assert summary["identical_validation_mae_runs"] == 3
    assert summary["different_best_epoch_runs"] == 1
    assert summary["winner_original"] == summary["winner_repeat"] == "A"


def test_missing_repeat_fails(tmp_path):
    _write(tmp_path / "o", "A", 0, 42, 10.0, 5)
    (tmp_path / "r").mkdir()
    with pytest.raises(FileNotFoundError):
        compare_runs(tmp_path / "o", tmp_path / "r")
