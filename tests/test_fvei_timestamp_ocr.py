"""Tests for src/evaluation/fvei_timestamp_ocr.py (no FVEI data needed)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import fvei_timestamp_ocr as ocr


def _glyph(digit: int) -> np.ndarray:
    """A distinct synthetic white-on-dark glyph with a black outline."""

    cell = np.full((ocr.CELL_BOTTOM - ocr.CELL_TOP, ocr.CELL_WIDTH), 120.0)
    rng = np.random.default_rng(digit)
    for _ in range(6):
        y, x = rng.integers(4, cell.shape[0] - 6), rng.integers(4, cell.shape[1] - 6)
        cell[y - 2:y + 3, x - 2:x + 3] = 20.0
        cell[y - 1:y + 2, x - 1:x + 2] = 250.0
    return cell


def _frame(text: str) -> np.ndarray:
    frame = np.full((ocr.FRAME_SIZE[1], ocr.FRAME_SIZE[0]), 120.0, dtype=np.float32)
    digits = [int(c) for c in text if c.isdigit()]
    for start, d in zip(ocr.DIGIT_STARTS, digits):
        frame[ocr.CELL_TOP:ocr.CELL_BOTTOM, start:start + ocr.CELL_WIDTH] = _glyph(d)
    return frame


def test_cells_do_not_overlap_and_fit_the_frame():
    starts = ocr.DIGIT_STARTS
    assert len(starts) == 14
    assert all(b - a >= ocr.CELL_WIDTH for a, b in zip(starts, starts[1:]))
    assert starts[-1] + ocr.CELL_WIDTH <= ocr.FRAME_SIZE[0]


def test_extract_cells_rejects_wrong_frame_size():
    with pytest.raises(ValueError):
        ocr.extract_cells(np.zeros((100, 100)))


def test_reads_synthetic_stamp():
    texts = ["2019-09-24 16:00:57", "2020-03-18 23:41:06", "2019-12-05 08:09:57"]
    feats = [ocr.cell_features(ocr.extract_cells(_frame(t))) for t in texts]
    digits = np.array([[int(c) for c in t if c.isdigit()] for t in texts])
    templates = ocr.build_templates(np.concatenate(feats), digits.ravel())

    target = "2020-11-30 19:27:48"
    pred, margin = ocr.classify(ocr.cell_features(ocr.extract_cells(_frame(target))), templates)
    assert ocr.digits_to_text(pred) == target
    assert (margin > 0).all()


def test_build_templates_needs_every_digit():
    feats = np.random.default_rng(0).normal(size=(9, 10))
    with pytest.raises(ValueError, match="digit 9"):
        ocr.build_templates(feats, np.arange(9))


@pytest.mark.parametrize("raw, expected", [
    ("2019-09-24 16:00:57", "2019-09-24 16:00:57"),
    ("20190924160057", "2019-09-24 16:00:57"),
    ("2019/09/24 16.00.57", "2019-09-24 16:00:57"),
    ("2019-09-24 16:00", None),
    ("", None),
    (None, None),
    (float("nan"), None),
])
def test_normalise_timestamp(raw, expected):
    assert ocr.normalise_timestamp(raw) == expected


def test_is_valid_datetime():
    assert ocr.is_valid_datetime("2019-02-28 23:59:59")
    assert not ocr.is_valid_datetime("2019-02-30 10:00:00")
    assert not ocr.is_valid_datetime("2019-13-01 10:00:00")


def _key(n=100):
    return pd.DataFrame({
        "sample_id": [f"#{i + 1:03d}" for i in range(n)],
        "zip_member": [f"f{i}.jpg" for i in range(n)],
        "ocr_timestamp": ["2019-09-24 16:00:57"] * n,
    })


def test_score_passes_at_95_percent():
    key = _key()
    manual = key[["sample_id"]].copy()
    manual["manual_timestamp"] = "20190924160057"
    manual.loc[:4, "manual_timestamp"] = "2019-09-24 16:00:58"   # 5 wrong
    result = ocr.score_check(manual, key)
    assert result["n_correct"] == 95
    assert result["accuracy"] == 0.95
    assert result["passed"] is True
    assert result["date_only_accuracy"] == 1.0
    assert result["mismatched_sample_ids"] == ["#001", "#002", "#003", "#004", "#005"]


def test_score_fails_below_95_percent():
    key = _key()
    manual = key[["sample_id"]].copy()
    manual["manual_timestamp"] = "2019-09-24 16:00:57"
    manual.loc[:5, "manual_timestamp"] = "2019-09-25 16:00:57"   # 6 wrong, date differs
    result = ocr.score_check(manual, key)
    assert result["accuracy"] == 0.94
    assert result["passed"] is False
    assert result["date_only_accuracy"] == 0.94


def test_score_rejects_incomplete_check():
    key = _key()
    manual = key[["sample_id"]].copy()
    manual["manual_timestamp"] = "2019-09-24 16:00:57"
    manual.loc[3, "manual_timestamp"] = ""
    with pytest.raises(ValueError, match="#004"):
        ocr.score_check(manual, key)


def test_wilson_interval_contains_estimate():
    low, high = ocr.wilson_interval(95, 100)
    assert low < 0.95 < high
    assert 0.88 < low < 0.90
