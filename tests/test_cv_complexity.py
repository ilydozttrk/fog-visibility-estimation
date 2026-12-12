"""Tests for Section 9.4 (Pareto, recommendation rule, timing helper; no GPU needed)."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation import cv_complexity as c
from src.models.cv_candidates import CandidateModel, get_candidate


def test_pareto_front():
    mae = np.array([10, 12, 9, 15, 9])
    cost = np.array([5, 3, 8, 1, 9])
    # (9, 9) is dominated by (9, 8); others are on the front
    assert c.pareto_front(mae, cost).tolist() == [True, True, True, True, False]


def test_pareto_ties_are_kept():
    assert c.pareto_front([1, 1], [2, 2]).tolist() == [True, True]


def _table():
    return pd.DataFrame({
        "candidate": ["A", "B", "C", "D"],
        "gpu_mean_ms": [10.0, 10.4, 12.0, 5.0],
        "total_parameters": [300, 100, 50, 10],
    })


def test_recommend_within_five_percent_prefers_fewer_parameters():
    rec = c.recommend(_table(), ["A", "B", "C"])           # D is not in the best set
    assert rec["candidate"] == "B"
    assert rec["within_5_percent"] == ["A", "B"]
    assert rec["fastest_in_best_set_ms"] == 10.0


def test_recommend_single_fastest():
    rec = c.recommend(_table(), ["A", "C"])
    assert rec["candidate"] == "A"


def test_time_model_counts_and_positive():
    model = torch.nn.Linear(4, 1).eval()
    times = c.time_model(model, torch.zeros(1, 4), warmup=2, timed=5)
    assert times.shape == (5,) and (times > 0).all()


@pytest.mark.parametrize("cid", ["B-VGG16", "P5", "B-R18+CA@L"])
def test_parameter_counts_match_candidates_csv(cid):
    if not c.CANDIDATES_CSV.exists():
        pytest.skip("candidates.csv not available")
    row = pd.read_csv(c.CANDIDATES_CSV).set_index("candidate_id").loc[cid]
    counts = c.parameter_counts(CandidateModel(get_candidate(cid), pretrained=False))
    assert counts["total"] == row["total_parameters"]
    assert counts["trainable"] == row["trainable_parameters"]


def test_summarise_and_analyze():
    timing = pd.DataFrame({
        "candidate": ["A"] * 4 + ["B"] * 4, "round": [1, 1, 2, 2] * 2,
        "ms": [1.0, 1.0, 1.2, 1.2, 2.0, 2.0, 2.0, 2.0],
        "total_parameters": [10] * 4 + [20] * 4, "trainable_parameters": [1] * 4 + [2] * 4,
    })
    summary = c.summarise_timing(timing).set_index("candidate")
    assert summary.loc["A", "gpu_mean_ms"] == pytest.approx(1.1)
    assert summary.loc["A", "round_difference_pct"] == pytest.approx(20.0)
    candidates = pd.DataFrame({"candidate_id": ["A", "B"], "round": [1, 1], "oof_mae_m": [50.0, 40.0],
                               "total_parameters": [10, 20], "trainable_parameters": [1, 2],
                               "median_best_epoch": [30, 40]})
    result, table = c.analyze(timing, candidates, ["A", "B"], "B")
    assert result["parameter_check"]["passed"]
    assert set(result["pareto_time"]) == {"A", "B"}
    assert result["recommendation"]["candidate"] == "A"
    assert table.loc[table["candidate"] == "B", "oof_mae_mor_m"].item() == pytest.approx(40 * 0.7658)


# --- supplementary stability measurement (Section 13 row 12.12.2026) ---

def test_round_orders_are_permutations_and_reproducible():
    ids = ["A", "B", "C", "D", "E"]
    orders = c.round_orders(ids, rounds=3, seed=42)
    assert len(orders) == 3 and all(sorted(o) == ids for o in orders)
    assert orders == c.round_orders(ids, rounds=3, seed=42)
    assert len({tuple(o) for o in orders}) > 1


def test_analyze_supplementary():
    inter = pd.DataFrame({
        "candidate": ["B-VGG11"] * 4 + ["B-R18"] * 4, "round": [1, 1, 2, 2] * 2,
        "position": 0, "call": [0, 1] * 4,
        "ms": [7.0, 7.0, 7.2, 7.2, 6.0, 6.0, 12.0, 12.0],
    })
    tp = pd.DataFrame({
        "candidate": ["B-VGG11"] * 2 + ["B-R18"] * 2, "round": [1, 2, 1, 2], "batch_index": 0,
        "batch_ms": [100.0, 100.0, np.nan, np.nan], "images_per_s": [320.0, 336.0, np.nan, np.nan],
        "measured": [True, True, False, False],
    })
    primary = pd.DataFrame({"candidate": ["B-VGG11", "B-R18"], "gpu_mean_ms": [7.0, 8.0],
                            "round_difference_pct": [4.0, -47.0]})
    result, table = c.analyze_supplementary(inter, tp, primary)
    t = table.set_index("candidate")
    assert t.loc["B-VGG11", "b1_stable"] and not t.loc["B-R18", "b1_stable"]
    assert t.loc["B-VGG11", "family"] == "VGG" and t.loc["B-R18", "family"] == "resnet18"
    assert t.loc["B-VGG11", "b32_round_difference_pct"] == pytest.approx(5.0)
    assert result["b32_not_measured"] == ["B-R18"]
    assert result["stable_total"] == 1
    assert c.family("P7") == "P5-P7"
