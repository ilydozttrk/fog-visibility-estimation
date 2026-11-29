"""Tests for the extended-study CV analysis (fake results, no torch training)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cv_analysis import (
    LABEL_EQUIVALENCE,
    LABEL_IMPROVEMENT,
    LABEL_PARTIAL,
    LABEL_UNCLEAR,
    LABEL_WORSENING,
    candidate_table,
    comparison_label,
    compare,
    load_all,
    nested_selection,
    run_analysis,
    synthetic_winner,
    two_sided_page,
    write_markdown,
    per_level_table,
)
from src.models.cv_candidates import ALL_CANDIDATES

SEEDS = (42, 7, 123)
LEVELS = (50, 80, 120, 180, 270, 400, 600, 1000)


def _frame() -> pd.DataFrame:
    """672 fake images: 6 folds x 7 groups x 2 scenes x 8 levels."""

    rows = []
    scene = 0
    for fold in range(6):
        for g in range(7):
            group = f"G{fold * 7 + g + 1}"
            for _ in range(2):
                scene += 1
                for level in LEVELS:
                    rows.append({
                        "filename": f"images/s{scene:03d}_v{level:04d}.png",
                        "scene_key": f"fake_{scene:03d}",
                        "group_id": group,
                        "environment": "fake",
                        "cv_fold": fold,
                        "ground_truth_m": float(level),
                    })
    return pd.DataFrame(rows)


def _write_candidate(root, cid, frame, error_scale, validation, rng, not_converged=False):
    """Fake runs: prediction = truth + noise with the given scale."""

    for k in range(6):
        test = frame[frame["cv_fold"] == k]
        for seed in SEEDS:
            run_dir = root / cid / f"fold_{k}" / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            predictions = test.copy()
            noise = rng.normal(0.0, error_scale, size=len(test))
            predictions["prediction_m"] = predictions["ground_truth_m"] + noise
            predictions["absolute_error_m"] = np.abs(noise)
            predictions.to_csv(run_dir / "test_predictions.csv", index=False)
            summary = {
                "candidate_id": cid,
                "max_epochs": 200,
                "patience": 20,
                "dry_run": False,
                "best_epoch": 200 if not_converged else 50,
                "converged_within_budget": not not_converged,
                "best_validation_mae_m": validation[k],
                "final_gamma": None,
                "parameters": {"total": 1000, "trainable": 100},
            }
            (run_dir / "summary.json").write_text(json.dumps(summary))


@pytest.fixture(scope="module")
def fake_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("primary")
    frame = _frame()
    rng = np.random.default_rng(0)

    for candidate in ALL_CANDIDATES:
        cid = candidate.candidate_id
        if cid == "B-R34+CA@L":
            # Clear winner: lowest validation everywhere, smallest errors.
            scale, validation = 5.0, [10.0] * 6
        elif cid == "P3":
            # Best validation only in fold 2.
            scale, validation = 40.0, [60, 60, 5, 60, 60, 60]
        else:
            scale, validation = 40.0, [50 + rng.random() for _ in range(6)]
        _write_candidate(root, cid, frame, scale, validation, rng,
                         not_converged=(cid == "B-R101"))

    return load_all(root, seeds=SEEDS)


# --- labels (Section 6.4) ----------------------------------------------------

def test_label_improvement_requires_all_three_conditions():
    assert comparison_label(0.01, -9.0, -2.0, 5, 1) == LABEL_IMPROVEMENT
    # Only 4/6 folds -> not an improvement, CI excludes 0 -> partial.
    assert comparison_label(0.01, -9.0, -2.0, 4, 2) == LABEL_PARTIAL


def test_label_worsening():
    assert comparison_label(0.001, 6.0, 12.0, 0, 6) == LABEL_WORSENING


def test_label_equivalence_inside_margin():
    assert comparison_label(0.6, -4.9, 4.9, 3, 3) == LABEL_EQUIVALENCE


def test_label_order_follows_section_6_4():
    # Significant worsening wins even inside the +-5 m margin ...
    assert comparison_label(0.01, 1.0, 4.0, 1, 5) == LABEL_WORSENING
    # ... but with only 4/6 folds, equivalence comes before partial evidence.
    assert comparison_label(0.01, 1.0, 4.0, 2, 4) == LABEL_EQUIVALENCE


def test_label_unclear():
    assert comparison_label(0.4, -8.0, 7.0, 3, 3) == LABEL_UNCLEAR


# --- Page test ---------------------------------------------------------------

def test_page_is_symmetric_in_direction():
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(70, 4)) + np.arange(4)
    up = two_sided_page(matrix)
    down = two_sided_page(matrix[:, ::-1])
    assert up["p_value"] == pytest.approx(down["p_value"])
    assert up["direction"] == "artan MAE"
    assert down["direction"] == "azalan MAE"


# --- loading and selection ---------------------------------------------------

def test_oof_covers_every_image_once(fake_results):
    oof = fake_results["B-VGG16"]["oof"]
    assert len(oof) == 672
    assert oof["filename"].is_unique


def test_oof_uses_seed_averaged_predictions(fake_results, tmp_path):
    frame = _frame()
    rng = np.random.default_rng(3)
    _write_candidate(tmp_path, "B-VGG16", frame, 10.0, [1.0] * 6, rng)
    data = load_all(tmp_path, ["B-VGG16"], SEEDS)
    run = pd.read_csv(tmp_path / "B-VGG16/fold_0/seed_42/test_predictions.csv")
    others = [
        pd.read_csv(tmp_path / f"B-VGG16/fold_0/seed_{s}/test_predictions.csv")
        for s in (7, 123)
    ]
    expected = (run["prediction_m"] + others[0]["prediction_m"] + others[1]["prediction_m"]) / 3
    got = data["B-VGG16"]["oof"].set_index("filename").loc[run["filename"], "prediction_m"]
    assert got.to_numpy() == pytest.approx(expected.to_numpy())


def test_nested_selection_uses_only_inner_validation(fake_results):
    nested = nested_selection(fake_results)
    assert nested["chosen_per_fold"] == {
        0: "B-R34+CA@L", 1: "B-R34+CA@L", 2: "P3",
        3: "B-R34+CA@L", 4: "B-R34+CA@L", 5: "B-R34+CA@L",
    }
    p3_fold2 = fake_results["P3"]["oof"].query("cv_fold == 2")["absolute_error_m"].mean()
    assert nested["fold_test_mae_m"][2] == pytest.approx(p3_fold2)
    assert nested["selection_error_m"] == pytest.approx(np.mean(nested["fold_test_mae_m"]))
    assert nested["distinct_choices"] == 2


def test_winner_is_lowest_mean_validation(fake_results):
    assert synthetic_winner(fake_results) == "B-R34+CA@L"


def test_compare_sign_convention(fake_results):
    row = compare(fake_results["B-VGG16"]["oof"], fake_results["B-R34+CA@L"]["oof"])
    assert row["difference_m"] < 0
    assert row["ci95_upper_m"] < 0
    assert row["folds_compared_better"] == 6
    assert row["n_groups"] == 42


def test_full_analysis_and_report(fake_results, tmp_path):
    results = run_analysis(fake_results)
    results["seeds"] = list(SEEDS)

    sizes = {name: len(rows) for name, rows in results["families"].items()}
    assert sizes == {"F-K": 3, "F-Set": 46, "F-A": 2, "F-B": 6,
                     "F-T": 2, "F-C": 30, "F-P": 7, "F-H": 3}

    fk = {(r["reference"], r["compared"]): r["label"] for r in results["families"]["F-K"]}
    assert fk[("B-VGG16", "B-R34+CA@L")] == LABEL_IMPROVEMENT
    assert results["best_set"] == ["B-R34+CA@L"]

    table = candidate_table(fake_results)
    assert table.loc[table["candidate_id"] == "B-R101", "not_converged_runs"].item() == 18

    report = tmp_path / "cv_analysis.md"
    write_markdown(results, table, per_level_table(fake_results), report)
    text = report.read_text(encoding="utf-8")
    assert "E_seçim" in text
    assert "B-R101 ⚠" in text


def test_family_k_drops_comparison_when_winner_is_reference(fake_results):
    data = dict(fake_results)
    data["B-VGG16"], data["B-R34+CA@L"] = data["B-R34+CA@L"], data["B-VGG16"]
    results = run_analysis(data)
    assert results["winner"] == "B-VGG16"
    assert len(results["families"]["F-K"]) == 2
    assert results["family_k_not_applicable"] == [
        {"reference": "B-VGG16", "compared": "B-VGG16"}
    ]


def test_missing_run_is_an_error(tmp_path):
    frame = _frame()
    _write_candidate(tmp_path, "B-VGG16", frame, 10.0, [1.0] * 6, np.random.default_rng(0))
    (tmp_path / "B-VGG16/fold_3/seed_7/summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_all(tmp_path, ["B-VGG16"], SEEDS)
