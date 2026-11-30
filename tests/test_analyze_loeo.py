"""Tests for the LOEO summary (Section 3.4, rule of 30.11.2026) on fabricated runs."""

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.analyze_loeo import (
    ENVIRONMENTS,
    environment_mae,
    load_all,
    loeo_selection,
    macro_mae,
    run_analysis,
    scope,
    stratified_group_bootstrap,
    write_markdown,
)

SEEDS = (42, 7, 123)
GROUPS_PER_ENV = 3
IMAGES_PER_GROUP = 2


def _images():
    rows = []
    for e_index, environment in enumerate(ENVIRONMENTS):
        for g in range(GROUPS_PER_ENV):
            for i in range(IMAGES_PER_GROUP):
                rows.append({
                    "filename": f"{environment}_{g}_{i}.png",
                    "scene_key": f"{environment}_{g}",
                    "group_id": f"G{e_index}{g}",
                    "environment": environment,
                    "cv_fold": g,
                    "ground_truth_m": 100.0 * (i + 1),
                })
    return pd.DataFrame(rows)


def _write_config(root, cid, error_by_env, val_by_env, params=1000, converged=True):
    images = _images()
    for environment in ENVIRONMENTS:
        test = images[images["environment"] == environment]
        for s_index, seed in enumerate(SEEDS):
            run_dir = root / cid / f"env_{environment}" / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            # seeds deviate by -1, 0, +1 m so the seed average is exact
            prediction = test["ground_truth_m"] + error_by_env[environment] + (s_index - 1)
            frame = test.assign(prediction_m=prediction)
            frame["absolute_error_m"] = (frame["prediction_m"] - frame["ground_truth_m"]).abs()
            frame.to_csv(run_dir / "test_predictions.csv", index=False)
            (run_dir / "summary.json").write_text(json.dumps({
                "candidate_id": cid, "cv": "loeo", "test_environment": environment,
                "max_epochs": 200, "patience": 20, "dry_run": False,
                "best_validation_mae_m": val_by_env[environment],
                "converged_within_budget": converged,
                "parameters": {"total": params, "trainable": 10},
            }))


@pytest.fixture
def runs(tmp_path):
    env = list(ENVIRONMENTS)
    _write_config(tmp_path, "A", dict(zip(env, (10, 20, 30, 40))), dict(zip(env, (1, 9, 1, 9))))
    _write_config(tmp_path, "B", dict(zip(env, (40, 10, 20, 10))), dict(zip(env, (9, 1, 9, 1))),
                  converged=False)
    return tmp_path


def test_load_averages_seeds_and_covers_every_image_once(runs):
    data = load_all(runs, ["A", "B"], SEEDS)
    predictions = data["A"]["predictions"]
    assert len(predictions) == len(_images())
    assert not predictions["filename"].duplicated().any()
    assert environment_mae(predictions) == pytest.approx(dict(zip(ENVIRONMENTS, (10, 20, 30, 40))))
    assert data["A"]["v"]["frida2_highway"] == pytest.approx(9)


def test_macro_and_pooled_mae(runs):
    predictions = load_all(runs, ["A"], SEEDS)["A"]["predictions"]
    assert macro_mae(predictions) == pytest.approx(25.0)
    # equal environment sizes here, so pooled equals macro
    assert predictions["absolute_error_m"].mean() == pytest.approx(25.0)


def test_macro_differs_from_pooled_for_unequal_environments():
    frame = pd.DataFrame({
        "environment": ["frida_urban"] * 2 + ["frida2_urban"] * 6,
        "group_id": ["a", "b", "c", "c", "d", "d", "e", "e"],
        "absolute_error_m": [10.0, 10.0] + [40.0] * 6,
    })
    assert macro_mae(frame) == pytest.approx(25.0)
    assert frame["absolute_error_m"].mean() == pytest.approx(32.5)


def test_bootstrap_is_deterministic_and_contains_estimate(runs):
    predictions = load_all(runs, ["A"], SEEDS)["A"]["predictions"]
    predictions.loc[0, "absolute_error_m"] += 5  # some within-environment variation
    a = stratified_group_bootstrap(predictions, n_bootstrap=500)
    b = stratified_group_bootstrap(predictions, n_bootstrap=500)
    assert a == b
    for key in ("macro_mae_m", "pooled_mae_m"):
        assert a[key]["ci95_lower"] <= a[key]["estimate"] <= a[key]["ci95_upper"]


def test_bootstrap_keeps_groups_inside_their_environment():
    # each environment has constant error, so resampling within environments gives zero width
    frame = pd.DataFrame({
        "environment": np.repeat(ENVIRONMENTS, 2),
        "group_id": [f"g{i}" for i in range(8)],
        "absolute_error_m": np.repeat([10.0, 20.0, 30.0, 40.0], 2),
    })
    ci = stratified_group_bootstrap(frame, n_bootstrap=200)["macro_mae_m"]
    assert ci["ci95_lower"] == pytest.approx(25.0)
    assert ci["ci95_upper"] == pytest.approx(25.0)


def test_selection_uses_validation_not_test(runs):
    data = load_all(runs, ["A", "B"], SEEDS)
    selection = loeo_selection(data)
    # A has lower validation MAE in frida_urban and frida2_rural, B in the other two
    assert selection["chosen_per_environment"] == {
        "frida_urban": "A", "frida2_highway": "B", "frida2_rural": "A", "frida2_urban": "B",
    }
    assert selection["selection_error_m"] == pytest.approx((10 + 10 + 30 + 10) / 4)


def test_selection_tie_goes_to_fewer_parameters(tmp_path):
    env = list(ENVIRONMENTS)
    same_val = dict(zip(env, (5, 5, 5, 5)))
    _write_config(tmp_path, "Big", dict(zip(env, (1, 1, 1, 1))), same_val, params=2000)
    _write_config(tmp_path, "Small", dict(zip(env, (50, 50, 50, 50))), same_val, params=100)
    selection = loeo_selection(load_all(tmp_path, ["Big", "Small"], SEEDS))
    assert set(selection["chosen_per_environment"].values()) == {"Small"}


def test_run_analysis_and_report(runs, tmp_path):
    data = load_all(runs, ["A", "B"], SEEDS)
    results = run_analysis(data, winner="B", primary_oof_mae={"A": 20.0, "B": 30.0})
    table = results["configurations"].set_index("configuration")

    assert table.loc["B", "t_bar_m"] == pytest.approx(20.0)
    assert table.loc["B", "loeo_rank"] == 1 and results["winner_loeo_rank"] == 1
    assert table.loc["A", "environment_shift_cost_m"] == pytest.approx(5.0)
    assert table.loc["B", "environment_shift_cost_m"] == pytest.approx(-10.0)
    assert table.loc["A", "worst_environment"] == "frida2_urban"
    assert table.loc["B", "not_converged_runs"] == 12
    assert results["ranking"]["spearman_rho"] == pytest.approx(-1.0)

    report = tmp_path / "report.md"
    write_markdown(results, report)
    text = report.read_text(encoding="utf-8")
    assert "**B** (W)" in text and "karar üretmez" in text


def test_rejects_wrong_run(runs):
    summary = runs / "A" / "env_frida_urban" / "seed_7" / "summary.json"
    content = json.loads(summary.read_text())
    content["max_epochs"] = 3
    summary.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        load_all(runs, ["A"], SEEDS)


def test_missing_run_fails(runs):
    (runs / "B" / "env_frida2_rural" / "seed_123" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_all(runs, ["B"], SEEDS)


def test_scope_is_round1_plus_winner(tmp_path):
    path = tmp_path / "cv_analysis.json"
    path.write_text(json.dumps({"winner": "P5"}))
    ids, winner = scope(path)
    assert winner == "P5" and len(ids) == 11 and ids[-1] == "P5"
