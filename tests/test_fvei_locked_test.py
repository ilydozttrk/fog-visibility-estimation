"""Tests for the FVEI locked-test stage (metrics, comparison, guards; no FVEI data)."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.evaluate_fvei_finalists import (
    check_not_evaluated,
    check_selection_committed,
    compare_with_reference,
    level_mae,
    predict,
    regression_metrics,
    run_metrics,
    seed_averaged_errors,
)
from src.training.config import DEVICE
from src.training.train_fvei_finalists import build_finalist


def _frame(prediction, target=(40.0, 100.0, 200.0, 300.0), level=(0, 1, 2, 3)):
    members = [f"img_{i}.jpg" for i in range(len(target))]
    return pd.DataFrame(
        {"level": level, "target": target, "prediction": prediction},
        index=pd.Index(members, name="zip_member"),
    )


def test_regression_metrics_known_values():
    m = regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 33.0]))
    assert m["mae_m"] == pytest.approx(7 / 3)
    assert m["rmse_m"] == pytest.approx(np.sqrt(17 / 3))
    assert m["bias_m"] == pytest.approx(1.0)
    assert m["r2"] == pytest.approx(1 - 17 / 200)


def test_level_mae_and_ceiling_share():
    test = _frame([50.0, 90.0, 200.0, 330.0])
    ceiling = pd.DataFrame({"prediction": [499.9, 500.0, 620.0, 300.0]})
    m = run_metrics(test, ceiling)
    assert m["level_mae_m"] == {"0": 10.0, "1": 10.0, "2": 0.0, "3": 30.0}
    assert m["ceiling_share_at_or_above_500"] == 0.5
    assert m["ceiling_n"] == 4


def test_seed_average_equals_mean_of_seed_maes():
    seeds = [_frame([50.0, 90.0, 200.0, 330.0]), _frame([30.0, 120.0, 190.0, 300.0])]
    averaged = seed_averaged_errors(seeds)
    per_seed = [regression_metrics(f["target"], f["prediction"])["mae_m"] for f in seeds]
    assert averaged["error"].mean() == pytest.approx(np.mean(per_seed))


def test_seed_average_aligns_by_image_and_rejects_mismatch():
    a = _frame([50.0, 90.0, 200.0, 330.0])
    b = a.iloc[::-1]
    assert seed_averaged_errors([a, b])["error"].tolist() == [10.0, 10.0, 0.0, 30.0]
    with pytest.raises(ValueError):
        seed_averaged_errors([a, a.iloc[:3]])


def _errors(values, n_per_level=20):
    level = np.repeat([0, 1, 2, 3], n_per_level)
    index = pd.Index([f"img_{i}.jpg" for i in range(len(level))], name="zip_member")
    return pd.DataFrame({"level": level, "error": values}, index=index)


def test_comparison_sign_holm_and_alignment():
    rng = np.random.default_rng(0)
    reference = _errors(rng.uniform(20, 40, 80))
    better = _errors(reference["error"].to_numpy() - 10.0)
    same = _errors(reference["error"].to_numpy() + rng.normal(0, 0.1, 80))
    rows = compare_with_reference({"better": better, "same": same.iloc[::-1]}, reference,
                                  n_bootstrap=200)
    by_name = {r["model"]: r for r in rows}
    assert by_name["better"]["difference_m"] == pytest.approx(-10.0)
    assert by_name["better"]["ci95_upper"] < 0
    assert by_name["better"]["significant_holm"]
    assert not by_name["same"]["significant_holm"]
    for r in rows:
        assert r["wilcoxon_p_holm"] >= r["wilcoxon_p"]
    with pytest.raises(ValueError):
        compare_with_reference({"x": better.iloc[:10]}, reference, n_bootstrap=10)


def test_level_mae_uses_absolute_error():
    assert level_mae([0, 0], [10.0, 10.0], [5.0, 15.0]) == {"0": 5.0}


def test_guards(tmp_path):
    existing = tmp_path / "evaluation.json"
    check_not_evaluated(existing)
    existing.write_text("{}")
    with pytest.raises(FileExistsError):
        check_not_evaluated(existing)
    with pytest.raises(FileNotFoundError):
        check_selection_committed(tmp_path / "selection.json")


def test_predict_returns_one_value_per_image():
    model = build_finalist("B-R50v2", seed=42, pretrained=False).eval()
    out = predict(model.to(DEVICE), torch.randn(3, 3, 224, 224))
    assert out.shape == (3,)
