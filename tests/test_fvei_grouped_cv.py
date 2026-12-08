"""Tests for the FVEI day-grouped analysis (Section 8.5 steps 2-4; synthetic data only)."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation import fvei_grouped_cv as g


def _table(n_days=40, per_day=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2019-10-01") + pd.Timedelta(days=d)
        for i in range(per_day):
            level = int(rng.integers(0, 4))
            rows.append({
                "zip_member": f"fog open data/{level}/{d:03d}-{i:02d}.jpg",
                "level": level,
                "visibility_m": 50 * level + 10,
                "split": rng.choice(["train", "val", "test"], p=[0.6, 0.2, 0.2]),
                "time": day + pd.Timedelta(minutes=int(rng.integers(0, 1440))),
            })
    table = pd.DataFrame(rows)
    table["day"] = table["time"].dt.strftime("%Y-%m-%d")
    return table


def test_load_days_merges_and_rejects_missing(tmp_path):
    manifest = tmp_path / "m.csv"
    readings = tmp_path / "r.csv"
    pd.DataFrame({
        "zip_member": ["a.jpg", "b.jpg", "c.jpg"], "level": [0, 1, 4],
        "visibility_m": [30, 80, 500], "label_kind": ["exact", "exact", "ceiling"],
        "sha256": ["x"] * 3, "split": ["train", "excluded_similarity", "ceiling_eval"],
    }).to_csv(manifest, index=False)
    pd.DataFrame({
        "zip_member": ["a.jpg", "b.jpg", "c.jpg"],
        "timestamp": ["2019-10-01 23:59:59", "2019-10-02 00:00:00", "2020-01-05 08:00:00"],
        "valid_datetime": [True, True, True],
    }).to_csv(readings, index=False)
    table = g.load_days(manifest, readings)
    assert table["zip_member"].tolist() == ["a.jpg", "c.jpg"]       # exclusions dropped
    assert table["day"].tolist() == ["2019-10-01", "2020-01-05"]

    pd.DataFrame({"zip_member": ["a.jpg"], "timestamp": ["2019-10-01 00:00:00"],
                  "valid_datetime": [True]}).to_csv(readings, index=False)
    with pytest.raises(ValueError):
        g.load_days(manifest, readings)


def test_nearest_gap_minutes():
    ref = pd.Series(pd.to_datetime(["2019-10-01 10:00", "2019-10-01 12:00"]))
    q = pd.Series(pd.to_datetime(["2019-10-01 10:05", "2019-10-01 11:59", "2019-10-01 09:00"]))
    assert np.allclose(g.nearest_gap_minutes(q, ref), [5, 1, 60])


def test_leakage_counts_shared_days():
    table = _table()
    result = g.leakage(table.assign(split=table["split"]))
    test = table[table["split"] == "test"]
    shared = test["day"].isin(set(table.loc[table["split"] == "train", "day"]))
    entry = result["target"]["test"]["shared_day_with_train"]
    assert entry["n"] == len(test)
    assert entry["n_shared_day"] == int(shared.sum())
    assert sum(v["n"] for v in entry["by_level"].values()) == len(test)


def test_grouped_folds_keep_days_together_and_cover_everything():
    folds = g.make_folds(_table())
    for scheme in g.SCHEMES:
        assert sorted(folds[f"{scheme}_fold"].unique()) == list(range(g.N_FOLDS))
    report = g.fold_report(folds)
    for row in report["grouped"]:
        assert row["test_days_shared_with_train"] == 0
        assert row["inner_val_days_shared_with_train"] == 0
    for k in range(g.N_FOLDS):
        for scheme in g.SCHEMES:
            train, val, test = g.fold_indices(folds, scheme, k)
            assert len(set(train) | set(val) | set(test)) == len(folds)
            assert not (set(train) & set(val)) and not (set(train) & set(test))
            assert len(val) > 0
    # the random scheme does share days (otherwise it would not be a comparison)
    assert any(r["test_days_shared_with_train"] > 0 for r in report["random"])


def test_folds_are_deterministic():
    a, b = g.make_folds(_table()), g.make_folds(_table())
    assert a.to_csv(index=False) == b.to_csv(index=False)


def test_mask_stamp_fills_box_only():
    frame = Image.new("RGB", g.FRAME_SIZE, (10, 20, 30))
    masked = np.asarray(g.mask_stamp(frame))
    x0, y0, x1, y1 = g.STAMP_MASK_BOX
    assert (masked[y0:y1, x0:x1] == g.MASK_FILL_RGB).all()
    assert (masked[y1:, :] == (10, 20, 30)).all()
    assert (masked[:, :x0] == (10, 20, 30)).all()
    assert (masked[:y0, :] == (10, 20, 30)).all()
    assert (masked[:, x1:] == (10, 20, 30)).all()
    with pytest.raises(ValueError):
        g.mask_stamp(Image.new("RGB", (640, 480)))


def test_to_input_matches_torchvision_transforms():
    from torchvision import transforms

    from src.training.dataloader import get_transforms

    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
    expected = get_transforms(224)(image)
    resized = np.asarray(transforms.Resize((224, 224))(image)).transpose(2, 0, 1)
    got = g.to_input(resized[None])[0]
    assert np.allclose(got.numpy(), expected.numpy(), atol=1e-6)


def test_cluster_bootstrap_ci():
    values = np.array([1.0, 1.0, 3.0, 3.0])
    groups = np.array(["a", "a", "b", "b"])
    low, high = g.cluster_bootstrap_ci(values, groups, reps=2000)
    assert 1.0 <= low <= 2.0 <= high <= 3.0
    const = g.cluster_bootstrap_ci(np.full(6, 2.5), np.array(list("aabbcc")), reps=100)
    assert np.allclose(const, [2.5, 2.5])


def test_analyze_effects():
    members = [f"m{i}" for i in range(8)]
    truth = np.full(8, 100.0)
    rows = []
    for scheme, err in (("grouped", 20.0), ("random", 10.0)):
        for model in g.MODELS:
            rows.append(pd.DataFrame({
                "zip_member": members, "ground_truth_m": truth,
                "prediction_m": truth + err, "prediction_masked_m": truth + err + 5,
                "scheme": scheme, "model": model, "fold": 0,
                "level": [0, 1, 2, 3] * 2, "day": list("aabbccdd"),
            }))
    oof = pd.concat(rows, ignore_index=True)
    summaries = [
        {"model": m, "scheme": s, "seed": seed, "held_out_mae_m": 1.0, "n_test": 8}
        for m in g.MODELS for s in g.SCHEMES for seed in g.SEEDS
    ]
    result, table = g.analyze(oof, summaries)
    entry = result["models"]["P7"]
    assert entry["grouping_effect_mae_m"] == pytest.approx(10.0)
    assert entry["grouped"]["mae_m"] == pytest.approx(20.0)
    assert entry["grouped"]["masking_effect_mae_m"] == pytest.approx(5.0)
    assert entry["random"]["mean_abs_prediction_shift_m"] == pytest.approx(5.0)
    assert len(table) == len(g.MODELS) * len(g.SCHEMES) * 2
