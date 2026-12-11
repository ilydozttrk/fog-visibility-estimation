"""Tests for Sections 9.1 / 9.2 CIDET (synthetic inputs; no model inference)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.stats import spearmanr

from src.evaluation import cv_external as e


def test_target_on_project_scale():
    assert e.PROJECT_TARGET_M == pytest.approx(80 * math.log(0.02) / math.log(0.05))
    assert e.PROJECT_TARGET_M == pytest.approx(104.47, abs=0.01)


def test_frida_scope_is_round1_plus_best_set(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"best_set": ["P5", "B-VGG11", "P7"]}), encoding="utf-8")
    scope = e.frida_scope(path)
    assert scope[:10] == ["B-VGG11", "B-VGG13", "B-VGG16", "B-VGG19", "B-VGG16G",
                          "B-R18", "B-R34", "B-R50v1", "B-R50v2", "B-R101"]
    assert scope[10:] == ["P5", "P7"]                     # no duplicate B-VGG11


def test_real_frida_scope_has_22_configurations():
    if not e.CV_ANALYSIS_JSON.exists():
        pytest.skip("CV analysis not available")
    assert len(e.frida_scope()) == 22
    assert set(e.frida_scope()) <= set(e.cidet_scope())
    assert len(e.cidet_scope()) == 47


def test_frida_frame(tmp_path):
    for source, ids in (("frida", ["000001", "000002"]), ("frida2", ["000001"])):
        (tmp_path / source).mkdir()
        for fog in e.FOG_TYPES:
            for i in ids:
                Image.new("RGB", (4, 4)).save(tmp_path / source / f"{fog}-{i}.png")
        Image.new("RGB", (4, 4)).save(tmp_path / source / f"LIma-{ids[0]}.png")
    groups = tmp_path / "g.csv"
    pd.DataFrame({"scene_key": ["frida_000001", "frida_000002", "frida2_000001"],
                  "scene_id": ["000001", "000002", "000001"],
                  "group_id": ["G1", "G2", "G1"], "cv_fold": [0, 3, 0]}).to_csv(groups, index=False)
    frame = e.frida_frame(tmp_path, groups)
    assert len(frame) == 12
    assert set(frame["fog_type"]) == set(e.FOG_TYPES)
    assert frame.loc[frame["scene_key"] == "frida_000002", "cv_fold"].unique().tolist() == [3]


def test_cidet_frame(tmp_path):
    for name, n in zip(e.CIDET_SPLIT_FILES, (3, 1, 2)):
        pd.DataFrame({"image_name": [f"{name}{i}.jpg" for i in range(n)],
                      e.CIDET_LABEL: range(n), "date": "2023-05-23"}).to_csv(tmp_path / f"{name}.csv", index=False)
    frame = e.cidet_frame(tmp_path, tmp_path / "img")
    assert len(frame) == 6
    assert frame["cidet_split"].value_counts().to_dict() == {"train": 3, "test": 2, "validation": 1}


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, 50).astype(float)
    y = x + rng.normal(0, 2, 50)
    assert e.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
    assert math.isnan(e.spearman(np.ones(5), np.arange(5.0)))


def test_cluster_bootstrap_spearman_ci_contains_estimate():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(30), 5)
    y = np.repeat(rng.uniform(100, 3000, 30), 5)
    x = y + rng.normal(0, 400, len(y))
    low, high = e.cluster_bootstrap_spearman_ci(x, y, days, reps=300)
    assert low <= e.spearman(x, y) <= high


def _frida_pred():
    rows = []
    for cid in ("A", "B"):
        for s in range(6):
            for fog, value in zip(e.FOG_TYPES, (100.0, 130.0, 90.0, 150.0)):
                rows.append({"candidate": cid, "scene_key": f"s{s}", "group_id": f"G{s // 2}",
                             "cv_fold": 0, "fog_type": fog, "prediction_m": value + s})
    return pd.DataFrame(rows)


def test_analyze_frida():
    result, table = e.analyze_frida(_frida_pred())
    entry = result["configurations"]["A"]
    assert entry["shifts"]["heterogeneity_K_minus_U"]["mean_m"] == pytest.approx(30.0)
    assert entry["shifts"]["heterogeneity_M_minus_L"]["median_m"] == pytest.approx(60.0)
    assert entry["shifts"]["cloud_L_minus_U"]["mean_ci95"] == pytest.approx([-10.0, -10.0])
    u = entry["fog_types"]["U080"]
    assert u["median_prediction_m"] == pytest.approx(102.5)
    assert u["mae_to_target_m"] == pytest.approx(np.mean(np.abs(100 + np.arange(6) - e.PROJECT_TARGET_M)))
    assert len(table) == 2 * 4


def test_analyze_cidet_subsets_and_reference():
    n = 40
    rng = np.random.default_rng(2)
    label = np.concatenate([rng.uniform(100, 900, 20), rng.uniform(2000, 3900, 20)])
    pred = pd.DataFrame({
        "candidate": "A", "image_name": [f"i{i}.jpg" for i in range(n)], "label_m": label,
        "date": [f"d{i // 4}" for i in range(n)],
        "cidet_split": ["test" if i % 4 == 0 else "train" for i in range(n)],
        "prediction_m": label / 5,
    })
    tubitak = pd.DataFrame({"image_name": pred["image_name"], "target_visibility_m": label,
                            "predicted_visibility_m": -label})
    result, table = e.analyze_cidet(pred, ["A"], tubitak)
    entry = result["configurations"]["A"]
    assert entry["rho"] == pytest.approx(1.0)
    assert entry["n_low"] == 20 and entry["rho_low"] == pytest.approx(1.0)
    assert entry["n_temporal_test"] == 10
    ref = result["tubitak_vgg16_zero_shot_temporal_test"]
    assert ref["n"] == 10 and ref["rho"] == pytest.approx(-1.0)
    assert table.loc[0, "in_frida_scope"]
