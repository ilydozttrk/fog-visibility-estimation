"""Tests for the LOEO split (Section 3.4) and checkpoint saving in train_synthetic_cv."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.cv_candidates import CandidateModel, get_candidate
from src.training.config import DEVICE
from src.training.train_synthetic_cv import (
    CHECKPOINT_NAME,
    ENVIRONMENTS,
    LABELS_CSV,
    SCENE_GROUPS_CSV,
    fold_indices,
    load_frame,
    load_trainable_state,
    loeo_candidates,
    loeo_indices,
    make_splits,
    predict,
    train_run,
)

needs_data = pytest.mark.skipif(
    not (LABELS_CSV.exists() and SCENE_GROUPS_CSV.exists()),
    reason="synthetic dataset not available",
)


@pytest.fixture(scope="module")
def frame():
    return load_frame()


# --- LOEO split ----------------------------------------------------------------

@needs_data
@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_loeo_split_is_a_partition_without_shared_groups(frame, environment):
    indices, val_groups = loeo_indices(frame, environment)
    train, val, test = (set(indices[k]) for k in ("train", "val", "test"))

    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(range(len(frame)))
    assert set(frame.loc[list(test), "environment"]) == {environment}
    assert environment not in set(frame.loc[list(train | val), "environment"])

    groups = frame["group_id"]
    assert not set(groups.iloc[list(train)]) & set(groups.iloc[list(val)])
    assert sorted(set(groups.iloc[list(val)])) == val_groups

    pool = frame.loc[frame["environment"] != environment, "group_id"].nunique()
    assert len(val_groups) == math.ceil(0.15 * pool)


@needs_data
def test_loeo_split_is_deterministic(frame):
    a, groups_a = loeo_indices(frame, "frida2_urban")
    b, groups_b = loeo_indices(frame, "frida2_urban")
    assert groups_a == groups_b
    assert all(np.array_equal(a[k], b[k]) for k in a)


@needs_data
def test_loeo_rejects_unknown_environment(frame):
    with pytest.raises(ValueError):
        loeo_indices(frame, "moon")


@needs_data
def test_primary_splits_are_unchanged(frame):
    splits = make_splits(frame, "primary", [0, 3])
    assert [name for name, _, _ in splits] == ["fold_0", "fold_3"]
    for (name, indices, info), k in zip(splits, (0, 3)):
        expected = fold_indices(frame, k)
        assert all(np.array_equal(indices[s], expected[s]) for s in expected)
        assert info == {"outer_fold": k, "validation_fold": (k + 1) % 6}


@needs_data
def test_loeo_splits_cover_four_environments(frame):
    splits = make_splits(frame, "loeo", [0])
    assert [name for name, _, _ in splits] == [f"env_{e}" for e in ENVIRONMENTS]
    assert sum(len(i["test"]) for _, i, _ in splits) == len(frame)


def test_loeo_scope_is_round1_and_winner(tmp_path):
    path = tmp_path / "cv_analysis.json"
    path.write_text(json.dumps({"winner": "P5"}))
    ids = [c.candidate_id for c in loeo_candidates(path)]
    assert len(ids) == 11 and ids[-1] == "P5" and "B-VGG16" in ids

    path.write_text(json.dumps({"winner": "B-VGG16"}))
    assert len(loeo_candidates(path)) == 10


# --- checkpoint ------------------------------------------------------------------

def _tiny_problem(n_per_fold=4):
    torch.manual_seed(0)
    model = CandidateModel(get_candidate("B-R18"), pretrained=False)
    for part in (model.gate, model.rest, model.head):
        part.to(DEVICE)
    n = 6 * n_per_fold
    with torch.no_grad():
        cache = model.prefix.eval()(torch.randn(n, 3, 64, 64))
    targets = torch.linspace(20.0, 500.0, n)
    frame = pd.DataFrame({
        "filename": [f"img_{i}.jpg" for i in range(n)],
        "scene_key": [f"s{i}" for i in range(n)],
        "group_id": [f"g{i}" for i in range(n)],
        "environment": ["frida_urban"] * n,
        "cv_fold": np.repeat(np.arange(6), n_per_fold),
        "visibility_m": targets.numpy(),
    })
    return model, cache, targets, frame


def test_checkpoint_restores_best_weights(tmp_path):
    model, cache, targets, frame = _tiny_problem()
    indices = fold_indices(frame, 0)
    summary = train_run(
        model, cache, targets, frame, indices, {"outer_fold": 0, "validation_fold": 1},
        seed=42, max_epochs=3, patience=20, output_dir=tmp_path, dry_run=True,
        save_checkpoint=True,
    )
    checkpoint = torch.load(tmp_path / CHECKPOINT_NAME, map_location="cpu")
    assert checkpoint["candidate_id"] == "B-R18"
    assert checkpoint["best_epoch"] == summary["best_epoch"]
    assert summary["checkpoint_saved"] is True
    assert summary["outer_fold"] == 0

    fresh, _, _, _ = _tiny_problem()
    load_trainable_state(fresh, checkpoint["state"])
    for part in (fresh.gate, fresh.head):
        part.to(DEVICE)
    expected = pd.read_csv(tmp_path / "test_predictions.csv")["prediction_m"].to_numpy()
    assert np.allclose(predict(fresh, cache[indices["test"]]), expected, atol=1e-4)


def test_no_checkpoint_by_default(tmp_path):
    model, cache, targets, frame = _tiny_problem()
    summary = train_run(
        model, cache, targets, frame, fold_indices(frame, 0), {"outer_fold": 0},
        seed=7, max_epochs=1, patience=20, output_dir=tmp_path, dry_run=True,
    )
    assert not (tmp_path / CHECKPOINT_NAME).exists()
    assert summary["checkpoint_saved"] is False


def test_same_seed_gives_same_run(tmp_path):
    results = []
    for name in ("a", "b"):
        model, cache, targets, frame = _tiny_problem()
        results.append(train_run(
            model, cache, targets, frame, fold_indices(frame, 2), {"outer_fold": 2},
            seed=123, max_epochs=3, patience=20, output_dir=tmp_path / name, dry_run=True,
        )["best_validation_mae_m"])
    assert results[0] == pytest.approx(results[1], abs=1e-4)
