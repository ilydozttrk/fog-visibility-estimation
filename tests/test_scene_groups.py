"""Tests for the cross-validation scene groups (no raw images needed)."""

import csv
from collections import Counter, defaultdict

import numpy as np
import pytest

from src.data.scene_groups import (
    EXPECTED_SCENE_COUNT,
    N_FOLDS,
    OUTPUT_CSV_PATH,
    assign_folds,
    correlation_matrix,
    environment_for,
    near_duplicate_groups,
)

LABELS_CSV_PATH = OUTPUT_CSV_PATH.parent / "labels.csv"


def test_correlation_matrix_has_unit_diagonal_and_detects_scaling():
    rng = np.random.default_rng(0)
    base = rng.normal(size=50)
    vectors = np.stack([base, 3.0 * base + 7.0, rng.normal(size=50)])

    corr = correlation_matrix(vectors)

    assert np.diag(corr) == pytest.approx([1.0, 1.0, 1.0])
    assert corr[0, 1] == pytest.approx(1.0)
    assert abs(corr[0, 2]) < 0.5


def test_near_duplicate_groups_require_both_image_and_depth_similarity():
    keys = ["a", "b", "c"]
    image = np.array([[1, 0.99, 0.99], [0.99, 1, 0.1], [0.99, 0.1, 1]])
    depth = np.array([[1, 0.99, 0.50], [0.99, 1, 0.1], [0.50, 0.1, 1]])

    groups = near_duplicate_groups(keys, image, depth, threshold=0.95)

    assert groups == [["a", "b"], ["c"]]


def test_near_duplicate_groups_use_single_linkage():
    keys = ["a", "b", "c"]
    corr = np.array([[1, 0.97, 0.2], [0.97, 1, 0.97], [0.2, 0.97, 1]])

    assert near_duplicate_groups(keys, corr, corr) == [["a", "b", "c"]]


def test_environment_ranges():
    assert environment_for("frida", "000018") == "frida_urban"
    assert environment_for("frida2", "000014") == "frida2_highway"
    assert environment_for("frida2", "000015") == "frida2_rural"
    assert environment_for("frida2", "000066") == "frida2_urban"

    with pytest.raises(ValueError):
        environment_for("frida", "000019")


def test_assign_folds_keeps_groups_together_and_balances_size():
    groups = [["g1a", "g1b", "g1c"], ["g2a", "g2b"]] + [[f"s{i}"] for i in range(7)]
    environments = {key: "env" for group in groups for key in group}

    folds = assign_folds(groups, environments, n_folds=3, seed=1)

    for group in groups:
        assert len({folds[key] for key in group}) == 1

    assert sorted(Counter(folds.values()).values()) == [4, 4, 4]
    assert folds == assign_folds(groups, environments, n_folds=3, seed=1)


@pytest.fixture(scope="module")
def scene_group_rows():
    if not OUTPUT_CSV_PATH.exists():
        pytest.skip("scene_groups.csv has not been generated.")

    with OUTPUT_CSV_PATH.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_scene_groups_cover_every_labelled_scene(scene_group_rows):
    with LABELS_CSV_PATH.open(encoding="utf-8", newline="") as csv_file:
        labelled = {
            (row["source_dataset"], row["scene_id"])
            for row in csv.DictReader(csv_file)
        }

    grouped = {
        (row["source_dataset"], row["scene_id"]) for row in scene_group_rows
    }

    assert len(scene_group_rows) == EXPECTED_SCENE_COUNT
    assert grouped == labelled


def test_no_group_is_split_across_folds(scene_group_rows):
    folds_per_group = defaultdict(set)

    for row in scene_group_rows:
        folds_per_group[row["group_id"]].add(row["cv_fold"])

    assert all(len(folds) == 1 for folds in folds_per_group.values())


def test_folds_have_equal_scene_counts(scene_group_rows):
    counts = Counter(int(row["cv_fold"]) for row in scene_group_rows)

    assert sorted(counts) == list(range(N_FOLDS))
    assert set(counts.values()) == {EXPECTED_SCENE_COUNT // N_FOLDS}


@pytest.mark.parametrize(
    "first, second",
    [("frida2_000061", "frida2_000062"), ("frida2_000054", "frida2_000055")],
)
def test_visually_verified_near_duplicates_share_a_group(
    scene_group_rows, first, second
):
    group_of = {row["scene_key"]: row["group_id"] for row in scene_group_rows}

    assert group_of[first] == group_of[second]
