"""Tests for the FVEI finalist stage (model setup and selection; no FVEI data)."""

import json

import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.training.train_fvei_finalists import (
    HEAD_LR,
    LAST_STAGE_LR,
    build_finalist,
    last_stage,
    parameter_groups,
    select_finalists,
    select_paper_model,
    set_fvei_train_mode,
)

VGG16_BLOCK5 = 3 * (512 * 512 * 9 + 512)          # 7 079 424
RESNET50_LAYER4 = 14_964_736


def _model(candidate_id):
    return build_finalist(candidate_id, seed=42, pretrained=False)


# --- finalists (Section 8.1) -------------------------------------------------

def test_finalists_are_top_three_plus_officials():
    table = pd.DataFrame({
        "candidate_id": ["A", "B", "C", "D", "B-VGG16", "B-R50v2"],
        "mean_validation_mae_m": [1.0, 2.0, 3.0, 4.0, 9.0, 8.0],
        "total_parameters": [1] * 6,
        "trainable_parameters": [1] * 6,
    })
    assert select_finalists(table) == ["A", "B", "C", "B-VGG16", "B-R50v2"]


def test_officials_are_not_repeated():
    table = pd.DataFrame({
        "candidate_id": ["B-VGG16", "A", "B", "C", "B-R50v2"],
        "mean_validation_mae_m": [1.0, 2.0, 3.0, 4.0, 9.0],
        "total_parameters": [1] * 5,
        "trainable_parameters": [1] * 5,
    })
    assert select_finalists(table) == ["B-VGG16", "A", "B", "B-R50v2"]


# --- trainable parts (Section 8.2) -------------------------------------------

def test_vgg16_last_stage_is_block5():
    model = _model("B-VGG16")
    stage = last_stage(model)
    convs = [m for m in stage if isinstance(m, nn.Conv2d)]
    assert len(convs) == 3
    assert sum(p.numel() for p in stage.parameters()) == VGG16_BLOCK5
    # Block 4 and earlier stay frozen
    assert not any(p.requires_grad for p in model.prefix[:24].parameters())


@pytest.mark.parametrize("candidate_id", ["B-R50v2", "B-R50v1+CA@L", "P5", "P7"])
def test_resnet_last_stage_is_layer4(candidate_id):
    model = _model(candidate_id)
    stage = last_stage(model)
    assert sum(p.numel() for p in stage.parameters()) == RESNET50_LAYER4
    assert all(p.requires_grad for p in stage.parameters())


@pytest.mark.parametrize("candidate_id", ["B-VGG16", "B-R50v2", "B-R50v1+CA@L", "P5", "P7"])
def test_only_last_stage_attention_and_head_are_trainable(candidate_id):
    model = _model(candidate_id)
    allowed = {id(p) for p in last_stage(model).parameters()}
    allowed |= {id(p) for p in model.gate.parameters()}
    allowed |= {id(p) for p in model.head.parameters()}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == allowed


@pytest.mark.parametrize("candidate_id", ["B-VGG16", "P5", "B-R50v1+CA@L"])
def test_parameter_groups_cover_trainable_parameters_once(candidate_id):
    model = _model(candidate_id)
    groups = parameter_groups(model)
    assert [g["lr"] for g in groups] == [LAST_STAGE_LR, HEAD_LR]
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}


def test_gamma_starts_at_zero_and_is_in_head_group():
    model = _model("P5")
    assert float(model.gate.gamma.detach()) == 0.0
    assert any(p is model.gate.gamma for p in parameter_groups(model)[1]["params"])


def test_backbone_batchnorm_stays_in_eval_but_ca_batchnorm_trains():
    model = _model("P7")
    set_fvei_train_mode(model)
    backbone_bn = [
        m for part in (model.prefix, model.rest) for m in part.modules()
        if isinstance(m, nn.BatchNorm2d)
    ]
    attention_bn = [m for m in model.gate.modules() if isinstance(m, nn.BatchNorm2d)]
    assert backbone_bn and not any(m.training for m in backbone_bn)
    assert attention_bn and all(m.training for m in attention_bn)
    assert model.head.training


def test_frozen_batchnorm_statistics_do_not_change():
    model = _model("B-R50v2")
    stage = last_stage(model)
    bn = next(m for m in stage.modules() if isinstance(m, nn.BatchNorm2d))
    before = bn.running_mean.clone()
    set_fvei_train_mode(model)
    model(torch.randn(2, 3, 224, 224))
    assert torch.equal(bn.running_mean, before)


def test_seed_makes_head_initialisation_reproducible():
    a = _model("B-R50v2").head[2].weight
    b = _model("B-R50v2").head[2].weight
    assert torch.equal(a, b)


# --- paper model selection (Section 8.3) -------------------------------------

def _write(root, cid, maes, total=100):
    for seed, mae in zip((42, 7, 123), maes):
        run = root / cid / f"seed_{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "seed": seed,
            "best_validation_mae_m": mae,
            "parameters": {"total": total},
        }))


def test_selection_uses_mean_validation_and_best_seed(tmp_path):
    _write(tmp_path, "A", [30.0, 20.0, 25.0])      # mean 25
    _write(tmp_path, "B", [24.0, 26.0, 26.0])      # mean 25.33
    selection = select_paper_model(tmp_path, ["A", "B"])
    assert selection["paper_model"] == "A"
    assert selection["deploy_seed"] == 7
    assert selection["test_used_for_selection"] is False


def test_selection_tie_prefers_fewer_parameters(tmp_path):
    _write(tmp_path, "A", [20.0, 20.0, 20.0], total=200)
    _write(tmp_path, "B", [20.0, 20.0, 20.0], total=100)
    assert select_paper_model(tmp_path, ["A", "B"])["paper_model"] == "B"


def test_selection_requires_every_run(tmp_path):
    _write(tmp_path, "A", [20.0, 20.0, 20.0])
    (tmp_path / "A" / "seed_123" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        select_paper_model(tmp_path, ["A"])