"""Tests for Section 9.3 (physics map, row tests, CA weights, Grad-CAM layer; no checkpoints)."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.evaluation import cv_attention as a
from src.models.attention import CoordinateAttention
from src.models.cv_candidates import CandidateModel, get_candidate


def test_sensitivity_is_derivative_of_fog_model():
    rng = np.random.default_rng(0)
    clear = rng.uniform(0, 1, (6, 5, 3))
    depth = rng.uniform(5, 400, (6, 5))
    beta, eps = 0.02, 1e-6

    def fog(b):
        t = np.exp(-b * depth)[..., None]
        return clear * t + 1.0 * (1 - t)

    numeric = np.abs((fog(beta + eps) - fog(beta - eps)) / (2 * eps)).mean(axis=2)
    assert np.allclose(a.sensitivity_map(clear, depth, beta), numeric, rtol=1e-4)


def test_sensitivity_peaks_near_inverse_beta():
    depth = np.linspace(1, 500, 500)[None, :]
    clear = np.zeros((1, 500, 3))
    s = a.sensitivity_map(clear, depth, beta=0.05)
    assert depth[0, s.argmax()] == pytest.approx(1 / 0.05, abs=1.0)


def test_area_resize_preserves_mean():
    x = np.random.default_rng(1).uniform(0, 1, (480, 640))
    assert a.area_resize(x, (224, 224)).mean() == pytest.approx(x.mean(), rel=1e-3)
    assert a.area_resize(np.ones((224, 224)), (14, 14)).shape == (14, 14)


def test_top_rows_and_ties():
    profile = np.zeros(224)
    profile[100:110] = 5.0
    rows = a.top_rows(profile, n=45)
    assert len(rows) == 45
    assert set(range(100, 110)) <= set(rows)
    assert rows.tolist()[:10] == list(range(10))           # ties: smallest index first


def test_to_224_keeps_order_of_bands():
    profile = np.arange(14, dtype=float)
    up = a.to_224(profile)
    assert up.shape == (224,)
    assert np.all(np.diff(up) >= 0)
    assert a.top_rows(up, 45).min() >= 224 - 45


def test_delete_and_keep_rows():
    images = torch.ones(2, 3, 224, 224)
    rows = np.array([0, 5, 223])
    deleted = a.delete_rows(images, rows)
    kept = a.keep_rows(images, rows)
    assert deleted[:, :, rows].abs().sum() == 0 and deleted.sum() == 2 * 3 * 224 * 221
    assert kept.sum() == 2 * 3 * 224 * 3
    assert images.sum() == 2 * 3 * 224 * 224                # input untouched


def test_ca_weights_reproduce_module_output():
    torch.manual_seed(0)
    module = CoordinateAttention(32).eval()
    x = torch.rand(2, 32, 6, 5)
    rows, cols = a.ca_weights(module, x)
    assert rows.shape == (2, 6) and cols.shape == (2, 5)
    # rebuild the full weights and compare with the module output
    _, _, h, w = x.shape
    pooled_h = x.mean(dim=3, keepdim=True)
    pooled_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
    comb = module.reduce(torch.cat([pooled_h, pooled_w], dim=2))
    rh, rw = torch.split(comb, [h, w], dim=2)
    full = x * torch.sigmoid(module.height_conv(rh)) * torch.sigmoid(module.width_conv(rw.permute(0, 1, 3, 2)))
    assert torch.allclose(full, module(x), atol=1e-6)
    assert torch.allclose(rows, torch.sigmoid(module.height_conv(rh))[..., 0].mean(1), atol=1e-6)


@pytest.mark.parametrize("cid, size", [("B-VGG16+CA@L", 14), ("P3", 14), ("P5", 7)])
def test_gradcam_layer_and_shapes(cid, size):
    model = CandidateModel(get_candidate(cid), pretrained=False)
    with torch.no_grad():
        model.gate.gamma.fill_(0.5)
    out = a.forward_maps(model, torch.rand(3, 3, 224, 224), torch.device("cpu"))
    assert out["pred"].shape == (3,)
    assert out["cam_relu"].shape == (3, size, size)
    assert (out["cam_relu"] >= 0).all() and (out["cam_abs"] >= out["cam_relu"] - 1e-9).all()
    if cid != "P5":
        ca = 14 if cid == "B-VGG16+CA@L" else 28
        assert out["ca_rows"].shape == (3, ca) and out["ca_cols"].shape == (3, ca)
    # forward_maps leaves no hooks behind
    module = a.gradcam_module(model)
    assert not module._forward_hooks


def test_randomise_changes_head_and_last_stage():
    from src.training.train_fvei_finalists import last_stage

    model = CandidateModel(get_candidate("B-VGG16+CA@L"), pretrained=False)
    head_before = model.head[2].weight.clone()
    stage_before = [p.clone() for p in last_stage(model).parameters()]
    with torch.no_grad():
        model.gate.gamma.fill_(0.3)
    a.randomise(model, stage=1)
    assert float(model.gate.gamma) == 0.0
    assert not torch.equal(head_before, model.head[2].weight)
    assert all(torch.equal(p, q) for p, q in zip(stage_before, last_stage(model).parameters()))
    a.randomise(model, stage=2)
    assert not all(torch.equal(p, q) for p, q in zip(stage_before, last_stage(model).parameters()))


def test_normalise_by_max_and_summary():
    maps = np.array([[[0.0, 2.0]], [[0.0, 0.0]]])
    out = a.normalise_by_max(maps)
    assert out[0].max() == 1.0 and out[1].max() == 0.0
    values = np.array([0.2, np.nan, 0.4, 0.6])
    s = a.summarise(values, np.array(["a", "a", "b", "c"]), np.array([50, 50, 80, 80]))
    assert s["n"] == 3 and s["n_undefined"] == 1
    assert s["mean"] == pytest.approx(0.4)
    assert s["mean_by_level"] == {"50": pytest.approx(0.2), "80": pytest.approx(0.5)}
