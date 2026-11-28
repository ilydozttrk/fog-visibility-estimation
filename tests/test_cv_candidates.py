"""
Tests for the extended-study candidate registry and model builder
(src/models/cv_candidates.py). No pretrained weights are downloaded.
"""

from functools import lru_cache

import pytest
import torch

from src.models.cv_candidates import (
    ALL_CANDIDATES,
    ROUND1,
    ROUND2,
    ROUND3,
    WEIGHT_NAMES,
    CandidateModel,
    get_candidate,
)


@lru_cache(maxsize=None)
def build(candidate_id: str) -> CandidateModel:
    torch.manual_seed(0)
    model = CandidateModel(get_candidate(candidate_id), pretrained=False)
    model.eval()
    return model


def images(batch: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(batch, 3, 224, 224, generator=generator)


# ---------------------------------------------------------------- registry

def test_candidate_counts_match_protocol():
    assert (len(ROUND1), len(ROUND2), len(ROUND3)) == (10, 30, 7)
    assert len(ALL_CANDIDATES) == 47
    assert len({c.candidate_id for c in ALL_CANDIDATES}) == 47


def test_round2_is_full_factorial_over_round1():
    for base in ROUND1:
        mechanisms = {
            c.mechanism for c in ROUND2 if c.base_id == base.candidate_id
        }
        assert mechanisms == {"SE", "CBAM", "CA"}


def test_only_r50v2_uses_v2_weights():
    v2 = {c.candidate_id for c in ROUND1 if c.weights == "V2"}
    assert v2 == {"B-R50v2"}
    assert set(WEIGHT_NAMES.values()) == {"IMAGENET1K_V1", "IMAGENET1K_V2"}


def test_round3_placements():
    placements = {c.candidate_id: (c.backbone, c.weights, c.placement) for c in ROUND3}
    assert placements["P4"] == ("vgg16", "V1", "V-E")
    assert {placements[p] for p in ("P1", "P2", "P3")} == {("vgg16", "V1", "V-M")}
    assert {placements[p] for p in ("P5", "P6", "P7")} == {("resnet50", "V1", "R-M")}


# ---------------------------------------------------------------- shapes

@pytest.mark.parametrize(
    "candidate_id, shape",
    [
        ("B-VGG11", (512, 14, 14)),
        ("B-VGG16", (512, 14, 14)),
        ("B-VGG19", (512, 14, 14)),
        ("P1", (512, 28, 28)),
        ("P4", (256, 56, 56)),
        ("B-R18", (512, 7, 7)),
        ("B-R50v1", (2048, 7, 7)),
        ("P5", (1024, 14, 14)),
    ],
)
def test_attention_point_shape(candidate_id, shape):
    with torch.no_grad():
        cached = build(candidate_id).prefix(images(1))
    assert tuple(cached.shape[1:]) == shape


@pytest.mark.parametrize(
    "candidate_id, trainable",
    [
        ("B-VGG16", 12_911_361),   # same head as the original VGG16 model
        ("B-VGG16G", 328_449),
        ("B-R50v2", 1_114_881),    # same head as the original ResNet50 model
    ],
)
def test_trainable_parameter_counts(candidate_id, trainable):
    assert build(candidate_id).parameter_counts()["trainable"] == trainable


# ---------------------------------------------------------------- protocol checks

CHECKED = ["B-VGG16", "B-VGG16+CA@L", "B-R50v1+CBAM@L", "B-R18+SE@L", "P1", "P4", "P7"]


@pytest.mark.parametrize("candidate_id", CHECKED)
def test_cached_path_matches_full_model(candidate_id):
    model = build(candidate_id)
    x = images()
    with torch.no_grad():
        full = model(x)
        cached = model.forward_from_cache(model.prefix(x))
    assert torch.allclose(full, cached, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "candidate_id", [c for c in CHECKED if get_candidate(c).mechanism is not None]
)
def test_gate_is_identity_at_start(candidate_id):
    model = build(candidate_id)
    assert float(model.gate.gamma.detach()) == 0.0
    x = images()
    with torch.no_grad():
        cached = model.prefix(x)
        gated = model.forward_from_cache(cached)
        without_gate = model.head(model.rest(cached)).squeeze(1)
    assert torch.allclose(gated, without_gate, rtol=0, atol=1e-6)


@pytest.mark.parametrize("candidate_id", ["B-VGG16+SE@L", "P5"])
def test_only_head_and_gate_receive_gradients(candidate_id):
    torch.manual_seed(0)
    model = CandidateModel(get_candidate(candidate_id), pretrained=False)
    model.set_train_mode()
    model(images()).sum().backward()

    for parameter in list(model.prefix.parameters()) + list(model.rest.parameters()):
        assert not parameter.requires_grad
        assert parameter.grad is None

    for parameter in list(model.head.parameters()) + list(model.gate.parameters()):
        assert parameter.requires_grad
        assert parameter.grad is not None

    assert float(model.gate.gamma.grad.abs()) > 0.0


def test_frozen_batchnorm_stays_in_eval_mode():
    model = build("P7")
    model.set_train_mode()
    try:
        frozen_bn = [
            m for part in (model.prefix, model.rest) for m in part.modules()
            if isinstance(m, torch.nn.BatchNorm2d)
        ]
        assert frozen_bn and not any(m.training for m in frozen_bn)
        assert model.head.training and model.gate.training
    finally:
        model.eval()