"""
cv_candidates.py

Candidate registry and model builder for the extended study
(docs/EXTENDED_STUDY_PROTOCOL.md, Section 5).

Every candidate is split into three parts:

    prefix : frozen ImageNet layers up to the attention point.
             Its output is cached once per backbone, because the
             backbone is frozen and has no augmentation or dropout.
    gate   : optional gated attention, Y = (1 - g) * X + g * A(X),
             with g initialised to 0 (identity at the start).
    rest   : frozen layers after the attention point, then the
             trainable regression head.

model(x) == model.forward_from_cache(model.prefix(x)) holds exactly;
tests/test_cv_candidates.py checks it.

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision import models

from src.models.attention import CBAM, CoordinateAttention, SEBlock
from src.training.config import (
    DROPOUT_RATE,
    REGRESSION_HIDDEN_DIM_1,
    REGRESSION_HIDDEN_DIM_2,
)


# =============================================================================
# Registry
# =============================================================================

@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    round: int
    backbone: str        # vgg11, vgg13, vgg16, vgg19, resnet18, ...
    weights: str         # "V1" or "V2"
    head: str            # "flatten" or "gap"
    mechanism: str | None = None   # None, "SE", "CBAM", "CA"
    placement: str = "L"           # "L", "V-M", "V-E", "R-M"

    @property
    def base_id(self) -> str:
        """Id of the candidate without attention (same backbone/head)."""
        return BASE_ID_BY_SETUP[(self.backbone, self.weights, self.head)]

    @property
    def cache_key(self) -> tuple[str, str, str]:
        """Candidates with the same key share one cached prefix output."""
        return (self.backbone, self.weights, self.placement)


ROUND1 = (
    Candidate("B-VGG11", 1, "vgg11", "V1", "flatten"),
    Candidate("B-VGG13", 1, "vgg13", "V1", "flatten"),
    Candidate("B-VGG16", 1, "vgg16", "V1", "flatten"),
    Candidate("B-VGG19", 1, "vgg19", "V1", "flatten"),
    Candidate("B-VGG16G", 1, "vgg16", "V1", "gap"),
    Candidate("B-R18", 1, "resnet18", "V1", "gap"),
    Candidate("B-R34", 1, "resnet34", "V1", "gap"),
    Candidate("B-R50v1", 1, "resnet50", "V1", "gap"),
    Candidate("B-R50v2", 1, "resnet50", "V2", "gap"),
    Candidate("B-R101", 1, "resnet101", "V1", "gap"),
)

BASE_ID_BY_SETUP = {(c.backbone, c.weights, c.head): c.candidate_id for c in ROUND1}

MECHANISMS = ("SE", "CBAM", "CA")

ROUND2 = tuple(
    Candidate(
        f"{base.candidate_id}+{mechanism}@L", 2,
        base.backbone, base.weights, base.head, mechanism, "L",
    )
    for base in ROUND1
    for mechanism in MECHANISMS
)

ROUND3 = (
    Candidate("P1", 3, "vgg16", "V1", "flatten", "SE", "V-M"),
    Candidate("P2", 3, "vgg16", "V1", "flatten", "CBAM", "V-M"),
    Candidate("P3", 3, "vgg16", "V1", "flatten", "CA", "V-M"),
    Candidate("P4", 3, "vgg16", "V1", "flatten", "CA", "V-E"),
    Candidate("P5", 3, "resnet50", "V1", "gap", "SE", "R-M"),
    Candidate("P6", 3, "resnet50", "V1", "gap", "CBAM", "R-M"),
    Candidate("P7", 3, "resnet50", "V1", "gap", "CA", "R-M"),
)

ALL_CANDIDATES = ROUND1 + ROUND2 + ROUND3
CANDIDATES_BY_ID = {c.candidate_id: c for c in ALL_CANDIDATES}


def get_candidate(candidate_id: str) -> Candidate:
    try:
        return CANDIDATES_BY_ID[candidate_id]
    except KeyError:
        raise ValueError(f"Unknown candidate '{candidate_id}'.") from None


def candidates_for_round(round_number: int) -> tuple[Candidate, ...]:
    return {1: ROUND1, 2: ROUND2, 3: ROUND3}[round_number]


# =============================================================================
# Building blocks
# =============================================================================

ATTENTION_REDUCTION_RATIO = 16
CBAM_SPATIAL_KERNEL_SIZE = 7


class GatedAttention(nn.Module):
    """Y = (1 - gamma) * X + gamma * A(X), gamma starts at 0."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.attention = attention
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.gamma) * x + self.gamma * self.attention(x)


def build_attention(mechanism: str, channels: int) -> nn.Module:
    if mechanism == "SE":
        return SEBlock(channels, reduction_ratio=ATTENTION_REDUCTION_RATIO)
    if mechanism == "CBAM":
        return CBAM(
            channels,
            reduction_ratio=ATTENTION_REDUCTION_RATIO,
            spatial_kernel_size=CBAM_SPATIAL_KERNEL_SIZE,
        )
    if mechanism == "CA":
        return CoordinateAttention(channels)
    raise ValueError(f"Unknown attention mechanism '{mechanism}'.")


def build_head(head: str, channels: int) -> nn.Sequential:
    """flatten: pool to 7x7 then flatten; gap: global average pool."""

    if head == "flatten":
        pool, input_features = nn.AdaptiveAvgPool2d(7), channels * 7 * 7
    elif head == "gap":
        pool, input_features = nn.AdaptiveAvgPool2d(1), channels
    else:
        raise ValueError(f"Unknown head '{head}'.")

    return nn.Sequential(
        pool,
        nn.Flatten(),
        nn.Linear(input_features, REGRESSION_HIDDEN_DIM_1),
        nn.ReLU(inplace=True),
        nn.Dropout(DROPOUT_RATE),
        nn.Linear(REGRESSION_HIDDEN_DIM_1, REGRESSION_HIDDEN_DIM_2),
        nn.ReLU(inplace=True),
        nn.Dropout(DROPOUT_RATE),
        nn.Linear(REGRESSION_HIDDEN_DIM_2, 1),
    )


# torchvision constructor and weight enum per backbone; DEFAULT is never used.
BACKBONES = {
    "vgg11": (models.vgg11, models.VGG11_Weights),
    "vgg13": (models.vgg13, models.VGG13_Weights),
    "vgg16": (models.vgg16, models.VGG16_Weights),
    "vgg19": (models.vgg19, models.VGG19_Weights),
    "resnet18": (models.resnet18, models.ResNet18_Weights),
    "resnet34": (models.resnet34, models.ResNet34_Weights),
    "resnet50": (models.resnet50, models.ResNet50_Weights),
    "resnet101": (models.resnet101, models.ResNet101_Weights),
}

WEIGHT_NAMES = {"V1": "IMAGENET1K_V1", "V2": "IMAGENET1K_V2"}

# VGG16 features indices for the earlier placements (Section 5.1).
VGG16_PLACEMENT_SPLIT = {"V-M": 23, "V-E": 16}


def _load_backbone(candidate: Candidate, pretrained: bool) -> nn.Module:
    constructor, weight_enum = BACKBONES[candidate.backbone]
    weights = weight_enum[WEIGHT_NAMES[candidate.weights]] if pretrained else None
    return constructor(weights=weights)


def _split_backbone(
    candidate: Candidate, backbone: nn.Module
) -> tuple[nn.Module, nn.Module, int]:
    """Return (prefix, frozen rest before the head, channels at the attention point)."""

    if candidate.backbone.startswith("vgg"):
        features = backbone.features
        if candidate.placement == "L":
            # last conv ReLU, before the last max pool -> 512 x 14 x 14
            split = len(features) - 1
        else:
            split = VGG16_PLACEMENT_SPLIT[candidate.placement]
        prefix, rest = features[:split], features[split:]
        channels = [m for m in prefix if isinstance(m, nn.Conv2d)][-1].out_channels
        return prefix, rest, channels

    stem = [backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3]
    if candidate.placement == "L":
        prefix, rest = nn.Sequential(*stem, backbone.layer4), nn.Identity()
        channels = backbone.fc.in_features
    elif candidate.placement == "R-M":
        prefix, rest = nn.Sequential(*stem), backbone.layer4
        channels = backbone.fc.in_features // 2
    else:
        raise ValueError(f"Placement {candidate.placement} is not defined for ResNet.")
    return prefix, rest, channels


# =============================================================================
# Model
# =============================================================================

class CandidateModel(nn.Module):
    """prefix (frozen) -> gate (optional) -> rest (frozen) -> head."""

    def __init__(self, candidate: Candidate, pretrained: bool = True) -> None:
        super().__init__()
        self.candidate = candidate

        backbone = _load_backbone(candidate, pretrained)
        self.prefix, self.rest, attention_channels = _split_backbone(candidate, backbone)

        self.gate = (
            GatedAttention(build_attention(candidate.mechanism, attention_channels))
            if candidate.mechanism is not None
            else nn.Identity()
        )

        head_channels = (
            backbone.fc.in_features if candidate.backbone.startswith("resnet") else 512
        )
        self.head = build_head(candidate.head, head_channels)

        for module in (self.prefix, self.rest):
            for parameter in module.parameters():
                parameter.requires_grad = False

    def forward_from_cache(self, cached: torch.Tensor) -> torch.Tensor:
        return self.head(self.rest(self.gate(cached))).squeeze(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_from_cache(self.prefix(images))

    def set_train_mode(self) -> None:
        """Head and attention train; frozen parts (and their BatchNorm) stay in eval."""
        self.train()
        self.prefix.eval()
        self.rest.eval()

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.trainable_parameters())
        return {"total": total, "trainable": trainable}