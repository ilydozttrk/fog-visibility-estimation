"""
train_fvei_finalists.py

Extended study, real-world stage: FVEI fine-tuning of the finalists
and selection of the paper model (docs/EXTENDED_STUDY_PROTOCOL.md,
Sections 8.1-8.3). Implementation details that the protocol leaves
open are fixed in Section 13 before any finalist is trained.

Finalists (8.1)
---------------
The 3 candidates with the lowest mean inner-validation MAE in
results/cv/analysis/candidates.csv, plus B-VGG16 and B-R50v2.

Training (8.2, identical for every finalist)
--------------------------------------------
- ImageNet weights (V1/V2 as in the candidate), gamma_0 = 0, new head
- trainable: last convolutional stage (VGG Block 5 / ResNet layer4),
  attention module (if any) and head; everything else frozen
- LR 1e-5 for the last stage, 1e-4 for head and attention
- Adam, weight decay 1e-5, L1 loss, batch 16, 20 epochs
- BatchNorm layers of the pretrained backbone stay in eval mode
- best validation epoch per seed; seeds 42, 7, 123
- data: locked manifest, train 2 245 / validation 480.
  The test split is never loaded by this script.

Usage
-----
python -m src.training.train_fvei_finalists --zip-path <FVEI.zip> --dry-run
python -m src.training.train_fvei_finalists --zip-path <FVEI.zip>
python -m src.training.train_fvei_finalists --select

Outputs
-------
results/fvei/finalists/<candidate>/seed_<s>/
    summary.json, history.csv, val_predictions.csv, best.pth
results/fvei/finalists/selection.json        (--select, Section 8.3)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam

from src.models.cv_candidates import CandidateModel, get_candidate
from src.training.config import BATCH_SIZE, DEVICE, IMAGE_SIZE, WEIGHT_DECAY
from src.training.dataloader import get_transforms
from src.training.fvei_dataloader import DEFAULT_MANIFEST, FVEIDataset
from src.training.utils import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATES_CSV = PROJECT_ROOT / "results" / "cv" / "analysis" / "candidates.csv"
FINALISTS_DIR = PROJECT_ROOT / "results" / "fvei" / "finalists"
SELECTION_PATH = FINALISTS_DIR / "selection.json"

TOP_SYNTHETIC = 3
OFFICIAL_MODELS = ("B-VGG16", "B-R50v2")
SEEDS = (42, 7, 123)
EPOCHS = 20
LAST_STAGE_LR = 1e-5
HEAD_LR = 1e-4
DRY_RUN_BATCHES = 10


# =============================================================================
# Finalists (Section 8.1)
# =============================================================================

def select_finalists(table: pd.DataFrame) -> list[str]:
    """Top 3 by mean inner-validation MAE (ties: fewer parameters), then the officials."""

    ranked = table.sort_values(
        ["mean_validation_mae_m", "total_parameters", "trainable_parameters", "candidate_id"]
    )
    finalists = ranked["candidate_id"].head(TOP_SYNTHETIC).tolist()
    finalists += [cid for cid in OFFICIAL_MODELS if cid not in finalists]
    return finalists


def load_finalists(path: Path = CANDIDATES_CSV) -> list[str]:
    return select_finalists(pd.read_csv(path))


# =============================================================================
# Model configuration (Section 8.2)
# =============================================================================

def last_stage(model: CandidateModel) -> nn.Module:
    """VGG Block 5 (convolutions after the 4th max pool) or ResNet layer4."""

    candidate = model.candidate

    if candidate.backbone.startswith("vgg"):
        # prefix + rest are consecutive slices of backbone.features
        features = list(model.prefix) + list(model.rest)
        pools = [i for i, m in enumerate(features) if isinstance(m, nn.MaxPool2d)]
        return nn.ModuleList(features[pools[-2] + 1:])

    if candidate.placement == "L":
        return model.prefix[-1]
    if candidate.placement == "R-M":
        return model.rest
    raise ValueError(f"Unknown placement {candidate.placement}.")


def configure_fvei(model: CandidateModel) -> dict[str, int]:
    """Freeze the backbone except its last stage; head and gate stay trainable."""

    for parameter in list(model.prefix.parameters()) + list(model.rest.parameters()):
        parameter.requires_grad = False
    for parameter in last_stage(model).parameters():
        parameter.requires_grad = True
    for parameter in list(model.gate.parameters()) + list(model.head.parameters()):
        parameter.requires_grad = True

    return parameter_counts(model)


def parameter_counts(model: CandidateModel) -> dict[str, int]:
    def count(parameters):
        return sum(p.numel() for p in parameters if p.requires_grad)

    return {
        "total": sum(p.numel() for p in model.parameters()),
        "last_stage": count(last_stage(model).parameters()),
        "attention": count(model.gate.parameters()),
        "head": count(model.head.parameters()),
        "trainable": count(model.parameters()),
    }


def parameter_groups(model: CandidateModel) -> list[dict]:
    head_and_attention = [
        p for p in list(model.gate.parameters()) + list(model.head.parameters())
        if p.requires_grad
    ]
    return [
        {"params": [p for p in last_stage(model).parameters() if p.requires_grad],
         "lr": LAST_STAGE_LR},
        {"params": head_and_attention, "lr": HEAD_LR},
    ]


def set_fvei_train_mode(model: CandidateModel) -> None:
    """Train mode, but BatchNorm of the pretrained backbone keeps its statistics."""

    model.train()
    for part in (model.prefix, model.rest):
        for module in part.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def build_finalist(candidate_id: str, seed: int, pretrained: bool = True) -> CandidateModel:
    set_seed(seed)
    model = CandidateModel(get_candidate(candidate_id), pretrained=pretrained)
    configure_fvei(model)
    return model


# =============================================================================
# Data
# =============================================================================

def preload(dataset: FVEIDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decode and preprocess every image once. The transforms are
    deterministic (resize + normalise, no augmentation), so this is exact.
    """

    images = torch.empty((len(dataset), 3, IMAGE_SIZE, IMAGE_SIZE))
    targets = torch.empty(len(dataset))
    for index in range(len(dataset)):
        images[index], targets[index] = dataset[index]
    return images, targets


def load_data(zip_path: Path, manifest: Path) -> dict:
    transform = get_transforms(image_size=IMAGE_SIZE)
    data = {}
    for split in ("train", "val"):
        dataset = FVEIDataset(zip_path, manifest, split, transform)
        images, targets = preload(dataset)
        data[split] = {
            "images": images,
            "targets": targets,
            "members": [row["zip_member"] for row in dataset.rows],
        }
    return data


# =============================================================================
# Training
# =============================================================================

def train_epoch(model, images, targets, optimizer, loss_function, generator, max_batches=None):
    set_fvei_train_mode(model)
    order = torch.randperm(len(images), generator=generator)
    total, count = 0.0, 0

    for batch_index, start in enumerate(range(0, len(order), BATCH_SIZE)):
        if max_batches is not None and batch_index >= max_batches:
            break
        index = order[start:start + BATCH_SIZE]
        x = images[index].to(DEVICE, non_blocking=True)
        y = targets[index].to(DEVICE, non_blocking=True)

        loss = loss_function(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(index)
        count += len(index)

    return total / max(count, 1)


@torch.no_grad()
def predict(model, images, max_batches=None) -> np.ndarray:
    model.eval()
    outputs = []
    for batch_index, start in enumerate(range(0, len(images), BATCH_SIZE)):
        if max_batches is not None and batch_index >= max_batches:
            break
        outputs.append(model(images[start:start + BATCH_SIZE].to(DEVICE)).cpu())
    return torch.cat(outputs).numpy()


def train_run(candidate_id: str, seed: int, data: dict, out_dir: Path) -> dict:
    model = build_finalist(candidate_id, seed).to(DEVICE)
    counts = parameter_counts(model)
    optimizer = Adam(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    loss_function = nn.L1Loss()
    generator = torch.Generator().manual_seed(seed)

    train, val = data["train"], data["val"]
    val_targets = val["targets"].numpy()

    best_mae, best_epoch, best_predictions = float("inf"), 0, None
    history = []
    out_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        train_mae = train_epoch(
            model, train["images"], train["targets"], optimizer, loss_function, generator
        )
        predictions = predict(model, val["images"])
        val_mae = float(np.mean(np.abs(predictions - val_targets)))
        history.append({"epoch": epoch, "train_mae": train_mae, "validation_mae": val_mae})

        if val_mae < best_mae:
            best_mae, best_epoch, best_predictions = val_mae, epoch, predictions
            torch.save(
                {
                    "candidate_id": candidate_id,
                    "seed": seed,
                    "epoch": epoch,
                    "validation_mae": val_mae,
                    "model_state_dict": model.state_dict(),
                    "test_used_for_selection": False,
                },
                out_dir / "best.pth",
            )

    seconds = time.perf_counter() - start_time

    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_mae", "validation_mae"])
        writer.writeheader()
        writer.writerows(history)

    pd.DataFrame({
        "zip_member": val["members"],
        "ground_truth_m": val_targets,
        "prediction_m": best_predictions,
        "absolute_error_m": np.abs(best_predictions - val_targets),
    }).to_csv(out_dir / "val_predictions.csv", index=False)

    candidate = get_candidate(candidate_id)
    gamma = model.gate.gamma.detach() if hasattr(model.gate, "gamma") else None
    summary = {
        "candidate_id": candidate_id,
        "backbone": candidate.backbone,
        "weights": candidate.weights,
        "head": candidate.head,
        "mechanism": candidate.mechanism,
        "placement": candidate.placement,
        "seed": seed,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_mae_m": best_mae,
        "final_gamma": float(gamma) if gamma is not None else None,
        "parameters": counts,
        "last_stage_learning_rate": LAST_STAGE_LR,
        "head_learning_rate": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "loss_function": "L1Loss",
        "n_train": len(train["targets"]),
        "n_val": len(val_targets),
        "test_used_for_selection": False,
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "train_seconds": seconds,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def dry_run(candidate_id: str, data: dict) -> float:
    """Seconds per epoch estimated from a few training and validation batches."""

    model = build_finalist(candidate_id, SEEDS[0]).to(DEVICE)
    optimizer = Adam(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEEDS[0])
    train, val = data["train"], data["val"]

    # one warm-up batch, then timing
    train_epoch(model, train["images"], train["targets"], optimizer, nn.L1Loss(), generator, 1)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    train_epoch(model, train["images"], train["targets"], optimizer, nn.L1Loss(),
                generator, DRY_RUN_BATCHES)
    predict(model, val["images"], DRY_RUN_BATCHES)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.perf_counter() - start) / (2 * DRY_RUN_BATCHES)

    batches = -(-len(train["targets"]) // BATCH_SIZE) + -(-len(val["targets"]) // BATCH_SIZE)
    return per_batch * batches


# =============================================================================
# Paper model selection (Section 8.3)
# =============================================================================

def select_paper_model(root: Path = FINALISTS_DIR, finalists: list[str] | None = None) -> dict:
    finalists = finalists or load_finalists()
    rows = {}

    for cid in finalists:
        summaries = []
        for seed in SEEDS:
            path = root / cid / f"seed_{seed}" / "summary.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing finalist run: {path}")
            summaries.append(json.loads(path.read_text(encoding="utf-8")))

        per_seed = {s["seed"]: s["best_validation_mae_m"] for s in summaries}
        rows[cid] = {
            "mean_validation_mae_m": float(np.mean(list(per_seed.values()))),
            "validation_mae_by_seed": {str(k): v for k, v in per_seed.items()},
            "total_parameters": summaries[0]["parameters"]["total"],
        }

    paper_model = min(
        rows, key=lambda c: (rows[c]["mean_validation_mae_m"], rows[c]["total_parameters"], c)
    )
    by_seed = rows[paper_model]["validation_mae_by_seed"]
    deploy_seed = int(min(by_seed, key=lambda s: (by_seed[s], int(s))))

    return {
        "rule": "Section 8.3: lowest 3-seed mean FVEI validation MAE (ties: fewer total "
                "parameters); deployment seed = lowest validation MAE of that finalist.",
        "finalists": rows,
        "paper_model": paper_model,
        "deploy_seed": deploy_seed,
        "deploy_checkpoint": f"results/fvei/finalists/{paper_model}/seed_{deploy_seed}/best.pth",
        "test_used_for_selection": False,
        "created": date.today().isoformat(),
    }


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FVEI finalists (protocol Section 8).")
    parser.add_argument("--zip-path", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--select", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    finalists = load_finalists()
    print(f"Finalists: {', '.join(finalists)}")

    if args.select:
        if SELECTION_PATH.exists():
            raise FileExistsError(f"{SELECTION_PATH} already exists; selection is final.")
        selection = select_paper_model(FINALISTS_DIR, finalists)
        SELECTION_PATH.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"Paper model: {selection['paper_model']} (seed {selection['deploy_seed']})")
        print(f"Written: {SELECTION_PATH}")
        return

    if args.zip_path is None:
        raise SystemExit("--zip-path is required for training.")

    print("Loading FVEI train/validation images (the test split is not loaded) ...")
    data = load_data(args.zip_path, args.manifest)
    print(f"Train / val: {len(data['train']['targets'])} / {len(data['val']['targets'])}")

    if args.dry_run:
        total = 0.0
        for cid in finalists:
            seconds = dry_run(cid, data)
            total += seconds * EPOCHS * len(SEEDS)
            print(f"  {cid:<14} ~{seconds:6.1f} s/epoch")
        print(f"Estimated total: {total / 3600:.1f} h for {len(finalists) * len(SEEDS)} runs.")
        print("Dry run: nothing was saved.")
        return

    for cid in finalists:
        for seed in SEEDS:
            out_dir = FINALISTS_DIR / cid / f"seed_{seed}"
            if (out_dir / "summary.json").exists():
                print(f"  {cid:<14} seed {seed:>3} | already finished, skipped")
                continue
            summary = train_run(cid, seed, data, out_dir)
            print(
                f"  {cid:<14} seed {seed:>3} | best epoch {summary['best_epoch']:>2}/{EPOCHS} "
                f"| {summary['train_seconds'] / 60:.1f} min"
            )

    print("All finalist runs finished. Next: --select (before any test evaluation).")


if __name__ == "__main__":
    main()

