"""
train_synthetic_cv.py

Extended study, synthetic stage: 6-fold Group K-Fold training of the
47 pre-registered candidates (docs/EXTENDED_STUDY_PROTOCOL.md,
Sections 3-5, 11).

Protocol (fixed, Section 4)
---------------------------
- folds: cv_fold column of data/generated/scene_groups.csv
  outer fold k -> test; fold (k + 1) mod 6 -> inner validation;
  remaining 4 folds -> training
- frozen ImageNet backbone; only the head (and the gated attention
  module) is trained
- Adam, LR 1e-4, weight decay 1e-5, L1 loss, batch 16
- at most 200 epochs, early stopping after 20 epochs without inner
  validation improvement; the best inner-validation epoch is kept
- training seeds 42, 7, 123

The frozen part up to the attention point is computed once per
backbone and cached in memory (no augmentation, no dropout and
BatchNorm in eval mode, so this is exact; see
tests/test_cv_candidates.py).

Usage
-----
python -m src.training.train_synthetic_cv --candidate B-VGG16 --dry-run
python -m src.training.train_synthetic_cv --round 1 --dry-run
python -m src.training.train_synthetic_cv --round 1
python -m src.training.train_synthetic_cv --round 2
python -m src.training.train_synthetic_cv --round 3

Outputs (one directory per run)
-------------------------------
results/cv/primary/<candidate>/fold_<k>/seed_<s>/
    summary.json, history.csv, val_predictions.csv, test_predictions.csv

Finished runs (existing summary.json) are skipped, so an interrupted
round can be restarted with the same command.

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.models.cv_candidates import (
    ALL_CANDIDATES,
    Candidate,
    CandidateModel,
    candidates_for_round,
    get_candidate,
)
from src.training.config import (
    BATCH_SIZE,
    DEVICE,
    IMAGE_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
)
from src.training.dataloader import FogVisibilityDataset, get_transforms
from src.training.utils import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "generated"
LABELS_CSV = DATA_ROOT / "labels.csv"
SCENE_GROUPS_CSV = DATA_ROOT / "scene_groups.csv"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "cv"

N_FOLDS = 6
SEEDS = (42, 7, 123)
MAX_EPOCHS = 200
PATIENCE = 20
EVAL_BATCH_SIZE = 64

# Caches larger than this stay in CPU memory and are moved per batch.
MAX_GPU_CACHE_BYTES = 1.0e9

# Section 4.1, rule 4: above this estimate the seeds are reduced to 42 and 7.
SEED_REDUCTION_THRESHOLD_HOURS = 80.0


# =============================================================================
# Data and folds
# =============================================================================

def load_frame() -> pd.DataFrame:
    """labels.csv joined with the pre-registered scene groups and folds."""

    labels = pd.read_csv(LABELS_CSV, dtype={"scene_id": str})
    groups = pd.read_csv(SCENE_GROUPS_CSV, dtype={"scene_id": str})

    labels["scene_key"] = labels["source_dataset"] + "_" + labels["scene_id"]
    frame = labels.merge(
        groups[["scene_key", "group_id", "environment", "cv_fold"]],
        on="scene_key",
        how="left",
        validate="many_to_one",
    )

    if frame["cv_fold"].isna().any():
        missing = frame.loc[frame["cv_fold"].isna(), "scene_key"].unique()
        raise RuntimeError(f"Scenes without a fold: {list(missing)[:5]}")

    frame["cv_fold"] = frame["cv_fold"].astype(int)
    return frame.reset_index(drop=True)


def fold_indices(frame: pd.DataFrame, outer_fold: int) -> dict[str, np.ndarray]:
    """Section 3.3: test = k, inner validation = (k + 1) mod 6, rest = training."""

    validation_fold = (outer_fold + 1) % N_FOLDS
    folds = frame["cv_fold"].to_numpy()

    return {
        "train": np.flatnonzero((folds != outer_fold) & (folds != validation_fold)),
        "val": np.flatnonzero(folds == validation_fold),
        "test": np.flatnonzero(folds == outer_fold),
    }


# =============================================================================
# Cache
# =============================================================================

@torch.no_grad()
def compute_cache(prefix: nn.Module, frame: pd.DataFrame) -> torch.Tensor:
    """Frozen prefix output for every image, in frame order, on the CPU."""

    dataset = FogVisibilityDataset(
        frame[["filename", "visibility_m"]],
        data_root=DATA_ROOT,
        transform=get_transforms(IMAGE_SIZE),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    prefix.to(DEVICE).eval()
    outputs = [prefix(images.to(DEVICE)).cpu() for images, _ in loader]
    prefix.to("cpu")

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return torch.cat(outputs)


# =============================================================================
# One run
# =============================================================================

def reset_trainable_parts(model: CandidateModel, seed: int) -> None:
    """Fresh, seeded initialisation of the head and the attention module."""

    set_seed(seed)

    for part in (model.gate, model.head):
        for module in part.modules():
            if module is not part and hasattr(module, "reset_parameters"):
                module.reset_parameters()

    if hasattr(model.gate, "gamma"):
        with torch.no_grad():
            model.gate.gamma.zero_()


def trainable_state(model: CandidateModel) -> dict:
    return {
        "gate": copy.deepcopy(model.gate.state_dict()),
        "head": copy.deepcopy(model.head.state_dict()),
    }


def load_trainable_state(model: CandidateModel, state: dict) -> None:
    model.gate.load_state_dict(state["gate"])
    model.head.load_state_dict(state["head"])


@torch.no_grad()
def predict(model: CandidateModel, cache: torch.Tensor) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(cache), EVAL_BATCH_SIZE):
        batch = cache[start:start + EVAL_BATCH_SIZE].to(DEVICE, non_blocking=True)
        outputs.append(model.forward_from_cache(batch).cpu())
    return torch.cat(outputs).numpy().astype(float)


def write_predictions(path: Path, frame: pd.DataFrame, predictions: np.ndarray) -> None:
    out = frame[["filename", "scene_key", "group_id", "environment", "cv_fold"]].copy()
    out["ground_truth_m"] = frame["visibility_m"].to_numpy(dtype=float)
    out["prediction_m"] = predictions
    out["absolute_error_m"] = np.abs(predictions - out["ground_truth_m"])
    out.to_csv(path, index=False, encoding="utf-8")


def train_run(
    model: CandidateModel,
    cache: torch.Tensor,
    targets: torch.Tensor,
    frame: pd.DataFrame,
    outer_fold: int,
    seed: int,
    max_epochs: int,
    patience: int,
    output_dir: Path,
    dry_run: bool,
) -> dict:
    indices = fold_indices(frame, outer_fold)
    reset_trainable_parts(model, seed)

    train_x, train_y = cache[indices["train"]], targets[indices["train"]]
    val_x = cache[indices["val"]]
    val_y = targets[indices["val"]].numpy().astype(float)
    test_x = cache[indices["test"]]

    on_gpu = DEVICE.type == "cuda" and cache.element_size() * cache.nelement() <= MAX_GPU_CACHE_BYTES
    if on_gpu:
        train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)

    optimizer = Adam(model.trainable_parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.L1Loss()
    generator = torch.Generator().manual_seed(seed)

    best_mae, best_epoch, best_state = float("inf"), 0, None
    epochs_without_improvement, stopped_epoch = 0, max_epochs
    history = []
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.set_train_mode()
        order = torch.randperm(len(train_x), generator=generator)
        total_loss = 0.0

        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            x = train_x[batch].to(DEVICE, non_blocking=True)
            y = train_y[batch].to(DEVICE, non_blocking=True)

            loss = loss_function(model.forward_from_cache(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        validation_mae = float(np.mean(np.abs(predict(model, val_x) - val_y)))
        history.append({
            "epoch": epoch,
            "train_mae": total_loss / len(order),
            "validation_mae": validation_mae,
        })

        if validation_mae < best_mae:
            best_mae, best_epoch = validation_mae, epoch
            best_state = trainable_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            stopped_epoch = epoch
            break

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    epochs_run = len(history)

    load_trainable_state(model, best_state)
    val_predictions = predict(model, val_x)
    test_predictions = predict(model, test_x)

    test_frame = frame.iloc[indices["test"]]
    test_truth = test_frame["visibility_m"].to_numpy(dtype=float)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(output_dir / "val_predictions.csv", frame.iloc[indices["val"]], val_predictions)
    write_predictions(output_dir / "test_predictions.csv", test_frame, test_predictions)
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

    candidate = model.candidate
    summary = {
        "candidate_id": candidate.candidate_id,
        "round": candidate.round,
        "backbone": candidate.backbone,
        "weights": candidate.weights,
        "head": candidate.head,
        "mechanism": candidate.mechanism,
        "placement": candidate.placement,
        "outer_fold": outer_fold,
        "validation_fold": (outer_fold + 1) % N_FOLDS,
        "training_seed": seed,
        "n_train": int(len(indices["train"])),
        "n_val": int(len(indices["val"])),
        "n_test": int(len(indices["test"])),
        "max_epochs": max_epochs,
        "patience": patience,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "epochs_run": epochs_run,
        "converged_within_budget": stopped_epoch < max_epochs,
        "best_validation_mae_m": best_mae,
        "validation_mae_m": float(np.mean(np.abs(val_predictions - val_y))),
        "test_mae_m": float(np.mean(np.abs(test_predictions - test_truth))),
        "final_gamma": float(model.gate.gamma.detach()) if hasattr(model.gate, "gamma") else None,
        "parameters": model.parameter_counts(),
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "loss_function": "L1Loss",
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else str(DEVICE),
        "train_seconds": seconds,
        "seconds_per_epoch": seconds / epochs_run,
        "dry_run": dry_run,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# =============================================================================
# Driver
# =============================================================================

def group_by_cache(candidates: list[Candidate]) -> dict[tuple, list[Candidate]]:
    groups: dict[tuple, list[Candidate]] = {}
    for candidate in candidates:
        groups.setdefault(candidate.cache_key, []).append(candidate)
    return groups


def run(
    candidates: list[Candidate],
    folds: list[int],
    seeds: list[int],
    max_epochs: int,
    patience: int,
    output_root: Path,
    dry_run: bool,
) -> list[dict]:
    frame = load_frame()
    targets = torch.tensor(frame["visibility_m"].to_numpy(), dtype=torch.float32)
    summaries = []

    for cache_key, group in group_by_cache(candidates).items():
        pending = [
            (c, k, s) for c in group for k in folds for s in seeds
            if dry_run or not (output_root / c.candidate_id / f"fold_{k}" / f"seed_{s}" / "summary.json").exists()
        ]
        if not pending:
            print(f"[skip] {cache_key}: all runs finished")
            continue

        print(f"\n=== cache {cache_key}: {len(pending)} runs ===")
        started = time.perf_counter()
        templates = {c.candidate_id: CandidateModel(c, pretrained=True) for c in group}
        cache = compute_cache(templates[group[0].candidate_id].prefix, frame)
        cache_seconds = time.perf_counter() - started
        print(f"    cache {tuple(cache.shape)} in {cache_seconds:.1f} s")

        for candidate, outer_fold, seed in pending:
            model = templates[candidate.candidate_id]
            model.gate.to(DEVICE)
            model.rest.to(DEVICE)
            model.head.to(DEVICE)

            output_dir = output_root / candidate.candidate_id / f"fold_{outer_fold}" / f"seed_{seed}"
            summary = train_run(
                model, cache, targets, frame, outer_fold, seed,
                max_epochs, patience, output_dir, dry_run,
            )
            summary["cache_seconds"] = cache_seconds
            summaries.append(summary)
            print(
                f"    {candidate.candidate_id:18s} fold {outer_fold} seed {seed:3d} | "
                f"best epoch {summary['best_epoch']:3d}/{summary['epochs_run']:3d} | "
                f"val {summary['best_validation_mae_m']:7.2f} m | "
                f"{summary['seconds_per_epoch']:.2f} s/epoch"
            )

        del templates, cache
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    return summaries


def print_estimate(summaries: list[dict], max_epochs: int) -> None:
    """Upper-bound estimate for the full study: every run uses all epochs."""

    per_candidate = {}
    for s in summaries:
        per_candidate.setdefault(s["candidate_id"], []).append(s["seconds_per_epoch"])

    runs_per_candidate = N_FOLDS * len(SEEDS)
    total_hours = 0.0
    print("\n=== time estimate (upper bound: every run reaches the epoch cap) ===")
    for candidate in ALL_CANDIDATES:
        if candidate.candidate_id not in per_candidate:
            continue
        seconds = float(np.mean(per_candidate[candidate.candidate_id]))
        hours = seconds * max_epochs * runs_per_candidate / 3600
        total_hours += hours
        print(f"  {candidate.candidate_id:18s} {seconds:6.3f} s/epoch -> {hours:6.2f} h")

    measured = len(per_candidate)
    print(f"\n  measured candidates: {measured} / {len(ALL_CANDIDATES)}")
    print(f"  upper bound for measured candidates: {total_hours:.1f} GPU hours")
    print(f"  seed-reduction threshold (Section 4.1): {SEED_REDUCTION_THRESHOLD_HOURS:.0f} GPU hours")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, action="append", choices=(1, 2, 3))
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--dry-run", action="store_true",
                        help="fold 0, seed 42, 3 epochs; writes to results/cv/dry_run")
    parser.add_argument("--dry-run-epochs", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    candidates: list[Candidate] = []
    for round_number in args.round or []:
        candidates.extend(candidates_for_round(round_number))
    for candidate_id in args.candidate or []:
        candidates.append(get_candidate(candidate_id))
    if not candidates:
        raise SystemExit("Give --round and/or --candidate.")
    candidates = list(dict.fromkeys(candidates))

    if args.dry_run:
        folds, seeds, epochs = [0], [42], args.dry_run_epochs
        output_root = OUTPUT_ROOT / "dry_run"
    else:
        if args.max_epochs != MAX_EPOCHS or args.patience != PATIENCE or tuple(args.seeds) not in (SEEDS, (42, 7)):
            raise SystemExit("Epoch budget, patience and seeds are fixed by the protocol (Section 4).")
        folds, seeds, epochs = args.folds, args.seeds, args.max_epochs
        output_root = OUTPUT_ROOT / "primary"

    print(f"device: {DEVICE} | candidates: {len(candidates)} | folds {folds} | seeds {seeds}")
    summaries = run(candidates, folds, seeds, epochs, args.patience, output_root, args.dry_run)

    if args.dry_run and summaries:
        print_estimate(summaries, MAX_EPOCHS)


if __name__ == "__main__":
    main()