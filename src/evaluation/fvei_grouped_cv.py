"""
fvei_grouped_cv.py

Extended study, Section 8.5 steps 2-4 (docs/EXTENDED_STUDY_PROTOCOL.md;
implementation fixed in the Section 13 row of 08.12.2026, commit a17a75d,
before any of this was computed).

Step 2  The FVEI owner confirmed (07.12.2026) that all images come from a
        single scene, so every image belongs to one camera and the only
        grouping is the day (calendar date of the OCR-read on-screen stamp).
        Leave-camera-out runs are impossible and are not performed.
Step 3  Descriptive leakage: how many locked-test images share a day with a
        training image, and how close in time the nearest training frame is.
        No model is run.
Step 4  P7 and B-VGG16 are retrained (Section 8.2 settings) in 5-fold CV on
        train + validation (2 725 images, levels 0-3) with two schemes:
        "grouped"  StratifiedGroupKFold (day groups), and
        "random"   StratifiedKFold (comparison).
        The inner validation set (best epoch) is the first held-out fold of
        the same splitter applied to the training part. The locked test and
        the 500 m group are never loaded here.
        Each best model predicts its held-out fold twice: original and with
        the stamp region masked (ImageNet mean colour, before resizing).

Usage
-----
python -m src.evaluation.fvei_grouped_cv leakage
python -m src.evaluation.fvei_grouped_cv train --zip-path "data/raw/fvei_source/fog open data.zip" [--dry-run]
python -m src.evaluation.fvei_grouped_cv analyze

Outputs (results/fvei/finalists/grouped_cv/)
--------------------------------------------
leakage.json                      aggregate only (committed)
analysis.json, metrics.csv        aggregate only (committed)
runs/<scheme>/<model>/fold_<k>/seed_<s>/summary.json, history.csv (committed)
folds.csv, runs/**/predictions.csv, oof_predictions.csv
                                  per image: never committed (rule 5)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "fvei" / "fvei_final_split_manifest.csv"
OCR_READINGS_PATH = (
    PROJECT_ROOT / "results" / "fvei" / "finalists" / "timestamp_ocr" / "ocr_readings.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "fvei" / "finalists" / "grouped_cv"
LEAKAGE_PATH = OUTPUT_DIR / "leakage.json"
FOLDS_PATH = OUTPUT_DIR / "folds.csv"
RUNS_DIR = OUTPUT_DIR / "runs"
OOF_PATH = OUTPUT_DIR / "oof_predictions.csv"
ANALYSIS_PATH = OUTPUT_DIR / "analysis.json"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"

MODELS = ("P7", "B-VGG16")
SCHEMES = ("grouped", "random")
SEEDS = (42, 7, 123)
N_FOLDS = 5
SPLIT_SEED = 42
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42
LEVELS = (0, 1, 2, 3)

FRAME_SIZE = (1920, 1080)
# x 1020-1840, y 30-110 inclusive (PIL boxes exclude the right/bottom edge)
STAMP_MASK_BOX = (1020, 30, 1841, 111)
MASK_FILL_RGB = (124, 116, 104)        # ImageNet mean x 255, ~0 after normalisation
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GAP_THRESHOLDS_MIN = (10, 60)


# =============================================================================
# Days (step 2)
# =============================================================================

def load_days(manifest_path: Path = MANIFEST_PATH, readings_path: Path = OCR_READINGS_PATH) -> pd.DataFrame:
    """Manifest rows (all splits except the similarity exclusions) with stamp time and day."""

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    manifest = manifest[manifest["split"].isin(["train", "val", "test", "ceiling_eval"])]
    readings = pd.read_csv(readings_path)[["zip_member", "timestamp", "valid_datetime"]]
    table = manifest.merge(readings, on="zip_member", how="left", validate="one_to_one")

    missing = table["timestamp"].isna().sum()
    if missing:
        raise ValueError(f"{missing} manifest images have no OCR reading.")
    if not table["valid_datetime"].astype(bool).all():
        raise ValueError("Some stamps are not valid date-times; the rule forbids correcting them.")

    table["time"] = pd.to_datetime(table["timestamp"], format="%Y-%m-%d %H:%M:%S")
    table["day"] = table["time"].dt.strftime("%Y-%m-%d")
    return table.reset_index(drop=True)


# =============================================================================
# Leakage (step 3)
# =============================================================================

def nearest_gap_minutes(query: pd.Series, reference: pd.Series) -> np.ndarray:
    """Absolute time to the nearest reference frame, in minutes."""

    ref = np.sort(reference.to_numpy(dtype="datetime64[s]").astype(np.int64))
    q = query.to_numpy(dtype="datetime64[s]").astype(np.int64)
    pos = np.searchsorted(ref, q)
    left = ref[np.clip(pos - 1, 0, len(ref) - 1)]
    right = ref[np.clip(pos, 0, len(ref) - 1)]
    return np.minimum(np.abs(q - left), np.abs(q - right)) / 60.0


def gap_summary(gaps: np.ndarray) -> dict:
    summary = {
        "median": float(np.median(gaps)),
        "q1": float(np.percentile(gaps, 25)),
        "q3": float(np.percentile(gaps, 75)),
        "max": float(np.max(gaps)),
    }
    for threshold in GAP_THRESHOLDS_MIN:
        summary[f"share_le_{threshold}_min"] = float(np.mean(gaps <= threshold))
    return summary


def shared_day_summary(query: pd.DataFrame, reference: pd.DataFrame) -> dict:
    shared = query["day"].isin(set(reference["day"]))
    by_level = {
        str(level): {
            "n": int((query["level"] == level).sum()),
            "n_shared_day": int(shared[query["level"] == level].sum()),
        }
        for level in sorted(query["level"].unique())
    }
    return {
        "n": int(len(query)),
        "n_shared_day": int(shared.sum()),
        "share_shared_day": float(shared.mean()),
        "by_level": by_level,
    }


def leakage(table: pd.DataFrame) -> dict:
    splits = {name: table[table["split"] == name] for name in ("train", "val", "test", "ceiling_eval")}
    train, val = splits["train"], splits["val"]
    train_val = pd.concat([train, val])

    days = {}
    for name, part in splits.items():
        if part.empty:
            continue
        per_day = part.groupby("day").size()
        days[name] = {
            "n_images": int(len(part)),
            "n_days": int(per_day.size),
            "images_per_day_median": float(per_day.median()),
            "images_per_day_max": int(per_day.max()),
        }

    result = {
        "protocol": "Section 8.5 step 3 (Section 13 row 08.12.2026); descriptive, no model is run",
        "group": "day = calendar date of the OCR-read stamp; single camera (FVEI owner, 07.12.2026)",
        "n_days_all": int(table["day"].nunique()),
        "days": days,
        "target": {},
        "created": date.today().isoformat(),
    }
    for name in ("test", "val", "ceiling_eval"):
        part = splits[name]
        if part.empty:
            continue
        entry = {"shared_day_with_train": shared_day_summary(part, train),
                 "nearest_train_gap_minutes": gap_summary(nearest_gap_minutes(part["time"], train["time"]))}
        if name != "val":
            entry["shared_day_with_train_val"] = shared_day_summary(part, train_val)
            entry["nearest_train_val_gap_minutes"] = gap_summary(
                nearest_gap_minutes(part["time"], train_val["time"])
            )
        result["target"][name] = entry
    return result


# =============================================================================
# Folds (step 4)
# =============================================================================

def make_splitter(scheme: str):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if scheme == "grouped":
        return StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    if scheme == "random":
        return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    raise ValueError(f"Unknown scheme {scheme}.")


def split(scheme: str, levels: np.ndarray, days: np.ndarray):
    """Yield (held_out_indices) for each of the N_FOLDS folds."""

    splitter = make_splitter(scheme)
    groups = days if scheme == "grouped" else None
    for _, held_out in splitter.split(np.zeros(len(levels)), levels, groups=groups):
        yield np.sort(held_out)


def make_folds(table: pd.DataFrame) -> pd.DataFrame:
    """
    Outer fold and inner role for every train+val image, per scheme.
    Columns: zip_member, level, visibility_m, day, <scheme>_fold,
    and for each outer fold k: <scheme>_inner_val_k (True if the image is
    the inner validation of fold k; only meaningful outside fold k).
    """

    data = table[table["split"].isin(["train", "val"])].sort_values("zip_member").reset_index(drop=True)
    levels = data["level"].to_numpy()
    days = data["day"].to_numpy()
    folds = data[["zip_member", "level", "visibility_m", "day"]].copy()

    for scheme in SCHEMES:
        outer = np.full(len(data), -1)
        for k, held_out in enumerate(split(scheme, levels, days)):
            outer[held_out] = k
        folds[f"{scheme}_fold"] = outer

        for k in range(N_FOLDS):
            train_part = np.flatnonzero(outer != k)
            inner_held_out = next(split(scheme, levels[train_part], days[train_part]))
            inner = np.zeros(len(data), dtype=bool)
            inner[train_part[inner_held_out]] = True
            folds[f"{scheme}_inner_val_{k}"] = inner
    return folds


def fold_indices(folds: pd.DataFrame, scheme: str, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train, inner validation, held-out test) row indices of outer fold k."""

    outer = folds[f"{scheme}_fold"].to_numpy()
    inner = folds[f"{scheme}_inner_val_{k}"].to_numpy()
    test = np.flatnonzero(outer == k)
    val = np.flatnonzero((outer != k) & inner)
    train = np.flatnonzero((outer != k) & ~inner)
    return train, val, test


def fold_report(folds: pd.DataFrame) -> dict:
    """Sizes and day overlap of every fold; checks that grouping holds."""

    report = {}
    for scheme in SCHEMES:
        rows = []
        for k in range(N_FOLDS):
            train, val, test = fold_indices(folds, scheme, k)
            day_sets = [set(folds["day"].iloc[i]) for i in (train, val, test)]
            rows.append({
                "fold": k,
                "n_train": int(len(train)),
                "n_inner_val": int(len(val)),
                "n_test": int(len(test)),
                "test_days_shared_with_train": len(day_sets[2] & day_sets[0]),
                "inner_val_days_shared_with_train": len(day_sets[1] & day_sets[0]),
                "test_level_counts": {
                    str(l): int((folds["level"].iloc[test] == l).sum()) for l in LEVELS
                },
            })
        report[scheme] = rows
    return report


# =============================================================================
# Images (uint8 at model resolution; exact equivalent of Resize + ToTensor)
# =============================================================================

def mask_stamp(image):
    """Return a copy of a PIL RGB frame with the stamp region filled."""

    from PIL import ImageDraw

    if image.size != FRAME_SIZE:
        raise ValueError(f"Unexpected frame size {image.size}; mask box is for {FRAME_SIZE}.")
    masked = image.copy()
    x0, y0, x1, y1 = STAMP_MASK_BOX
    ImageDraw.Draw(masked).rectangle((x0, y0, x1 - 1, y1 - 1), fill=MASK_FILL_RGB)
    return masked


def load_images(zip_path: Path, members: list[str], image_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Original and stamp-masked images, uint8 (N, 3, H, W), resized like get_transforms."""

    from PIL import Image
    from torchvision import transforms

    resize = transforms.Resize((image_size, image_size))
    original = np.empty((len(members), 3, image_size, image_size), dtype=np.uint8)
    masked = np.empty_like(original)

    with zipfile.ZipFile(zip_path) as archive:
        for i, member in enumerate(members):
            with Image.open(io.BytesIO(archive.read(member))) as handle:
                image = handle.convert("RGB")
            original[i] = np.asarray(resize(image)).transpose(2, 0, 1)
            masked[i] = np.asarray(resize(mask_stamp(image))).transpose(2, 0, 1)
    return original, masked


def to_input(batch_uint8):
    """uint8 batch -> normalised float tensor (same as ToTensor + Normalize)."""

    import torch

    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


# =============================================================================
# Training (Section 8.2 settings via train_fvei_finalists)
# =============================================================================

def run_one(model_id: str, seed: int, images: np.ndarray, masked: np.ndarray, targets: np.ndarray,
            train: np.ndarray, val: np.ndarray, test: np.ndarray, max_batches: int | None = None) -> dict:
    import torch
    import torch.nn as nn
    from torch.optim import Adam

    from src.training.config import BATCH_SIZE, DEVICE, WEIGHT_DECAY
    from src.training.train_fvei_finalists import (
        EPOCHS, build_finalist, parameter_groups, set_fvei_train_mode,
    )

    model = build_finalist(model_id, seed).to(DEVICE)
    optimizer = Adam(parameter_groups(model), weight_decay=WEIGHT_DECAY)
    loss_function = nn.L1Loss()
    generator = torch.Generator().manual_seed(seed)
    y_all = torch.as_tensor(targets, dtype=torch.float32)

    @torch.no_grad()
    def predict(source: np.ndarray, index: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        for b, start in enumerate(range(0, len(index), BATCH_SIZE)):
            if max_batches is not None and b >= max_batches:
                break
            x = to_input(source[index[start:start + BATCH_SIZE]]).to(DEVICE)
            out.append(model(x).cpu())
        return torch.cat(out).numpy()

    best = {"mae": float("inf"), "epoch": 0, "state": None}
    history = []
    epochs = 1 if max_batches is not None else EPOCHS
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        set_fvei_train_mode(model)
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        total, count = 0.0, 0
        for b, start in enumerate(range(0, len(order), BATCH_SIZE)):
            if max_batches is not None and b >= max_batches:
                break
            index = order[start:start + BATCH_SIZE]
            x = to_input(images[index]).to(DEVICE, non_blocking=True)
            y = y_all[index].to(DEVICE, non_blocking=True)
            loss = loss_function(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
            count += len(index)

        val_pred = predict(images, val)
        val_mae = float(np.mean(np.abs(val_pred - targets[val][:len(val_pred)])))
        history.append({"epoch": epoch, "train_mae": total / max(count, 1), "validation_mae": val_mae})
        if val_mae < best["mae"]:
            best = {
                "mae": val_mae,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }

    model.load_state_dict(best["state"])
    return {
        "history": history,
        "best_epoch": best["epoch"],
        "best_validation_mae_m": best["mae"],
        "prediction": predict(images, test),
        "prediction_masked": predict(masked, test),
        "train_seconds": time.perf_counter() - started,
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
    }


def run_dir(scheme: str, model_id: str, k: int, seed: int) -> Path:
    return RUNS_DIR / scheme / model_id / f"fold_{k}" / f"seed_{seed}"


def save_run(out_dir: Path, result: dict, meta: dict, members: list[str], targets: np.ndarray) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_mae", "validation_mae"])
        writer.writeheader()
        writer.writerows(result["history"])

    pd.DataFrame({
        "zip_member": members,
        "ground_truth_m": targets,
        "prediction_m": result["prediction"],
        "prediction_masked_m": result["prediction_masked"],
    }).to_csv(out_dir / "predictions.csv", index=False)

    summary = {
        **meta,
        "best_epoch": result["best_epoch"],
        "best_validation_mae_m": result["best_validation_mae_m"],
        "held_out_mae_m": float(np.mean(np.abs(result["prediction"] - targets))),
        "held_out_mae_masked_m": float(np.mean(np.abs(result["prediction_masked"] - targets))),
        "train_seconds": result["train_seconds"],
        "device": result["device"],
        "locked_test_used": False,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_train(zip_path: Path, dry_run: bool = False) -> None:
    folds = make_folds(load_days())
    text = folds.to_csv(index=False, lineterminator="\n")
    if FOLDS_PATH.exists():
        if FOLDS_PATH.read_bytes().decode("utf-8") != text:
            raise ValueError("folds.csv differs from the folds made by the fixed rule.")
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        FOLDS_PATH.write_bytes(text.encode("utf-8"))

    report = fold_report(folds)
    (OUTPUT_DIR / "folds_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for scheme, rows in report.items():
        for r in rows:
            print(f"  {scheme:<7} fold {r['fold']} | train {r['n_train']} inner val {r['n_inner_val']} "
                  f"test {r['n_test']} | test days shared with train {r['test_days_shared_with_train']}")

    members = folds["zip_member"].tolist()
    targets = folds["visibility_m"].to_numpy(dtype=np.float32)
    print(f"Loading {len(members)} train+val images (locked test and 500 m group are not loaded) ...")
    images, masked = load_images(zip_path, members)

    if dry_run:
        for model_id in MODELS:
            train, val, test = fold_indices(folds, "grouped", 0)
            result = run_one(model_id, SEEDS[0], images, masked, targets, train, val, test, max_batches=5)
            print(f"  dry run {model_id}: ok ({result['train_seconds']:.1f} s for 5+5+10 batches)")
        print("Dry run: nothing was saved.")
        return

    for scheme in SCHEMES:
        for model_id in MODELS:
            for k in range(N_FOLDS):
                train, val, test = fold_indices(folds, scheme, k)
                for seed in SEEDS:
                    out_dir = run_dir(scheme, model_id, k, seed)
                    if (out_dir / "summary.json").exists():
                        print(f"  {scheme:<7} {model_id:<8} fold {k} seed {seed:>3} | done, skipped")
                        continue
                    result = run_one(model_id, seed, images, masked, targets, train, val, test)
                    meta = {"scheme": scheme, "model": model_id, "fold": k, "seed": seed,
                            "n_train": int(len(train)), "n_inner_val": int(len(val)),
                            "n_test": int(len(test))}
                    summary = save_run(out_dir, result, meta, [members[i] for i in test], targets[test])
                    print(f"  {scheme:<7} {model_id:<8} fold {k} seed {seed:>3} | best epoch "
                          f"{summary['best_epoch']:>2} | {summary['train_seconds'] / 60:.1f} min",
                          flush=True)
    print("All runs finished. Next: analyze.")


# =============================================================================
# Analysis (Section 13 row 08.12.2026, item 6)
# =============================================================================

def cluster_bootstrap_ci(values: np.ndarray, groups: np.ndarray, reps: int = BOOTSTRAP_REPS,
                         seed: int = BOOTSTRAP_SEED) -> list[float]:
    """95% CI of the mean of per-image values, resampling days with replacement."""

    labels, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(labels))
    counts = np.bincount(inverse, minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(reps, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def collect_oof(folds: pd.DataFrame) -> pd.DataFrame:
    """Seed-mean held-out prediction per image, model and scheme (long format)."""

    rows = []
    for scheme in SCHEMES:
        for model_id in MODELS:
            for k in range(N_FOLDS):
                per_seed = []
                for seed in SEEDS:
                    path = run_dir(scheme, model_id, k, seed) / "predictions.csv"
                    if not path.exists():
                        raise FileNotFoundError(f"Missing run: {path}")
                    per_seed.append(pd.read_csv(path).set_index("zip_member"))
                mean = sum(p[["prediction_m", "prediction_masked_m"]] for p in per_seed) / len(per_seed)
                mean["ground_truth_m"] = per_seed[0]["ground_truth_m"]
                mean = mean.reset_index()
                mean["scheme"], mean["model"], mean["fold"] = scheme, model_id, k
                rows.append(mean)
    oof = pd.concat(rows, ignore_index=True)
    oof = oof.merge(folds[["zip_member", "level", "day"]], on="zip_member", how="left")
    counts = oof.groupby(["scheme", "model"]).size()
    if not (counts == len(folds)).all():
        raise ValueError("Every image must be predicted exactly once per scheme and model.")
    return oof


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    error = prediction - truth
    return {
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "bias_m": float(np.mean(error)),
    }


def analyze(oof: pd.DataFrame, seed_summaries: list[dict]) -> tuple[dict, pd.DataFrame]:
    result = {
        "protocol": "Section 8.5 step 4 (Section 13 row 08.12.2026); descriptive, no decision",
        "bootstrap": {"unit": "day", "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "models": {},
        "created": date.today().isoformat(),
    }
    table_rows = []

    for model_id in MODELS:
        entry = {}
        aligned = {}
        for scheme in SCHEMES:
            part = oof[(oof["model"] == model_id) & (oof["scheme"] == scheme)].sort_values("zip_member")
            aligned[scheme] = part
            truth = part["ground_truth_m"].to_numpy()
            pred = part["prediction_m"].to_numpy()
            pred_masked = part["prediction_masked_m"].to_numpy()
            days = part["day"].to_numpy()

            m = metrics(truth, pred)
            m_masked = metrics(truth, pred_masked)
            masking_delta = np.abs(pred_masked - truth) - np.abs(pred - truth)
            shift = np.abs(pred_masked - pred)
            seeds = [s for s in seed_summaries if s["model"] == model_id and s["scheme"] == scheme]
            seed_mae = {}
            for seed in SEEDS:
                runs = [s for s in seeds if s["seed"] == seed]
                total = sum(s["held_out_mae_m"] * s["n_test"] for s in runs)
                seed_mae[str(seed)] = float(total / sum(s["n_test"] for s in runs))

            entry[scheme] = {
                "n": int(len(part)),
                **m,
                "mae_by_level_m": {
                    str(l): float(np.mean(np.abs(pred - truth)[part["level"].to_numpy() == l]))
                    for l in LEVELS
                },
                "mae_by_seed_m": seed_mae,
                "masked": m_masked,
                "masking_effect_mae_m": float(np.mean(masking_delta)),
                "masking_effect_ci95": cluster_bootstrap_ci(masking_delta, days),
                "mean_abs_prediction_shift_m": float(np.mean(shift)),
                "mean_abs_prediction_shift_ci95": cluster_bootstrap_ci(shift, days),
            }
            table_rows.append({"model": model_id, "scheme": scheme, "input": "original", **m})
            table_rows.append({"model": model_id, "scheme": scheme, "input": "stamp_masked", **m_masked})

        g, r = aligned["grouped"], aligned["random"]
        if not (g["zip_member"].to_numpy() == r["zip_member"].to_numpy()).all():
            raise ValueError("Schemes do not cover the same images.")
        diff = (np.abs(g["prediction_m"].to_numpy() - g["ground_truth_m"].to_numpy())
                - np.abs(r["prediction_m"].to_numpy() - r["ground_truth_m"].to_numpy()))
        entry["grouping_effect_mae_m"] = float(np.mean(diff))
        entry["grouping_effect_ci95"] = cluster_bootstrap_ci(diff, g["day"].to_numpy())
        result["models"][model_id] = entry

    return result, pd.DataFrame(table_rows)


def run_analyze() -> None:
    if ANALYSIS_PATH.exists():
        raise FileExistsError(f"{ANALYSIS_PATH} already exists.")
    folds = pd.read_csv(FOLDS_PATH)
    oof = collect_oof(folds)
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS_DIR.rglob("summary.json")]
    expected = len(SCHEMES) * len(MODELS) * N_FOLDS * len(SEEDS)
    if len(summaries) != expected:
        raise ValueError(f"Expected {expected} runs, found {len(summaries)}.")
    result, table = analyze(oof, summaries)
    result["runs"] = expected
    oof.to_csv(OOF_PATH, index=False)
    table.to_csv(METRICS_PATH, index=False)
    ANALYSIS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def run_leakage() -> None:
    if LEAKAGE_PATH.exists():
        raise FileExistsError(f"{LEAKAGE_PATH} already exists.")
    result = leakage(load_days())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LEAKAGE_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="FVEI day-grouped analysis (protocol Section 8.5).")
    parser.add_argument("command", choices=["leakage", "train", "analyze"])
    parser.add_argument("--zip-path", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.command == "leakage":
        run_leakage()
    elif args.command == "train":
        if args.zip_path is None:
            raise SystemExit("--zip-path is required for train.")
        run_train(args.zip_path, args.dry_run)
    else:
        run_analyze()


if __name__ == "__main__":
    main()
