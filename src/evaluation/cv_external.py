"""
cv_external.py

Extended study, Section 9.1 (FRIDA fixed-MOR test) and the CIDET part of
Section 9.2 (docs/EXTENDED_STUDY_PROTOCOL.md). Implementation fixed in the
Section 13 row of 11.12.2026 (commit 98c2a97) before any of this was run.

Models: the checkpointed repeat of the primary CV
(results/cv/primary_checkpoints/<candidate>/fold_<k>/seed_<s>/trainable.pth;
backbone = unchanged ImageNet model). Nothing is trained or tuned.

9.1  FRIDA + FRIDA2 U080/K080/L080/M080 (84 scenes x 4 fog types, MOR 80 m
     = 104.4 m on the project's 2 % contrast scale). Scene s is predicted only
     by the 3 seed models of outer fold cv_fold(s), in which s and its group
     were test. Scope: Round 1 backbones + best set (22 configurations).
9.2  CIDET, 977 audited images (temporal split files, all used as external
     test). Each image = mean of the 18 models (6 folds x 3 seeds) of a
     configuration. Scope: all 47 candidates. Spearman rho, no raw MAE.

Every loaded checkpoint is first checked against its stored synthetic test
predictions (test_predictions.csv) to make sure the model is rebuilt exactly.

Usage
-----
python -m src.evaluation.cv_external infer
python -m src.evaluation.cv_external analyze

Outputs (results/cv/external/)
------------------------------
verification.json, frida_mor/analysis.json, frida_mor/summary.csv,
cidet/analysis.json, cidet/summary.csv         aggregate (committed)
frida_mor/predictions.csv, cidet/predictions.csv
                                               per image (not committed)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"
SCENE_GROUPS_CSV = PROJECT_ROOT / "data" / "generated" / "scene_groups.csv"
CIDET_SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "cidet" / "temporal_split"
CIDET_IMAGE_DIR = PROJECT_ROOT / "data" / "interim" / "cidet" / "images" / "images"
CIDET_SPLIT_FILES = ("train", "validation", "test")
CIDET_LABEL = "visibility estimation average"
TUBITAK_CIDET_PREDICTIONS = (
    PROJECT_ROOT / "results" / "cidet" / "zero_shot" / "vgg16_cidet_temporal_test_predictions.csv"
)
CHECKPOINT_ROOT = PROJECT_ROOT / "results" / "cv" / "primary_checkpoints"
CV_ANALYSIS_JSON = PROJECT_ROOT / "results" / "cv" / "analysis" / "cv_analysis.json"

OUTPUT_DIR = PROJECT_ROOT / "results" / "cv" / "external"
VERIFICATION_PATH = OUTPUT_DIR / "verification.json"
FRIDA_DIR = OUTPUT_DIR / "frida_mor"
CIDET_DIR = OUTPUT_DIR / "cidet"

N_FOLDS = 6
SEEDS = (42, 7, 123)
FOG_TYPES = ("U080", "K080", "L080", "M080")
FOG_NAMES = {"U080": "homogeneous", "K080": "heterogeneous",
             "L080": "cloudy_homogeneous", "M080": "cloudy_heterogeneous"}
# paired differences: (name, minuend, subtrahend)
SHIFTS = (
    ("heterogeneity_K_minus_U", "K080", "U080"),
    ("heterogeneity_M_minus_L", "M080", "L080"),
    ("cloud_L_minus_U", "L080", "U080"),
    ("cloud_M_minus_K", "M080", "K080"),
)
MOR_M = 80.0
MOR_TO_PROJECT = math.log(0.02) / math.log(0.05)       # 1.3058
PROJECT_TARGET_M = MOR_M * MOR_TO_PROJECT                # 104.47 m
CIDET_SUBSET_MAX_M = 1000.0
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42
VERIFY_TOLERANCE_M = 1e-2
EVAL_BATCH_SIZE = 64


# =============================================================================
# Scope
# =============================================================================

def frida_scope(analysis_path: Path = CV_ANALYSIS_JSON) -> list[str]:
    """Round 1 backbones followed by the best set (Section 9.1), no duplicates."""

    from src.models.cv_candidates import ROUND1

    best_set = json.loads(analysis_path.read_text(encoding="utf-8"))["best_set"]
    return list(dict.fromkeys([c.candidate_id for c in ROUND1] + list(best_set)))


def cidet_scope() -> list[str]:
    from src.models.cv_candidates import ALL_CANDIDATES

    return [c.candidate_id for c in ALL_CANDIDATES]


# =============================================================================
# Data
# =============================================================================

def frida_frame(raw: Path = RAW, groups_csv: Path = SCENE_GROUPS_CSV) -> pd.DataFrame:
    """84 scenes x 4 fog types with group and fold of the scene."""

    groups = pd.read_csv(groups_csv, dtype={"scene_id": str})
    rows = []
    for source in ("frida", "frida2"):
        for fog in FOG_TYPES:
            for path in sorted((raw / source).glob(f"{fog}-*.png")):
                scene_id = path.stem.split("-")[-1]
                rows.append({"path": str(path), "scene_key": f"{source}_{scene_id}", "fog_type": fog})
    frame = pd.DataFrame(rows).merge(
        groups[["scene_key", "group_id", "cv_fold"]], on="scene_key", how="left", validate="many_to_one"
    )
    if frame["cv_fold"].isna().any():
        raise ValueError("FRIDA scenes without a CV fold.")
    counts = frame.groupby("fog_type").size()
    if not (counts == len(groups)).all():
        raise ValueError(f"Expected {len(groups)} images per fog type, got {counts.to_dict()}.")
    frame["cv_fold"] = frame["cv_fold"].astype(int)
    return frame


def cidet_frame(split_dir: Path = CIDET_SPLIT_DIR, image_dir: Path = CIDET_IMAGE_DIR) -> pd.DataFrame:
    parts = []
    for name in CIDET_SPLIT_FILES:
        part = pd.read_csv(split_dir / f"{name}.csv")
        part["cidet_split"] = name
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True).rename(columns={CIDET_LABEL: "label_m"})
    if frame["image_name"].duplicated().any():
        raise ValueError("Duplicate CIDET images across split files.")
    frame["path"] = [str(image_dir / name) for name in frame["image_name"]]
    return frame


# =============================================================================
# Inference
# =============================================================================

def compute_prefix(prefix, paths: list[str]):
    """Frozen prefix output for images given by path (RGB, 224, ImageNet norm)."""

    import torch
    from PIL import Image

    from src.training.config import DEVICE, IMAGE_SIZE
    from src.training.dataloader import get_transforms

    transform = get_transforms(IMAGE_SIZE)
    prefix.to(DEVICE).eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(paths), EVAL_BATCH_SIZE):
            batch = []
            for path in paths[start:start + EVAL_BATCH_SIZE]:
                with Image.open(path) as handle:
                    batch.append(transform(handle.convert("RGB")))
            outputs.append(prefix(torch.stack(batch).to(DEVICE)).cpu())
    prefix.to("cpu")
    return torch.cat(outputs)


def predict_cached(model, cache) -> np.ndarray:
    import torch

    from src.training.config import DEVICE

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(cache), EVAL_BATCH_SIZE):
            out.append(model.forward_from_cache(cache[start:start + EVAL_BATCH_SIZE].to(DEVICE)).cpu())
    return torch.cat(out).numpy().astype(float)


def run_infer() -> None:
    import torch

    from src.models.cv_candidates import CandidateModel, get_candidate
    from src.training.config import DEVICE
    from src.training.train_synthetic_cv import DATA_ROOT, load_frame, load_trainable_state

    for path in (FRIDA_DIR / "predictions.csv", CIDET_DIR / "predictions.csv"):
        if path.exists():
            raise FileExistsError(f"{path} already exists; inference is run once.")

    frida_ids, cidet_ids = frida_scope(), cidet_scope()
    synthetic = load_frame()
    frida, cidet = frida_frame(), cidet_frame()
    synthetic_row = pd.Series(np.arange(len(synthetic)), index=synthetic["filename"])
    print(f"FRIDA {len(frida)} images, CIDET {len(cidet)} images, synthetic check {len(synthetic)} images.")

    groups: dict[tuple, list] = {}
    for cid in cidet_ids:                       # cidet scope contains the frida scope
        candidate = get_candidate(cid)
        groups.setdefault(candidate.cache_key, []).append(candidate)

    frida_rows, cidet_rows, checks = [], [], []
    started = time.perf_counter()

    for key, members in groups.items():
        templates = {c.candidate_id: CandidateModel(c, pretrained=True) for c in members}
        prefix = templates[members[0].candidate_id].prefix
        caches = {
            "synthetic": compute_prefix(prefix, [str(DATA_ROOT / f) for f in synthetic["filename"]]),
            "frida": compute_prefix(prefix, frida["path"].tolist()),
            "cidet": compute_prefix(prefix, cidet["path"].tolist()),
        }
        print(f"  cache {key}: {len(members)} candidates", flush=True)

        for candidate in members:
            cid = candidate.candidate_id
            model = templates[cid].to(DEVICE)
            cidet_sum = np.zeros(len(cidet))
            frida_pred = np.full((len(frida), len(SEEDS)), np.nan)

            for k in range(N_FOLDS):
                for j, seed in enumerate(SEEDS):
                    run_dir = CHECKPOINT_ROOT / cid / f"fold_{k}" / f"seed_{seed}"
                    state = torch.load(run_dir / "trainable.pth", map_location="cpu", weights_only=False)
                    load_trainable_state(model, state["state"])

                    stored = pd.read_csv(run_dir / "test_predictions.csv")
                    index = synthetic_row.loc[stored["filename"]].to_numpy()
                    again = predict_cached(model, caches["synthetic"][index])
                    checks.append({"candidate": cid, "fold": k, "seed": seed,
                                   "max_abs_diff_m": float(np.max(np.abs(again - stored["prediction_m"])))})

                    cidet_sum += predict_cached(model, caches["cidet"])
                    in_fold = np.flatnonzero(frida["cv_fold"].to_numpy() == k)
                    if cid in frida_ids:
                        frida_pred[in_fold, j] = predict_cached(model, caches["frida"][in_fold])

            cidet_rows.append(pd.DataFrame({
                "candidate": cid, "image_name": cidet["image_name"], "label_m": cidet["label_m"],
                "date": cidet["date"], "cidet_split": cidet["cidet_split"],
                "prediction_m": cidet_sum / (N_FOLDS * len(SEEDS)),
            }))
            if cid in frida_ids:
                if np.isnan(frida_pred).any():
                    raise RuntimeError(f"{cid}: some FRIDA scenes were not predicted.")
                frida_rows.append(pd.DataFrame({
                    "candidate": cid, "scene_key": frida["scene_key"], "group_id": frida["group_id"],
                    "cv_fold": frida["cv_fold"], "fog_type": frida["fog_type"],
                    "prediction_m": frida_pred.mean(axis=1),
                }))
            templates[cid].to("cpu")
        del caches, templates
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    worst = max(checks, key=lambda c: c["max_abs_diff_m"])
    verification = {
        "runs_checked": len(checks),
        "max_abs_diff_m": worst["max_abs_diff_m"],
        "worst_run": worst,
        "tolerance_m": VERIFY_TOLERANCE_M,
        "passed": worst["max_abs_diff_m"] <= VERIFY_TOLERANCE_M,
        "seconds": time.perf_counter() - started,
        "created": date.today().isoformat(),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VERIFICATION_PATH.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    if not verification["passed"]:
        raise RuntimeError(f"Checkpoint verification failed: {worst}")

    FRIDA_DIR.mkdir(parents=True, exist_ok=True)
    CIDET_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(frida_rows).to_csv(FRIDA_DIR / "predictions.csv", index=False)
    pd.concat(cidet_rows).to_csv(CIDET_DIR / "predictions.csv", index=False)
    print(f"Verified {len(checks)} runs (max diff {worst['max_abs_diff_m']:.2e} m). Next: analyze.")


# =============================================================================
# Statistics
# =============================================================================

def cluster_bootstrap_mean_ci(values: np.ndarray, groups: np.ndarray,
                              reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> list[float]:
    labels, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(labels))
    counts = np.bincount(inverse, minlength=len(labels)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(labels), size=(reps, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def cluster_bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                                  reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> list[float]:
    labels, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(labels))]
    rng = np.random.default_rng(seed)
    values = np.empty(reps)
    for r in range(reps):
        index = np.concatenate([members[g] for g in rng.integers(0, len(labels), size=len(labels))])
        values[r] = spearman(x[index], y[index])
    values = values[~np.isnan(values)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# =============================================================================
# Analysis
# =============================================================================

def analyze_frida(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    result = {
        "protocol": "Section 9.1 (Section 13 row 11.12.2026); descriptive, no decision",
        "target_mor_m": MOR_M,
        "target_project_m": PROJECT_TARGET_M,
        "mor_per_project": 1 / MOR_TO_PROJECT,
        "bootstrap": {"unit": "CV group (group_id)", "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "configurations": {},
        "created": date.today().isoformat(),
    }
    rows = []
    for cid, part in pred.groupby("candidate", sort=False):
        wide = part.pivot(index="scene_key", columns="fog_type", values="prediction_m")
        groups = part.drop_duplicates("scene_key").set_index("scene_key").loc[wide.index, "group_id"].to_numpy()
        entry = {"fog_types": {}, "shifts": {}}
        for fog in FOG_TYPES:
            p = wide[fog].to_numpy()
            error = p - PROJECT_TARGET_M
            entry["fog_types"][fog] = {
                "name": FOG_NAMES[fog],
                "n": int(len(p)),
                "median_prediction_m": float(np.median(p)),
                "mae_to_target_m": float(np.mean(np.abs(error))),
                "mae_ci95": cluster_bootstrap_mean_ci(np.abs(error), groups),
                "median_signed_error_m": float(np.median(error)),
            }
            rows.append({"candidate": cid, "fog_type": fog, "name": FOG_NAMES[fog],
                         **{k: v for k, v in entry["fog_types"][fog].items() if k not in ("name", "mae_ci95")},
                         "mae_ci95_low": entry["fog_types"][fog]["mae_ci95"][0],
                         "mae_ci95_high": entry["fog_types"][fog]["mae_ci95"][1]})
        for name, a, b in SHIFTS:
            diff = wide[a].to_numpy() - wide[b].to_numpy()
            entry["shifts"][name] = {
                "mean_m": float(np.mean(diff)),
                "median_m": float(np.median(diff)),
                "mean_ci95": cluster_bootstrap_mean_ci(diff, groups),
            }
        result["configurations"][cid] = entry
    return result, pd.DataFrame(rows)


def analyze_cidet(pred: pd.DataFrame, frida_ids: list[str], tubitak: pd.DataFrame | None) -> tuple[dict, pd.DataFrame]:
    result = {
        "protocol": "Section 9.2 CIDET (Section 13 row 11.12.2026); descriptive, no decision",
        "primary": "Spearman rho on all images; 95% CI by day-cluster bootstrap",
        "bootstrap": {"unit": "day", "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "subset_max_label_m": CIDET_SUBSET_MAX_M,
        "configurations": {},
        "created": date.today().isoformat(),
    }
    rows = []
    for cid, part in pred.groupby("candidate", sort=False):
        x, y = part["prediction_m"].to_numpy(), part["label_m"].to_numpy()
        days = part["date"].to_numpy()
        low = y <= CIDET_SUBSET_MAX_M
        test = (part["cidet_split"] == "test").to_numpy()
        entry = {
            "in_frida_scope": cid in frida_ids,
            "n": int(len(part)),
            "rho": spearman(x, y),
            "rho_ci95": cluster_bootstrap_spearman_ci(x, y, days),
            "n_low": int(low.sum()),
            "rho_low": spearman(x[low], y[low]),
            "n_temporal_test": int(test.sum()),
            "rho_temporal_test": spearman(x[test], y[test]),
            "median_prediction_m": float(np.median(x)),
            "prediction_p95_m": float(np.percentile(x, 95)),
        }
        result["configurations"][cid] = entry
        rows.append({"candidate": cid, **{k: v for k, v in entry.items() if k != "rho_ci95"},
                     "rho_ci95_low": entry["rho_ci95"][0], "rho_ci95_high": entry["rho_ci95"][1]})

    if tubitak is not None:
        test_images = pred.loc[pred["cidet_split"] == "test", "image_name"].unique()
        ref = tubitak.set_index("image_name").loc[test_images]
        result["tubitak_vgg16_zero_shot_temporal_test"] = {
            "source": str(TUBITAK_CIDET_PREDICTIONS.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "n": int(len(ref)),
            "rho": spearman(ref["predicted_visibility_m"].to_numpy(), ref["target_visibility_m"].to_numpy()),
        }
    return result, pd.DataFrame(rows)


def run_analyze() -> None:
    for path in (FRIDA_DIR / "analysis.json", CIDET_DIR / "analysis.json"):
        if path.exists():
            raise FileExistsError(f"{path} already exists.")
    frida_pred = pd.read_csv(FRIDA_DIR / "predictions.csv")
    cidet_pred = pd.read_csv(CIDET_DIR / "predictions.csv")

    frida_result, frida_table = analyze_frida(frida_pred)
    (FRIDA_DIR / "analysis.json").write_text(json.dumps(frida_result, indent=2), encoding="utf-8")
    frida_table.to_csv(FRIDA_DIR / "summary.csv", index=False)

    tubitak = pd.read_csv(TUBITAK_CIDET_PREDICTIONS) if TUBITAK_CIDET_PREDICTIONS.exists() else None
    cidet_result, cidet_table = analyze_cidet(cidet_pred, frida_scope(), tubitak)
    (CIDET_DIR / "analysis.json").write_text(json.dumps(cidet_result, indent=2), encoding="utf-8")
    cidet_table.to_csv(CIDET_DIR / "summary.csv", index=False)
    print("Written: frida_mor/analysis.json, cidet/analysis.json (+ summary.csv).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sections 9.1 and 9.2 (CIDET) on the primary CV models.")
    parser.add_argument("command", choices=["infer", "analyze"])
    args = parser.parse_args()
    run_infer() if args.command == "infer" else run_analyze()


if __name__ == "__main__":
    main()
