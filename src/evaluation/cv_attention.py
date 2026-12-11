"""
cv_attention.py

Extended study, Section 9.3: physical evaluation of attention and Grad-CAM
(docs/EXTENDED_STUDY_PROTOCOL.md). Implementation fixed in the Section 13
row of 11.12.2026 (commit 349c3e9) before anything was computed.

Models   P5 (= W; SE, Grad-CAM only), B-VGG16+CA@L, P3 (B-VGG16 + CA @ V-M).
         Primary CV checkpoints; each image by the 3 seed models of the fold
         in which it was test. Maps: each seed map divided by its maximum,
         then averaged over seeds. Predictions: seed mean.
Data     672 synthetic images (84 scenes x 8 levels).
S        physical sensitivity |dI/dbeta| = d t |J - A| (A = 1), mean over RGB,
         640 x 480, area-averaged to 224 x 224 and to the comparison grid.
Compare  per-image Spearman rho: CA row weights vs row profile of S;
         CA column weights vs column profile (secondary); Grad-CAM vs S.
Tests    row deletion / insertion (45 of 224 rows = 20 %; rankings by CA rows,
         Grad-CAM rows, S rows, random x 20), model randomisation (head +
         attention, then also the last conv stage), sky masking (depth at
         its cap: FRIDA 1 000 m, FRIDA2 500 m).
CI       cluster bootstrap over the 70 CV groups (10 000, seed 42).

Usage
-----
python -m src.evaluation.cv_attention run [--limit N]

Outputs (results/cv/attention/)
-------------------------------
analysis.json, summary.csv               aggregate (committed)
per_image.csv, examples/                 per image / panels (not committed)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.cv_external import cluster_bootstrap_mean_ci, spearman


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ROOT = PROJECT_ROOT / "results" / "cv" / "primary_checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "results" / "cv" / "attention"
RAW = PROJECT_ROOT / "data" / "raw"

MODELS = ("P5", "B-VGG16+CA@L", "P3")
SEEDS = (42, 7, 123)
N_FOLDS = 6
IMAGE_SIZE = 224
N_ROWS_SELECTED = 45                  # round(0.2 * 224)
N_RANDOM_DRAWS = 20
RANDOM_SEED = 42
RANDOMISATION_SEED = 0
DEPTH_CAP_M = {"frida": 1000.0, "frida2": 500.0}
SKY_AREA_THRESHOLD = 0.5
BATCH = 16


# =============================================================================
# Physical sensitivity map and sky mask
# =============================================================================

def sensitivity_map(clear: np.ndarray, depth_m: np.ndarray, beta: float) -> np.ndarray:
    """|dI/dbeta| = d * exp(-beta d) * |J - A|, A = 1, averaged over RGB (H x W)."""

    transmission = np.exp(-beta * depth_m)
    return depth_m * transmission * np.abs(clear - 1.0).mean(axis=2)


def area_resize(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Area-average a 2-D array to (height, width)."""

    import torch
    import torch.nn.functional as F

    tensor = torch.as_tensor(np.asarray(array, dtype=np.float32))[None, None]
    return F.interpolate(tensor, size=size, mode="area")[0, 0].numpy().astype(float)


def row_profile(grid: np.ndarray) -> np.ndarray:
    return grid.mean(axis=1)


def column_profile(grid: np.ndarray) -> np.ndarray:
    return grid.mean(axis=0)


def to_224(profile: np.ndarray) -> np.ndarray:
    """Linear interpolation of a row profile to the 224 input rows."""

    import torch
    import torch.nn.functional as F

    tensor = torch.as_tensor(np.asarray(profile, dtype=np.float32))[None, None]
    return F.interpolate(tensor, size=IMAGE_SIZE, mode="linear", align_corners=False)[0, 0].numpy()


def top_rows(profile_224: np.ndarray, n: int = N_ROWS_SELECTED) -> np.ndarray:
    """Indices of the n largest rows; ties: smaller row index first."""

    rows = np.arange(len(profile_224))
    order = np.lexsort((rows, -np.asarray(profile_224, dtype=float)))
    return np.sort(order[:n])


def delete_rows(images, rows: np.ndarray):
    out = images.clone()
    out[:, :, rows, :] = 0.0
    return out


def keep_rows(images, rows: np.ndarray):
    import torch

    out = torch.zeros_like(images)
    out[:, :, rows, :] = images[:, :, rows, :]
    return out


# =============================================================================
# Data
# =============================================================================

def load_scene_inputs(frame: pd.DataFrame) -> dict:
    """Clear image and depth map per scene (640 x 480)."""

    from src.data.generate_visibility_dataset import load_depth_map, load_rgb_image

    scenes = {}
    for scene_key, row in frame.drop_duplicates("scene_key").set_index("scene_key").iterrows():
        source = row["source_dataset"]
        scenes[scene_key] = {
            "clear": load_rgb_image(RAW / source / row["clear_image"]),
            "depth": load_depth_map(RAW / source / row["depth_map"]),
            "cap": DEPTH_CAP_M[source],
        }
    return scenes


def load_frame() -> pd.DataFrame:
    from src.training.train_synthetic_cv import load_frame as cv_frame

    frame = cv_frame()
    missing = {"beta", "clear_image", "depth_map", "source_dataset"} - set(frame.columns)
    if missing:
        raise ValueError(f"labels.csv lacks {sorted(missing)}")
    return frame


def load_images(frame: pd.DataFrame):
    import torch
    from PIL import Image

    from src.training.dataloader import get_transforms
    from src.training.train_synthetic_cv import DATA_ROOT

    transform = get_transforms(IMAGE_SIZE)
    out = []
    for filename in frame["filename"]:
        with Image.open(DATA_ROOT / filename) as handle:
            out.append(transform(handle.convert("RGB")))
    return torch.stack(out)


# =============================================================================
# Model internals
# =============================================================================

def gradcam_module(model):
    """Last convolutional output before the head (Section 13, item 5)."""

    import torch.nn as nn

    candidate = model.candidate
    if candidate.backbone.startswith("vgg"):
        if candidate.placement == "L":
            return model.gate
        relus = [m for m in model.rest if isinstance(m, nn.ReLU)]
        return relus[-1]
    return model.rest if candidate.placement == "R-M" else model.prefix[-1]


def ca_weights(attention, x):
    """Row [N, H] and column [N, W] weights of CoordinateAttention, channel mean."""

    import torch

    _, _, height, width = x.shape
    pooled_h = x.mean(dim=3, keepdim=True)
    pooled_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
    combined = attention.reduce(torch.cat([pooled_h, pooled_w], dim=2))
    red_h, red_w = torch.split(combined, [height, width], dim=2)
    a_h = torch.sigmoid(attention.height_conv(red_h))[..., 0]          # N, C, H
    a_w = torch.sigmoid(attention.width_conv(red_w))[..., 0]           # N, C, W
    return a_h.mean(dim=1), a_w.mean(dim=1)


def forward_maps(model, images, device) -> dict:
    """Prediction, Grad-CAM (ReLU and absolute) and CA weights for a batch set."""

    import torch

    captured = {}

    def keep_activation(_module, _inputs, output):
        if not output.requires_grad:
            output = output.detach().requires_grad_(True)
        output.retain_grad()
        captured["a"] = output
        return output

    def keep_attention_input(_module, inputs):
        captured["x"] = inputs[0].detach()

    handles = [gradcam_module(model).register_forward_hook(keep_activation)]
    is_ca = model.candidate.mechanism == "CA"
    if is_ca:
        handles.append(model.gate.attention.register_forward_pre_hook(keep_attention_input))

    model.eval()
    preds, cam_relu, cam_abs, rows, cols = [], [], [], [], []
    try:
        for start in range(0, len(images), BATCH):
            x = images[start:start + BATCH].to(device)
            model.zero_grad(set_to_none=True)
            out = model(x)
            out.sum().backward()
            a, g = captured["a"], captured["a"].grad
            weights = g.mean(dim=(2, 3), keepdim=True)
            cam = (weights * a).sum(dim=1).detach()
            preds.append(out.detach().cpu())
            cam_relu.append(torch.relu(cam).cpu())
            cam_abs.append(cam.abs().cpu())
            if is_ca:
                with torch.no_grad():
                    r, c = ca_weights(model.gate.attention, captured["x"])
                rows.append(r.cpu())
                cols.append(c.cpu())
    finally:
        for handle in handles:
            handle.remove()

    result = {
        "pred": torch.cat(preds).numpy().astype(float),
        "cam_relu": torch.cat(cam_relu).numpy().astype(float),
        "cam_abs": torch.cat(cam_abs).numpy().astype(float),
    }
    if is_ca:
        result["ca_rows"] = torch.cat(rows).numpy().astype(float)
        result["ca_cols"] = torch.cat(cols).numpy().astype(float)
    return result


def predict(model, images, device) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            out.append(model(images[start:start + BATCH].to(device)).cpu())
    return torch.cat(out).numpy().astype(float)


def normalise_by_max(maps: np.ndarray) -> np.ndarray:
    """Divide each map (first axis = image) by its maximum; all-zero maps stay zero."""

    flat = maps.reshape(len(maps), -1)
    peak = flat.max(axis=1)
    peak[peak <= 0] = 1.0
    return maps / peak.reshape((-1,) + (1,) * (maps.ndim - 1))


def reset_modules(modules, seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    for module in modules:
        for sub in module.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()


def randomise(model, stage: int) -> None:
    """stage 1: head + attention (training init, gamma = 0); stage 2: also the last conv stage."""

    import torch

    from src.training.train_fvei_finalists import last_stage

    reset_modules([model.gate, model.head], RANDOMISATION_SEED)
    if hasattr(model.gate, "gamma"):
        with torch.no_grad():
            model.gate.gamma.zero_()
    if stage == 2:
        reset_modules([last_stage(model)], RANDOMISATION_SEED)


# =============================================================================
# Per-image comparisons
# =============================================================================

def per_image_rho(maps: np.ndarray, references: np.ndarray) -> np.ndarray:
    return np.array([spearman(m.ravel(), r.ravel()) for m, r in zip(maps, references)])


def summarise(values: np.ndarray, groups: np.ndarray, levels: np.ndarray | None = None) -> dict:
    ok = ~np.isnan(values)
    summary = {
        "n": int(ok.sum()),
        "n_undefined": int((~ok).sum()),
        "mean": float(np.mean(values[ok])) if ok.any() else None,
        "median": float(np.median(values[ok])) if ok.any() else None,
        "mean_ci95": cluster_bootstrap_mean_ci(values[ok], groups[ok]) if ok.sum() > 1 else None,
    }
    if levels is not None:
        summary["mean_by_level"] = {
            str(int(l)): float(np.mean(values[ok & (levels == l)])) for l in np.unique(levels)
        }
    return summary


# =============================================================================
# Run
# =============================================================================

def run(limit: int | None = None) -> None:
    import torch

    from src.models.cv_candidates import CandidateModel, get_candidate
    from src.training.config import DEVICE
    from src.training.train_synthetic_cv import load_trainable_state

    analysis_path = OUTPUT_DIR / "analysis.json"
    if analysis_path.exists() and limit is None:
        raise FileExistsError(f"{analysis_path} already exists.")

    frame = load_frame()
    if limit is not None:
        frame = frame.groupby("cv_fold", group_keys=False).head(limit).reset_index(drop=True)
    images = load_images(frame)
    scenes = load_scene_inputs(frame)
    groups = frame["group_id"].to_numpy()
    levels = frame["visibility_m"].to_numpy()
    truth = levels.astype(float)
    folds = frame["cv_fold"].to_numpy()

    s224, sky224 = [], []
    for _, row in frame.iterrows():
        scene = scenes[row["scene_key"]]
        s224.append(area_resize(sensitivity_map(scene["clear"], scene["depth"], row["beta"]), (224, 224)))
        sky224.append(area_resize((scene["depth"] >= scene["cap"]).astype(float), (224, 224)))
    s224, sky224 = np.stack(s224), np.stack(sky224)
    sky_mask = sky224 >= SKY_AREA_THRESHOLD
    print(f"{len(frame)} images, S maps ready.", flush=True)

    rng = np.random.default_rng(RANDOM_SEED)
    random_rows = [[np.sort(rng.choice(IMAGE_SIZE, N_ROWS_SELECTED, replace=False))
                    for _ in range(N_RANDOM_DRAWS)] for _ in range(len(frame))]

    result = {"protocol": "Section 9.3 (Section 13 row 11.12.2026); descriptive, not causal",
              "n_images": int(len(frame)), "limit": limit,
              "bootstrap": {"unit": "CV group", "reps": 10_000, "seed": 42},
              "models": {}, "created": date.today().isoformat()}
    per_image = []
    started = time.perf_counter()

    for model_id in MODELS:
        candidate = get_candidate(model_id)
        model = CandidateModel(candidate, pretrained=True).to(DEVICE)
        is_ca = candidate.mechanism == "CA"
        maps_by_seed = {s: {} for s in SEEDS}
        gammas = []

        def load(k, seed):
            state = torch.load(CHECKPOINT_ROOT / model_id / f"fold_{k}" / f"seed_{seed}" / "trainable.pth",
                               map_location="cpu", weights_only=False)
            load_trainable_state(model, state["state"])
            gammas.append(float(model.gate.gamma.detach()))

        # pass 1: original maps and predictions
        for seed in SEEDS:
            store = {}
            for k in range(N_FOLDS):
                idx = np.flatnonzero(folds == k)
                if len(idx) == 0:
                    continue
                load(k, seed)
                out = forward_maps(model, images[idx], DEVICE)
                for key, value in out.items():
                    store.setdefault(key, [None] * len(frame))
                    for i, v in zip(idx, value):
                        store[key][i] = v
            maps_by_seed[seed] = {key: np.stack(v) for key, v in store.items()}

        pred = np.mean([maps_by_seed[s]["pred"] for s in SEEDS], axis=0)
        cam = np.mean([normalise_by_max(maps_by_seed[s]["cam_relu"]) for s in SEEDS], axis=0)
        cam_abs = np.mean([normalise_by_max(maps_by_seed[s]["cam_abs"]) for s in SEEDS], axis=0)
        grid = cam.shape[1:]
        s_grid = np.stack([area_resize(s, grid) for s in s224])
        entry = {"gradcam_grid": list(grid), "gamma": {
            "mean": float(np.mean(gammas)), "min": float(np.min(gammas)), "max": float(np.max(gammas)),
            "mean_abs": float(np.mean(np.abs(gammas)))}}

        rho = {"gradcam_vs_S": per_image_rho(cam, s_grid),
               "gradcam_abs_vs_S": per_image_rho(cam_abs, s_grid)}
        rankings = {"gradcam_rows": [to_224(row_profile(c)) for c in cam],
                    "S_rows": [row_profile(s) for s in s224]}
        if is_ca:
            ca_rows = np.mean([normalise_by_max(maps_by_seed[s]["ca_rows"]) for s in SEEDS], axis=0)
            ca_cols = np.mean([normalise_by_max(maps_by_seed[s]["ca_cols"]) for s in SEEDS], axis=0)
            h, w = ca_rows.shape[1], ca_cols.shape[1]
            s_hw = np.stack([area_resize(s, (h, w)) for s in s224])
            rho["ca_rows_vs_S"] = np.array([spearman(r, row_profile(s)) for r, s in zip(ca_rows, s_hw)])
            rho["ca_cols_vs_S"] = np.array([spearman(c, column_profile(s)) for c, s in zip(ca_cols, s_hw)])
            rankings["ca_rows"] = [to_224(r) for r in ca_rows]
            entry["ca_grid"] = [int(h), int(w)]
        entry["rho"] = {k: summarise(v, groups, levels) for k, v in rho.items()}
        print(f"  {model_id}: maps done ({(time.perf_counter() - started) / 60:.1f} min)", flush=True)

        # pass 2: deletion / insertion / sky masking (seed mean predictions)
        selections = {name: [top_rows(p) for p in profiles] for name, profiles in rankings.items()}
        variants = {f"delete_{n}": [] for n in selections} | {f"insert_{n}": [] for n in selections}
        variants |= {"delete_random": [], "insert_random": [], "sky_masked": []}
        sums = {key: np.zeros(len(frame)) for key in variants}
        random_err = {"delete_random": np.zeros(len(frame)), "insert_random": np.zeros(len(frame))}

        for seed in SEEDS:
            for k in range(N_FOLDS):
                idx = np.flatnonzero(folds == k)
                if len(idx) == 0:
                    continue
                load(k, seed)
                base = images[idx]
                for name, chosen in selections.items():
                    deleted = torch.stack([delete_rows(base[j:j + 1], chosen[i])[0] for j, i in enumerate(idx)])
                    kept = torch.stack([keep_rows(base[j:j + 1], chosen[i])[0] for j, i in enumerate(idx)])
                    sums[f"delete_{name}"][idx] += predict(model, deleted, DEVICE)
                    sums[f"insert_{name}"][idx] += predict(model, kept, DEVICE)
                masked = base.clone()
                for j, i in enumerate(idx):
                    masked[j][:, torch.as_tensor(sky_mask[i])] = 0.0
                sums["sky_masked"][idx] += predict(model, masked, DEVICE)
                for d in range(N_RANDOM_DRAWS):
                    deleted = torch.stack([delete_rows(base[j:j + 1], random_rows[i][d])[0] for j, i in enumerate(idx)])
                    kept = torch.stack([keep_rows(base[j:j + 1], random_rows[i][d])[0] for j, i in enumerate(idx)])
                    # error per draw, averaged over draws and seeds below
                    random_err["delete_random"][idx] += np.abs(predict(model, deleted, DEVICE) - truth[idx])
                    random_err["insert_random"][idx] += np.abs(predict(model, kept, DEVICE) - truth[idx])
        n_seeds = len(SEEDS)
        preds = {key: value / n_seeds for key, value in sums.items() if not key.endswith("_random")}
        abs_err = {key: np.abs(value - truth) for key, value in preds.items()}
        abs_err.update({key: value / (n_seeds * N_RANDOM_DRAWS) for key, value in random_err.items()})
        orig_err = np.abs(pred - truth)

        tests = {"original_mae": summarise(orig_err, groups)}
        for key, err in abs_err.items():
            tests[f"{key}_mae"] = summarise(err, groups)
        for name in selections:
            for mode in ("delete", "insert"):
                diff = abs_err[f"{mode}_{name}"] - abs_err[f"{mode}_random"]
                tests[f"{mode}_{name}_minus_random"] = summarise(diff, groups)
        tests["sky_masking_mae_change"] = summarise(abs_err["sky_masked"] - orig_err, groups)
        tests["sky_masking_abs_shift"] = summarise(np.abs(preds["sky_masked"] - pred), groups)
        sky_grid = np.stack([area_resize(m.astype(float), grid) for m in sky224])
        cam_mass = cam.reshape(len(cam), -1)
        share = (cam_mass * sky_grid.reshape(len(cam), -1)).sum(1) / np.maximum(cam_mass.sum(1), 1e-12)
        tests["gradcam_mass_in_sky"] = summarise(np.where(cam_mass.sum(1) > 0, share, np.nan), groups)
        tests["sky_pixel_share"] = summarise(sky_mask.reshape(len(frame), -1).mean(1), groups)
        entry["tests"] = tests
        print(f"  {model_id}: deletion/insertion/sky done ({(time.perf_counter() - started) / 60:.1f} min)",
              flush=True)

        # randomisation (Adebayo et al.): same randomised model for every seed
        randomisation = {}
        for stage in (1, 2):
            randomise(model, stage)
            out = forward_maps(model, images, DEVICE)
            rcam = normalise_by_max(out["cam_relu"])
            sim = np.nanmean([per_image_rho(normalise_by_max(maps_by_seed[s]["cam_relu"]), rcam) for s in SEEDS], axis=0)
            stage_entry = {"gradcam_vs_original": summarise(sim, groups),
                           "gradcam_vs_S": summarise(per_image_rho(rcam, s_grid), groups)}
            if is_ca:
                sim_rows = np.nanmean([[spearman(a, b) for a, b in zip(maps_by_seed[s]["ca_rows"], out["ca_rows"])]
                                       for s in SEEDS], axis=0)
                stage_entry["ca_rows_vs_original"] = summarise(sim_rows, groups)
                stage_entry["ca_rows_vs_S"] = summarise(
                    np.array([spearman(r, row_profile(s)) for r, s in zip(out["ca_rows"], s_hw)]), groups)
            randomisation[f"stage_{stage}"] = stage_entry
        entry["randomisation"] = randomisation
        result["models"][model_id] = entry

        frame_part = pd.DataFrame({"model": model_id, "filename": frame["filename"], "group_id": groups,
                                   "visibility_m": levels, "prediction_m": pred,
                                   **{f"rho_{k}": v for k, v in rho.items()},
                                   **{f"abs_err_{k}": v for k, v in abs_err.items()}})
        per_image.append(frame_part)
        model.to("cpu")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  {model_id}: finished ({(time.perf_counter() - started) / 60:.1f} min)", flush=True)

    result["seconds"] = time.perf_counter() - started
    out_dir = OUTPUT_DIR if limit is None else OUTPUT_DIR / "dry_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.concat(per_image).to_csv(out_dir / "per_image.csv", index=False)
    rows = []
    for model_id, entry in result["models"].items():
        for key, s in entry["rho"].items():
            rows.append({"model": model_id, "measure": f"rho_{key}", "mean": s["mean"], "median": s["median"],
                         "ci_low": (s["mean_ci95"] or [None, None])[0], "ci_high": (s["mean_ci95"] or [None, None])[1],
                         "n": s["n"]})
        for key, s in entry["tests"].items():
            rows.append({"model": model_id, "measure": key, "mean": s["mean"], "median": s["median"],
                         "ci_low": (s["mean_ci95"] or [None, None])[0], "ci_high": (s["mean_ci95"] or [None, None])[1],
                         "n": s["n"]})
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"Written to {out_dir} in {result['seconds'] / 60:.1f} min.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 9.3: attention and Grad-CAM vs physics.")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--limit", type=int, help="dry run: first N images per fold, written to dry_run/")
    args = parser.parse_args()
    run(args.limit)


if __name__ == "__main__":
    main()
