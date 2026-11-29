"""
evaluate_fvei_finalists.py

Extended study, Section 8.4: one-shot locked-test evaluation of every
FVEI finalist and seed (docs/EXTENDED_STUDY_PROTOCOL.md). Implementation
details that the protocol leaves open are fixed in Section 13 before
the test split is loaded.

Preconditions
-------------
- results/fvei/finalists/selection.json exists, is tracked by git and
  has no uncommitted changes (the paper model is fixed before the test).
- results/fvei/finalists/locked_test/evaluation.json does not exist.
  There is no --force option: the test is evaluated once.

What is reported
----------------
Per finalist and seed: MAE, RMSE, R2, bias, MAE per visibility level
(levels 0-3), and the share of predictions >= 500 m in the 500 m group.
Per finalist: the same numbers for the seed-averaged absolute error
(MAE of a finalist = mean over seeds of the per-seed MAE).

Comparison with the TUBITAK model (vgg16_fvei_block5_best.pth): its
existing locked-test predictions are reused, the model is not re-run.
Family (Holm): the 5 finalists (seed-averaged per-image absolute error)
plus the deployed paper-model checkpoint. Per comparison: MAE difference
(finalist - TUBITAK) with a 95% image-level bootstrap interval stratified
by visibility level (10 000 resamples, seed 42) and a two-sided Wilcoxon
signed-rank test on the paired absolute errors.

The test result does not change the paper model (Section 8.3).

Usage
-----
python -m src.evaluation.evaluate_fvei_finalists --zip-path <FVEI.zip>

Outputs
-------
results/fvei/finalists/locked_test/<candidate>/seed_<s>/
    test_predictions.csv, ceiling_predictions.csv   (not committed)
results/fvei/finalists/locked_test/metrics.csv
results/fvei/finalists/locked_test/evaluation.json
docs/reports/fvei_locked_test.md

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.statistical_analysis import (
    ALPHA,
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    holm_correction,
    paired_wilcoxon,
    stratified_bootstrap,
)
from src.training.config import BATCH_SIZE, DEVICE, IMAGE_SIZE
from src.training.dataloader import get_transforms
from src.training.fvei_dataloader import DEFAULT_MANIFEST, FVEIDataset
from src.training.train_fvei_finalists import (
    FINALISTS_DIR,
    PROJECT_ROOT,
    SEEDS,
    SELECTION_PATH,
    build_finalist,
)

OUTPUT_DIR = FINALISTS_DIR / "locked_test"
EVALUATION_PATH = OUTPUT_DIR / "evaluation.json"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "fvei_locked_test.md"

REFERENCE_NAME = "TÜBİTAK VGG16 (vgg16_fvei_block5_best.pth)"
REFERENCE_TEST = PROJECT_ROOT / "results" / "fvei" / "vgg16_fvei_final_test_predictions.csv"
REFERENCE_CEILING = PROJECT_ROOT / "results" / "fvei" / "vgg16_fvei_ceiling_predictions.csv"
CEILING_M = 500.0


# =============================================================================
# Preconditions
# =============================================================================

def check_selection_committed(path: Path = SELECTION_PATH) -> dict:
    """The selection must exist and be committed before the test is loaded."""

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train_fvei_finalists --select first.")

    relative = path.relative_to(PROJECT_ROOT).as_posix()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=PROJECT_ROOT, capture_output=True,
    )
    changed = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", relative],
        cwd=PROJECT_ROOT, capture_output=True,
    )
    if tracked.returncode != 0 or changed.returncode != 0:
        raise RuntimeError(f"{relative} must be committed (and unchanged) before the locked test.")

    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection.get("test_used_for_selection") is not False:
        raise RuntimeError("selection.json does not confirm that the test was not used.")
    return selection


def check_not_evaluated(path: Path = EVALUATION_PATH) -> None:
    if path.exists():
        raise FileExistsError(
            f"{path} exists: the locked test has already been evaluated. "
            "Re-evaluation is not allowed (Section 8.4)."
        )


# =============================================================================
# Metrics (pure functions)
# =============================================================================

def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = prediction - target
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    return {
        "n": int(len(target)),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(1.0 - np.sum(error ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_m": float(np.mean(error)),
    }


def level_mae(level: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> dict:
    level = np.asarray(level)
    error = np.abs(np.asarray(prediction, float) - np.asarray(target, float))
    return {str(int(v)): float(error[level == v].mean()) for v in np.unique(level)}


def ceiling_share(prediction: np.ndarray) -> float:
    return float(np.mean(np.asarray(prediction, float) >= CEILING_M))


def run_metrics(test: pd.DataFrame, ceiling: pd.DataFrame) -> dict:
    """test: level, target, prediction; ceiling: prediction."""

    metrics = regression_metrics(test["target"], test["prediction"])
    metrics["level_mae_m"] = level_mae(test["level"], test["target"], test["prediction"])
    metrics["ceiling_n"] = int(len(ceiling))
    metrics["ceiling_share_at_or_above_500"] = ceiling_share(ceiling["prediction"])
    return metrics


def seed_averaged_errors(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Per-image absolute error averaged over seeds. Every frame is indexed by
    zip_member with columns level, target, prediction.
    """

    reference = frames[0].sort_index()
    errors = []
    for frame in frames:
        frame = frame.sort_index()
        if not frame.index.equals(reference.index):
            raise ValueError("Seeds were not evaluated on the same test images.")
        errors.append(np.abs(frame["prediction"] - frame["target"]).to_numpy(float))
    return pd.DataFrame(
        {"level": reference["level"], "error": np.mean(errors, axis=0)},
        index=reference.index,
    )


def compare_with_reference(
    errors: dict[str, pd.DataFrame],
    reference: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict]:
    """
    errors: name -> frame (index zip_member; columns level, error).
    reference: same layout. One Holm family over all entries.
    """

    reference = reference.sort_index()
    rows = []
    for name, frame in errors.items():
        frame = frame.sort_index()
        if not frame.index.equals(reference.index):
            raise ValueError(f"'{name}' was not evaluated on the reference test images.")
        a = reference["error"].to_numpy(float)
        b = frame["error"].to_numpy(float)
        difference = stratified_bootstrap(
            lambda x, y: float(np.mean(y - x)), (a, b),
            reference["level"].to_numpy(), n_bootstrap=n_bootstrap, seed=seed,
        )
        test = paired_wilcoxon(a, b)
        rows.append({
            "model": name,
            "mae_m": float(b.mean()),
            "reference_mae_m": float(a.mean()),
            "difference_m": difference.estimate,
            "ci95_lower": difference.lower,
            "ci95_upper": difference.upper,
            "wilcoxon_p": test["p_value"],
            "n": test["n"],
        })

    for row, p in zip(rows, holm_correction([r["wilcoxon_p"] for r in rows])):
        row["wilcoxon_p_holm"] = p
        row["significant_holm"] = bool(p < ALPHA)
    return rows


# =============================================================================
# Prediction
# =============================================================================

def load_split(zip_path: Path, manifest: Path, split: str) -> dict:
    dataset = FVEIDataset(zip_path, manifest, split, get_transforms(image_size=IMAGE_SIZE))
    images = torch.empty((len(dataset), 3, IMAGE_SIZE, IMAGE_SIZE))
    targets = torch.empty(len(dataset))
    for index in range(len(dataset)):
        images[index], targets[index] = dataset[index]
    return {
        "images": images,
        "target": targets.numpy().astype(float),
        "level": np.array([int(row["level"]) for row in dataset.rows]),
        "members": [row["zip_member"] for row in dataset.rows],
    }


def load_checkpoint(candidate_id: str, seed: int) -> torch.nn.Module:
    path = FINALISTS_DIR / candidate_id / f"seed_{seed}" / "best.pth"
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("test_used_for_selection", True) or checkpoint.get("candidate_id") != candidate_id:
        raise RuntimeError(f"Unexpected checkpoint metadata: {path}")
    model = build_finalist(candidate_id, seed, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    outputs = [
        model(images[start:start + BATCH_SIZE].to(DEVICE)).reshape(-1).cpu()
        for start in range(0, len(images), BATCH_SIZE)
    ]
    return torch.cat(outputs).numpy().astype(float)


def frame(split: dict, prediction: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"level": split["level"], "target": split["target"], "prediction": prediction},
        index=pd.Index(split["members"], name="zip_member"),
    )


def save_predictions(test: pd.DataFrame, ceiling: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "zip_member": test.index,
        "level": test["level"].to_numpy(),
        "target_visibility_m": test["target"].to_numpy(),
        "prediction_m": test["prediction"].to_numpy(),
        "absolute_error_m": np.abs(test["prediction"] - test["target"]).to_numpy(),
    }).to_csv(out_dir / "test_predictions.csv", index=False)
    pd.DataFrame({
        "zip_member": ceiling.index,
        "prediction_m": ceiling["prediction"].to_numpy(),
        "prediction_at_or_above_500": ceiling["prediction"].to_numpy() >= CEILING_M,
    }).to_csv(out_dir / "ceiling_predictions.csv", index=False)


def load_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    test = pd.read_csv(REFERENCE_TEST).set_index("zip_member")
    test = test.rename(columns={"target_visibility_m": "target", "prediction_m": "prediction"})
    ceiling = pd.read_csv(REFERENCE_CEILING).set_index("zip_member")
    ceiling = ceiling.rename(columns={"prediction_m": "prediction"})
    return test[["level", "target", "prediction"]], ceiling[["prediction"]]


# =============================================================================
# Report
# =============================================================================

def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def write_markdown(result: dict, path: Path) -> None:
    levels = sorted({k for r in result["metrics"] for k in r["level_mae_m"]})
    lines = [
        "# FVEI kilitli test değerlendirmesi (Bölüm 8.4)",
        "",
        f"Değerlendirme: {result['evaluated_at']}. Makale modeli "
        f"**{result['paper_model']}** (dağıtım seed'i {result['deploy_seed']}) "
        "`selection.json` ile test görülmeden önce sabitlendi; bu sonuçlar seçimi değiştirmez.",
        "",
        f"Test: {result['n_test']} kesin etiketli görüntü (düzey 0–3); "
        f"500 m grubu: {result['n_ceiling']} görüntü.",
        "",
        "## Model ve seed bazında",
        "",
        "| Model | Seed | MAE (m) | RMSE (m) | R² | Bias (m) | "
        + " | ".join(f"MAE d{l}" for l in levels) + " | ≥500 (500 m grubu) |",
        "|---|---|---:|---:|---:|---:|" + "---:|" * len(levels) + "---:|",
    ]
    for r in result["metrics"]:
        lines.append(
            f"| {r['model']} | {r['seed']} | {r['mae_m']:.2f} | {r['rmse_m']:.2f} | "
            f"{r['r2']:.3f} | {r['bias_m']:.2f} | "
            + " | ".join(f"{r['level_mae_m'].get(l, float('nan')):.2f}" for l in levels)
            + f" | {100 * r['ceiling_share_at_or_above_500']:.1f}% |"
        )
    lines += [
        "",
        "`ortalama`: seed'ler üzerinden ortalanmış metrikler (MAE = görüntü başına seed-ortalamalı "
        "mutlak hatanın ortalaması).",
        "",
        "## TÜBİTAK modeline göre karşılaştırma",
        "",
        "Fark = MAE(model) − MAE(TÜBİTAK); negatif değer modelin daha iyi olduğunu gösterir. "
        f"%95 GA: görüş düzeyine göre tabakalı görüntü düzeyinde bootstrap ({N_BOOTSTRAP} tekrar, "
        f"seed {BOOTSTRAP_SEED}). p: iki yönlü eşleştirilmiş Wilcoxon; Holm ailesi "
        f"{len(result['comparisons'])} karşılaştırma.",
        "",
        "| Model | MAE (m) | TÜBİTAK MAE (m) | Fark (m) | %95 GA | p | Holm p | Anlamlı |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for c in result["comparisons"]:
        lines.append(
            f"| {c['model']} | {c['mae_m']:.2f} | {c['reference_mae_m']:.2f} | "
            f"{c['difference_m']:+.2f} | [{c['ci95_lower']:+.2f}, {c['ci95_upper']:+.2f}] | "
            f"{_p(c['wilcoxon_p'])} | {_p(c['wilcoxon_p_holm'])} | "
            f"{'Evet' if c['significant_holm'] else 'Hayır'} |"
        )
    lines += [
        "",
        "Sınırlılık: görüntüler kamera veya sahne paylaşabilir; görüntü düzeyindeki aralıklar "
        "gerçek belirsizlikten dar olabilir.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    selection = check_selection_committed()
    check_not_evaluated()
    finalists = list(selection["finalists"])
    paper_model, deploy_seed = selection["paper_model"], int(selection["deploy_seed"])

    ref_test, ref_ceiling = load_reference()
    print(f"Finalists: {', '.join(finalists)} | paper model {paper_model} (seed {deploy_seed})")
    print("Loading the locked FVEI test split and the 500 m group ...")
    test = load_split(args.zip_path, args.manifest, "test")
    ceiling = load_split(args.zip_path, args.manifest, "ceiling_eval")
    if set(test["members"]) != set(ref_test.index):
        raise ValueError("Test images differ from the TÜBİTAK reference predictions.")
    if set(ceiling["members"]) != set(ref_ceiling.index):
        raise ValueError("500 m group differs from the TÜBİTAK reference predictions.")

    metrics, errors, deploy_error = [], {}, None
    reference_metrics = run_metrics(ref_test, ref_ceiling)
    metrics.append({"model": REFERENCE_NAME, "seed": "-", **reference_metrics})

    for candidate_id in finalists:
        test_frames, ceiling_frames = [], []
        for seed in SEEDS:
            model = load_checkpoint(candidate_id, seed)
            t = frame(test, predict(model, test["images"]))
            c = frame(ceiling, predict(model, ceiling["images"]))
            save_predictions(t, c, OUTPUT_DIR / candidate_id / f"seed_{seed}")
            metrics.append({"model": candidate_id, "seed": seed, **run_metrics(t, c)})
            test_frames.append(t)
            ceiling_frames.append(c)
            if candidate_id == paper_model and seed == deploy_seed:
                deploy_error = seed_averaged_errors([t])
            print(f"  {candidate_id:14s} seed {seed:3d} | MAE {metrics[-1]['mae_m']:.2f} m")
            del model
            torch.cuda.empty_cache()

        seed_rows = metrics[-len(SEEDS):]
        averaged = {
            key: float(np.mean([r[key] for r in seed_rows]))
            for key in ("mae_m", "rmse_m", "r2", "bias_m", "ceiling_share_at_or_above_500")
        }
        averaged["level_mae_m"] = {
            level: float(np.mean([r["level_mae_m"][level] for r in seed_rows]))
            for level in seed_rows[0]["level_mae_m"]
        }
        averaged["n"] = seed_rows[0]["n"]
        averaged["ceiling_n"] = seed_rows[0]["ceiling_n"]
        metrics.append({"model": candidate_id, "seed": "ortalama", **averaged})
        errors[candidate_id] = seed_averaged_errors(test_frames)

    errors[f"{paper_model} (dağıtım, seed {deploy_seed})"] = deploy_error
    reference_error = pd.DataFrame(
        {"level": ref_test["level"], "error": np.abs(ref_test["prediction"] - ref_test["target"])}
    )
    comparisons = compare_with_reference(errors, reference_error)

    result = {
        "protocol_section": "8.4",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "paper_model": paper_model,
        "deploy_seed": deploy_seed,
        "selection_changed_by_test": False,
        "n_test": int(len(test["members"])),
        "n_ceiling": int(len(ceiling["members"])),
        "reference": {"name": REFERENCE_NAME, "predictions_reused": True},
        "bootstrap": {"type": "image-level, stratified by visibility level",
                      "n_resamples": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED},
        "metrics": metrics,
        "comparisons": comparisons,
    }

    flat = [{k: v for k, v in r.items() if k != "level_mae_m"}
            | {f"level_{l}_mae_m": m for l, m in r["level_mae_m"].items()} for r in metrics]
    pd.DataFrame(flat).to_csv(METRICS_PATH, index=False)
    write_markdown(result, REPORT_PATH)
    EVALUATION_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nComparison with the TÜBİTAK model (difference = model - TÜBİTAK):")
    for c in comparisons:
        print(f"  {c['model']:28s} MAE {c['mae_m']:.2f} | diff {c['difference_m']:+.2f} "
              f"[{c['ci95_lower']:+.2f}, {c['ci95_upper']:+.2f}] | Holm p {_p(c['wilcoxon_p_holm'])}")
    print(f"\nWritten: {EVALUATION_PATH.relative_to(PROJECT_ROOT).as_posix()}, "
          f"{REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
