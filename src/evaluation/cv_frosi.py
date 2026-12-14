"""
cv_frosi.py

Extended study, FROSI part of Section 9.2 (docs/EXTENDED_STUDY_PROTOCOL.md).
Implementation and the scale-interpretation rule were fixed in the Section 13
row of 13.12.2026 before any model was run on FROSI.

Data: the 3 528 foggy images of FROSI (168 locations x 3 sign types x 7 fog
levels 50..400 m), read directly from data/raw/frosi/FROSI.zip. Nothing is
trained, tuned or selected on FROSI.

Models
  fvei:      paper model P7 seed 123 and B-VGG16 seed 123 (FVEI finalists)
  synthetic: P7 and B-VGG16 primary CV models, mean of 6 folds x 3 seeds
  reference: TUBITAK model vgg16_fvei_block5_best.pth

Primary measure: Spearman rho (prediction vs fog level), 95% CI by location
cluster bootstrap. Secondary: within-sequence rho, per-level medians, MAE and
mean signed error on two scales (A: level is on the project 2 % scale;
B: level is a MOR / 5 % value -> target = level x 1.3058).

Usage
-----
python -m src.evaluation.cv_frosi infer
python -m src.evaluation.cv_frosi analyze

Outputs (results/cv/external/frosi/)
------------------------------------
verification.json, analysis.json, summary.csv, levels.csv   (committed)
predictions.csv                                              (per image, not committed)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import time
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.cv_external import (
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    CHECKPOINT_ROOT,
    N_FOLDS,
    SEEDS,
    VERIFY_TOLERANCE_M,
    cluster_bootstrap_mean_ci,
    cluster_bootstrap_spearman_ci,
    spearman,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROSI_ZIP = PROJECT_ROOT / "data" / "raw" / "frosi" / "FROSI.zip"
FINALISTS_DIR = PROJECT_ROOT / "results" / "fvei" / "finalists"
TUBITAK_CHECKPOINT = PROJECT_ROOT / "results" / "checkpoints" / "vgg16_fvei_block5_best.pth"

OUTPUT_DIR = PROJECT_ROOT / "results" / "cv" / "external" / "frosi"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
VERIFICATION_PATH = OUTPUT_DIR / "verification.json"
ANALYSIS_PATH = OUTPUT_DIR / "analysis.json"
SUMMARY_PATH = OUTPUT_DIR / "summary.csv"
LEVELS_PATH = OUTPUT_DIR / "levels.csv"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "cv_frosi.md"

LEVELS = (50, 100, 150, 200, 250, 300, 400)
SIGN_TYPES = ("pieton", "stop", "vitesse")
N_LOCATIONS = 168
MOR_TO_PROJECT = math.log(0.02) / math.log(0.05)      # 1.3058
SCALES = {"A": 1.0, "B": MOR_TO_PROJECT}
SCALE_NAMES = {"A": "level on the project 2 % contrast scale (target = level)",
               "B": "level is MOR, 5 % contrast (target = level x 1.3058)"}
FVEI_SEED = 123
CV_CANDIDATES = ("P7", "B-VGG16")
MODELS = (
    # (model id, kind, candidate)
    ("P7 (FVEI, seed 123)", "fvei", "P7"),
    ("B-VGG16 (FVEI, seed 123)", "fvei", "B-VGG16"),
    ("P7 (synthetic CV, 18 models)", "synthetic", "P7"),
    ("B-VGG16 (synthetic CV, 18 models)", "synthetic", "B-VGG16"),
    ("TÜBİTAK VGG16", "reference", None),
)
BATCH = 32
SCALE_LABEL_NONE = "none: no written answer from the data owners at analysis time; both scales equal"
SCALE_LABEL_B = "B primary, A sensitivity: written answer from D. Gruyer on 14.12.2026 (5 % contrast)"
SCALE_LABEL_TR = {
    SCALE_LABEL_NONE:
        "yok. Analiz anında veri sahiplerinden yazılı yanıt yoktu; iki ölçek eşit ağırlıkta raporlanır.",
    SCALE_LABEL_B:
        "ölçek B birincil, ölçek A duyarlılık analizi.",
}
SCALE_LABEL_NOTE_TR = {
    SCALE_LABEL_B: (
        "D. Gruyer 14.12.2026'da (18.12.2026 sınırından önce) e-postayla yanıt verdi ve eşik sorusu için "
        "FROSI'nin tanımlandığı MVA 2015 makalesine yönlendirdi (Belaroussi ve Gruyer, \"Road sign-aided "
        "estimation of visibility conditions\"). Makalenin 2. bölümü görüş mesafesini %5 kontrastla, "
        "d_vis = ln(20)/β olarak tanımlar; bu ölçek B'dir. Yanıt doğrudan bir sayı vermez, makaleye "
        "yönlendirir. Makale 100–400 m arası 6 yoğunluk anlatır; arşivdeki 50 m düzeyi makalede yoktur ve "
        "aynı tanımın bu düzeye de uygulandığı varsayılmıştır. Etiket analizden sonra, §13 kuralına göre "
        "değişti; sayılar yeniden hesaplanmadı."
    ),
}
NAME_RE = re.compile(r"^Fog/(\d+)/([a-z]+)_(\d{4})_fog_(\d+)\.png$")


# =============================================================================
# Data
# =============================================================================

def frosi_frame(names: list[str]) -> pd.DataFrame:
    """One row per foggy image; checks the complete 168 x 3 x 7 design."""

    rows = []
    for name in names:
        match = NAME_RE.match(name)
        if not match:
            continue
        folder, sign, location, level = match.groups()
        if folder != level:
            raise ValueError(f"Level mismatch in {name}")
        rows.append({"member": name, "level_m": int(level), "sign": sign,
                     "location": int(location), "sequence": f"{sign}_{location}"})
    frame = pd.DataFrame(rows).sort_values(["level_m", "sign", "location"]).reset_index(drop=True)
    if sorted(frame["level_m"].unique()) != list(LEVELS) or sorted(frame["sign"].unique()) != list(SIGN_TYPES):
        raise ValueError("Unexpected FROSI levels or sign types.")
    if frame["location"].nunique() != N_LOCATIONS or len(frame) != N_LOCATIONS * len(SIGN_TYPES) * len(LEVELS):
        raise ValueError(f"Unexpected FROSI design: {len(frame)} images.")
    if frame.duplicated(["level_m", "sequence"]).any():
        raise ValueError("Duplicate FROSI images.")
    return frame


def load_images(zip_path: Path, members: list[str]):
    """Resized uint8 images; normalised per batch exactly as get_transforms()."""

    import torch
    from PIL import Image
    from torchvision.transforms import functional as F

    from src.training.config import IMAGE_SIZE

    out = torch.empty((len(members), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
    with zipfile.ZipFile(zip_path) as archive:
        for i, member in enumerate(members):
            with Image.open(io.BytesIO(archive.read(member))) as handle:
                image = F.resize(handle.convert("RGB"), [IMAGE_SIZE, IMAGE_SIZE])
                out[i] = F.pil_to_tensor(image)
    return out


def normalise(batch_uint8):
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (batch_uint8.float().div(255) - mean) / std


# =============================================================================
# Inference
# =============================================================================

def predict_full(model, images) -> np.ndarray:
    import torch

    from src.training.config import DEVICE

    model.to(DEVICE).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            x = normalise(images[start:start + BATCH]).to(DEVICE)
            out.append(model(x).reshape(-1).cpu())
    model.to("cpu")
    return torch.cat(out).numpy().astype(float)


def load_fvei_finalist(candidate_id: str):
    import torch

    from src.training.train_fvei_finalists import build_finalist

    path = FINALISTS_DIR / candidate_id / f"seed_{FVEI_SEED}" / "best.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("test_used_for_selection", True) or checkpoint.get("candidate_id") != candidate_id:
        raise RuntimeError(f"Unexpected checkpoint metadata: {path}")
    model = build_finalist(candidate_id, FVEI_SEED, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def load_tubitak():
    import torch

    from src.training.train_vgg16 import build_vgg16_regression_model

    checkpoint = torch.load(TUBITAK_CHECKPOINT, map_location="cpu", weights_only=False)
    model = build_vgg16_regression_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def predict_synthetic_cv(candidate_id: str, images, checks: list) -> np.ndarray:
    """Mean of the 18 primary CV models; each is first verified on its synthetic test fold."""

    import torch

    from src.evaluation.cv_external import compute_prefix, predict_cached
    from src.models.cv_candidates import CandidateModel, get_candidate
    from src.training.config import DEVICE
    from src.training.train_synthetic_cv import DATA_ROOT, load_frame, load_trainable_state

    model = CandidateModel(get_candidate(candidate_id), pretrained=True)
    synthetic = load_frame()
    synthetic_row = pd.Series(np.arange(len(synthetic)), index=synthetic["filename"])
    synthetic_cache = compute_prefix(model.prefix, [str(DATA_ROOT / f) for f in synthetic["filename"]])

    states = []
    model.to(DEVICE)
    for k in range(N_FOLDS):
        for seed in SEEDS:
            run_dir = CHECKPOINT_ROOT / candidate_id / f"fold_{k}" / f"seed_{seed}"
            state = torch.load(run_dir / "trainable.pth", map_location="cpu", weights_only=False)["state"]
            load_trainable_state(model, state)
            stored = pd.read_csv(run_dir / "test_predictions.csv")
            again = predict_cached(model, synthetic_cache[synthetic_row.loc[stored["filename"]].to_numpy()])
            checks.append({"candidate": candidate_id, "fold": k, "seed": seed,
                           "max_abs_diff_m": float(np.max(np.abs(again - stored["prediction_m"])))})
            states.append(state)
    del synthetic_cache

    total = np.zeros(len(images))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            cached = model.prefix(normalise(images[start:start + BATCH]).to(DEVICE))
            for state in states:
                load_trainable_state(model, state)
                total[start:start + BATCH] += model.forward_from_cache(cached).reshape(-1).cpu().numpy()
    model.to("cpu")
    return total / len(states)


def run_infer() -> None:
    import torch

    from src.training.config import DEVICE

    if PREDICTIONS_PATH.exists():
        raise FileExistsError(f"{PREDICTIONS_PATH} already exists; inference is run once.")
    with zipfile.ZipFile(FROSI_ZIP) as archive:
        frame = frosi_frame(archive.namelist())
    started = time.perf_counter()
    images = load_images(FROSI_ZIP, frame["member"].tolist())
    print(f"FROSI: {len(frame)} images loaded ({time.perf_counter() - started:.0f} s).", flush=True)

    checks: list = []
    rows = []
    for model_id, kind, candidate in MODELS:
        if kind == "fvei":
            prediction = predict_full(load_fvei_finalist(candidate), images)
        elif kind == "synthetic":
            prediction = predict_synthetic_cv(candidate, images, checks)
        else:
            prediction = predict_full(load_tubitak(), images)
        rows.append(pd.DataFrame({"model": model_id, "kind": kind, "member": frame["member"],
                                  "level_m": frame["level_m"], "sign": frame["sign"],
                                  "location": frame["location"], "sequence": frame["sequence"],
                                  "prediction_m": prediction}))
        print(f"  {model_id}: done", flush=True)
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
    pd.concat(rows).to_csv(PREDICTIONS_PATH, index=False)
    print(f"Verified {len(checks)} CV runs (max diff {worst['max_abs_diff_m']:.2e} m). Next: analyze.")


# =============================================================================
# Analysis
# =============================================================================

def sequence_rhos(part: pd.DataFrame) -> pd.DataFrame:
    """Per 7-level sequence: Spearman rho and strict monotonicity."""

    rows = []
    for sequence, seq in part.sort_values("level_m").groupby("sequence", sort=False):
        p = seq["prediction_m"].to_numpy()
        rows.append({"sequence": sequence, "location": int(seq["location"].iloc[0]),
                     "rho": spearman(p, seq["level_m"].to_numpy()),
                     "monotone": bool(np.all(np.diff(p) > 0))})
    return pd.DataFrame(rows)


def analyze_model(part: pd.DataFrame) -> tuple[dict, list[dict]]:
    x, level = part["prediction_m"].to_numpy(), part["level_m"].to_numpy().astype(float)
    locations = part["location"].to_numpy()
    seqs = sequence_rhos(part)
    seq_rho = seqs["rho"].to_numpy()
    valid = ~np.isnan(seq_rho)
    entry = {
        "n": int(len(part)),
        "rho": spearman(x, level),
        "rho_ci95": (cluster_bootstrap_spearman_ci(x, level, locations)
                     if np.ptp(x) > 0 else [float("nan"), float("nan")]),
        "sequence_rho_mean": float(np.mean(seq_rho[valid])) if valid.any() else float("nan"),
        "sequence_rho_ci95": (cluster_bootstrap_mean_ci(seq_rho[valid], seqs["location"].to_numpy()[valid])
                              if valid.any() else [float("nan"), float("nan")]),
        "sequences_constant": int((~valid).sum()),
        "monotone_share": float(seqs["monotone"].mean()),
        "median_prediction_m": float(np.median(x)),
        "scales": {},
    }
    for scale, factor in SCALES.items():
        target = level * factor
        error = x - target
        entry["scales"][scale] = {
            "mae_m": float(np.mean(np.abs(error))),
            "mae_ci95": cluster_bootstrap_mean_ci(np.abs(error), locations),
            "mean_signed_error_m": float(np.mean(error)),
            "mean_signed_error_ci95": cluster_bootstrap_mean_ci(error, locations),
        }
    levels = []
    for lv in LEVELS:
        p = x[level == lv]
        row = {"level_m": lv, "n": int(len(p)), "median_prediction_m": float(np.median(p)),
               "q25_m": float(np.percentile(p, 25)), "q75_m": float(np.percentile(p, 75))}
        for scale, factor in SCALES.items():
            e = p - lv * factor
            row[f"target_{scale}_m"] = lv * factor
            row[f"mae_{scale}_m"] = float(np.mean(np.abs(e)))
            row[f"mean_signed_error_{scale}_m"] = float(np.mean(e))
        levels.append(row)
    entry["levels"] = levels
    return entry, levels


def analyze(pred: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    result = {
        "protocol": "Section 9.2 FROSI (Section 13 row 13.12.2026); descriptive, no decision",
        "primary": "Spearman rho (prediction vs fog level) on all images; 95% CI by location-cluster bootstrap",
        "scales": SCALE_NAMES,
        "mor_to_project": MOR_TO_PROJECT,
        "scale_label": SCALE_LABEL_NONE,
        "bootstrap": {"unit": "location (168)", "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "models": {},
        "created": date.today().isoformat(),
    }
    summary, level_rows = [], []
    for model_id, part in pred.groupby("model", sort=False):
        entry, levels = analyze_model(part)
        entry["kind"] = part["kind"].iloc[0]
        result["models"][model_id] = entry
        flat = {"model": model_id, "kind": entry["kind"], "n": entry["n"], "rho": entry["rho"],
                "rho_ci95_low": entry["rho_ci95"][0], "rho_ci95_high": entry["rho_ci95"][1],
                "sequence_rho_mean": entry["sequence_rho_mean"], "monotone_share": entry["monotone_share"],
                "median_prediction_m": entry["median_prediction_m"]}
        for scale, s in entry["scales"].items():
            flat.update({f"mae_{scale}_m": s["mae_m"], f"mae_{scale}_ci95_low": s["mae_ci95"][0],
                         f"mae_{scale}_ci95_high": s["mae_ci95"][1],
                         f"mean_signed_error_{scale}_m": s["mean_signed_error_m"]})
        summary.append(flat)
        level_rows += [{"model": model_id, **row} for row in levels]
    return result, pd.DataFrame(summary), pd.DataFrame(level_rows)


def _ci(values: list[float], digits: int = 2) -> str:
    return f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"


def write_report(result: dict, verification: dict, path: Path = REPORT_PATH) -> None:
    models = result["models"]
    lines = [
        "# Bölüm 9.2: FROSI dış testi",
        "",
        "Kaynak: `src/evaluation/cv_frosi.py`; kural: `docs/EXTENDED_STUDY_PROTOCOL.md` §13, 13.12.2026. "
        "Betimleyicidir; hiçbir seçimi, makale modelini veya TÜBİTAK modelini değiştirmez.",
        "",
        "## Veri ve modeller",
        "",
        f"- FROSI: {N_LOCATIONS} konum × 3 işaret türü × 7 sis düzeyi (50–400 m) = "
        f"{next(iter(models.values()))['n']} sisli görüntü. FROSI hiçbir eğitim, seçim veya ayarda kullanılmadı.",
        "- Ön işleme eğitimdekiyle aynı (224 × 224'e yeniden boyutlandırma). FROSI'nin en-boy oranı 2.33, "
        "FRIDA'nınki 1.33; görüntüler daha güçlü yatay sıkıştırılır. Bu bir alan farkıdır.",
        f"- Sentetik CV checkpoint doğrulaması: {verification['runs_checked']} koşu, en büyük fark "
        f"{verification['max_abs_diff_m']:.1e} m (tolerans {verification['tolerance_m']} m).",
        "",
        "## Ölçek",
        "",
        ("FROSI düzeylerinin kontrast eşiği analiz anında veri sahiplerince doğrulanmamıştı. "
         if result["scale_label"] == SCALE_LABEL_NONE else "")
        + "Ölçek A: düzey projenin %2 ölçeğinde "
        f"(hedef = düzey). Ölçek B: düzey MOR'dur, %5 eşiği (hedef = düzey × {MOR_TO_PROJECT:.4f}). "
        "FVEI'de eğitilmiş modellerin çıktısı FVEI etiket ölçeğindedir; onun eşiği bilinmiyor. "
        f"Ölçek etiketi: {SCALE_LABEL_TR.get(result['scale_label'], result['scale_label'])}",
        "",
        *([SCALE_LABEL_NOTE_TR[result["scale_label"]], ""] if result["scale_label"] in SCALE_LABEL_NOTE_TR else []),
        "## Birincil ölçü: Spearman ρ ve sıralama",
        "",
        "| Model | ρ [%95 GA] | Dizi içi ρ ortalaması [%95 GA] | Kesin artan dizi oranı | Medyan tahmin (m) |",
        "|---|---|---|---|---|",
    ]
    for mid, m in models.items():
        lines.append(f"| {mid} | {m['rho']:.3f} {_ci(m['rho_ci95'], 3)} | {m['sequence_rho_mean']:.3f} "
                     f"{_ci(m['sequence_rho_ci95'], 3)} | {m['monotone_share']:.1%} | {m['median_prediction_m']:.1f} |")
    lines += ["", "GA: 168 konum üzerinden küme bootstrap'i (10 000 tekrar, seed 42).", "",
              "## MAE ve ortalama işaretli hata (iki ölçek)", "",
              "| Model | MAE A [%95 GA] | Hata A | MAE B [%95 GA] | Hata B |", "|---|---|---|---|---|"]
    for mid, m in models.items():
        a, b = m["scales"]["A"], m["scales"]["B"]
        lines.append(f"| {mid} | {a['mae_m']:.1f} {_ci(a['mae_ci95'], 1)} | {a['mean_signed_error_m']:+.1f} | "
                     f"{b['mae_m']:.1f} {_ci(b['mae_ci95'], 1)} | {b['mean_signed_error_m']:+.1f} |")
    lines += ["", "Hata = tahmin − hedef (m).", "", "## Düzey başına medyan tahmin (m)", "",
              "| Model | " + " | ".join(f"{lv} m" for lv in LEVELS) + " |",
              "|---|" + "---|" * len(LEVELS)]
    for mid, m in models.items():
        lines.append(f"| {mid} | " + " | ".join(f"{r['median_prediction_m']:.0f}" for r in m["levels"]) + " |")
    lines += ["", "Hedef, ölçek A: " + ", ".join(str(lv) for lv in LEVELS) + " m; ölçek B: "
              + ", ".join(f"{lv * MOR_TO_PROJECT:.0f}" for lv in LEVELS) + " m.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_analyze() -> None:
    if ANALYSIS_PATH.exists():
        raise FileExistsError(f"{ANALYSIS_PATH} already exists.")
    pred = pd.read_csv(PREDICTIONS_PATH)
    verification = json.loads(VERIFICATION_PATH.read_text(encoding="utf-8"))
    result, summary, levels = analyze(pred)
    ANALYSIS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary.to_csv(SUMMARY_PATH, index=False)
    levels.to_csv(LEVELS_PATH, index=False)
    write_report(result, verification)
    print(f"Written: {ANALYSIS_PATH.name}, {SUMMARY_PATH.name}, {LEVELS_PATH.name}, {REPORT_PATH.name}.")


def run_relabel() -> None:
    """Section 13 scale-label rule: change only the label in analysis.json and the report; no recomputation."""
    result = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    if result["scale_label"] != SCALE_LABEL_NONE:
        raise ValueError(f"Scale label already set: {result['scale_label']}")
    result["scale_label"] = SCALE_LABEL_B
    result["scale_label_changed"] = date.today().isoformat()
    verification = json.loads(VERIFICATION_PATH.read_text(encoding="utf-8"))
    ANALYSIS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(result, verification)
    print(f"Relabelled: {ANALYSIS_PATH.name}, {REPORT_PATH.name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 9.2 FROSI external test.")
    parser.add_argument("command", choices=["infer", "analyze", "relabel"])
    args = parser.parse_args()
    {"infer": run_infer, "analyze": run_analyze, "relabel": run_relabel}[args.command]()


if __name__ == "__main__":
    main()
