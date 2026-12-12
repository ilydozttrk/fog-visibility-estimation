"""
cv_complexity.py

Extended study, Section 9.4: complexity of the 47 candidates
(docs/EXTENDED_STUDY_PROTOCOL.md). Implementation fixed in the Section 13
row of 11.12.2026 (commit 1a90121) before any timing was measured.

- Parameters, out-of-fold MAE and median best epoch come from
  results/cv/analysis/candidates.csv (Section 6); parameter counts are
  re-checked by rebuilding every model.
- GPU inference time of the full model: fp32, eval, no_grad,
  cudnn.benchmark = False, batch 1, 224 x 224, one fixed synthetic image
  (pre-processing excluded), synchronize before and after each call.
  Two rounds (registry order, then reversed), 20 warm-up + 200 timed calls
  per candidate and round; mean / median / p95 over the 400 calls.
- Pareto fronts: MAE vs total parameters and MAE vs mean GPU time.
- Practical recommendation (Section 7): in the best set, the fastest
  candidate; among candidates within 5 % of the fastest, the one with the
  fewest total parameters.

Usage
-----
python -m src.evaluation.cv_complexity time
python -m src.evaluation.cv_complexity analyze
python -m src.evaluation.cv_complexity plot      # figure only, from saved outputs

Outputs: results/cv/complexity/{timing.csv, complexity.csv, analysis.json},
figures/cv_complexity_pareto.png (no dataset images; all committed).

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATES_CSV = PROJECT_ROOT / "results" / "cv" / "analysis" / "candidates.csv"
CV_ANALYSIS_JSON = PROJECT_ROOT / "results" / "cv" / "analysis" / "cv_analysis.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "cv" / "complexity"
TIMING_PATH = OUTPUT_DIR / "timing.csv"
FIGURE_PATH = PROJECT_ROOT / "figures" / "cv_complexity_pareto.png"

WARMUP = 20
TIMED = 200
ROUNDS = 2
NEAR_FASTEST = 0.05
MOR_PER_PROJECT = 0.7658
PAPER_MODEL = "P7"


# =============================================================================
# Timing
# =============================================================================

def time_model(model, x, warmup: int = WARMUP, timed: int = TIMED, synchronize=None) -> np.ndarray:
    """Seconds per forward call (warm-up calls excluded)."""

    import torch

    sync = synchronize or (lambda: None)
    times = np.empty(timed)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        for i in range(timed):
            sync()
            start = time.perf_counter()
            model(x)
            sync()
            times[i] = time.perf_counter() - start
    return times


def fixed_input():
    """First image of data/generated/labels.csv, normalised (batch of 1)."""

    from PIL import Image

    from src.training.dataloader import get_transforms
    from src.training.train_synthetic_cv import DATA_ROOT, LABELS_CSV

    first = pd.read_csv(LABELS_CSV)["filename"].iloc[0]
    with Image.open(DATA_ROOT / first) as handle:
        return get_transforms(224)(handle.convert("RGB"))[None]


def parameter_counts(model) -> dict:
    trainable = list(model.gate.parameters()) + list(model.head.parameters())
    return {"total": int(sum(p.numel() for p in model.parameters())),
            "trainable": int(sum(p.numel() for p in trainable))}


def run_time() -> None:
    import torch

    from src.models.cv_candidates import ALL_CANDIDATES, CandidateModel

    if TIMING_PATH.exists():
        raise FileExistsError(f"{TIMING_PATH} already exists; timing is measured once.")
    if not torch.cuda.is_available():
        raise RuntimeError("Section 9.4 timing must run on the GPU.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    x = fixed_input().to(device)
    sync = torch.cuda.synchronize
    gpu = torch.cuda.get_device_name(0)

    order = [c.candidate_id for c in ALL_CANDIDATES]
    rows = []
    started = time.perf_counter()
    for round_index in range(ROUNDS):
        sequence = order if round_index == 0 else order[::-1]
        for cid in sequence:
            candidate = next(c for c in ALL_CANDIDATES if c.candidate_id == cid)
            model = CandidateModel(candidate, pretrained=True).eval().to(device)
            counts = parameter_counts(model)
            times = time_model(model, x, synchronize=sync)
            rows.append(pd.DataFrame({
                "candidate": cid, "round": round_index + 1, "call": np.arange(TIMED),
                "ms": times * 1000.0, "total_parameters": counts["total"],
                "trainable_parameters": counts["trainable"],
            }))
            model.to("cpu")
            del model
            torch.cuda.empty_cache()
            print(f"  round {round_index + 1} {cid:<16} {np.mean(times) * 1000:7.2f} ms", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timing = pd.concat(rows, ignore_index=True)
    timing.to_csv(TIMING_PATH, index=False)
    meta = {"gpu": gpu, "torch": torch.__version__, "cudnn_benchmark": False, "batch": 1,
            "warmup": WARMUP, "timed": TIMED, "rounds": ROUNDS,
            "seconds": time.perf_counter() - started, "created": date.today().isoformat()}
    (OUTPUT_DIR / "timing_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Timing written in {meta['seconds'] / 60:.1f} min. Next: analyze.")


# =============================================================================
# Analysis
# =============================================================================

def pareto_front(mae: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """True where no other point is at least as good in both and strictly better in one."""

    mae, cost = np.asarray(mae, float), np.asarray(cost, float)
    keep = np.ones(len(mae), dtype=bool)
    for i in range(len(mae)):
        dominated = (mae <= mae[i]) & (cost <= cost[i]) & ((mae < mae[i]) | (cost < cost[i]))
        keep[i] = not dominated.any()
    return keep


def recommend(table: pd.DataFrame, best_set: list[str]) -> dict:
    """Fastest in the best set; within 5 % of it, fewest total parameters (then id)."""

    pool = table[table["candidate"].isin(best_set)]
    fastest = pool["gpu_mean_ms"].min()
    near = pool[pool["gpu_mean_ms"] <= fastest * (1 + NEAR_FASTEST)]
    chosen = near.sort_values(["total_parameters", "candidate"]).iloc[0]
    return {"candidate": str(chosen["candidate"]),
            "fastest_in_best_set_ms": float(fastest),
            "within_5_percent": sorted(near["candidate"].tolist()),
            "rule": "Section 13 row 11.12.2026, item 5"}


def summarise_timing(timing: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, part in timing.groupby("candidate", sort=False):
        r1 = part.loc[part["round"] == 1, "ms"].mean()
        r2 = part.loc[part["round"] == 2, "ms"].mean()
        rows.append({"candidate": cid, "gpu_mean_ms": part["ms"].mean(), "gpu_median_ms": part["ms"].median(),
                     "gpu_p95_ms": float(np.percentile(part["ms"], 95)),
                     "round1_mean_ms": r1, "round2_mean_ms": r2,
                     "round_difference_pct": 100 * (r2 - r1) / r1,
                     "total_parameters_rebuilt": int(part["total_parameters"].iloc[0]),
                     "trainable_parameters_rebuilt": int(part["trainable_parameters"].iloc[0])})
    return pd.DataFrame(rows)


def analyze(timing: pd.DataFrame, candidates: pd.DataFrame, best_set: list[str], winner: str) -> tuple[dict, pd.DataFrame]:
    summary = summarise_timing(timing)
    table = candidates.rename(columns={"candidate_id": "candidate"})[
        ["candidate", "round", "oof_mae_m", "total_parameters", "trainable_parameters", "median_best_epoch"]
    ].merge(summary, on="candidate", how="inner", validate="one_to_one")
    if len(table) != len(candidates):
        raise ValueError("Timing does not cover every candidate.")
    mismatch = table[(table["total_parameters"] != table["total_parameters_rebuilt"])
                     | (table["trainable_parameters"] != table["trainable_parameters_rebuilt"])]
    table["oof_mae_mor_m"] = table["oof_mae_m"] * MOR_PER_PROJECT
    table["pareto_parameters"] = pareto_front(table["oof_mae_m"], table["total_parameters"])
    table["pareto_time"] = pareto_front(table["oof_mae_m"], table["gpu_mean_ms"])
    table["in_best_set"] = table["candidate"].isin(best_set)

    result = {
        "protocol": "Section 9.4 (Section 13 row 11.12.2026); descriptive",
        "n_candidates": int(len(table)),
        "parameter_check": {"mismatches": mismatch["candidate"].tolist(), "passed": mismatch.empty},
        "round_difference_pct": {"median_abs": float(table["round_difference_pct"].abs().median()),
                                 "max_abs": float(table["round_difference_pct"].abs().max())},
        "pareto_parameters": table.loc[table["pareto_parameters"], "candidate"].tolist(),
        "pareto_time": table.loc[table["pareto_time"], "candidate"].tolist(),
        "winner": winner,
        "paper_model": PAPER_MODEL,
        "recommendation": recommend(table, best_set),
        "created": date.today().isoformat(),
    }
    return result, table


def plot(table: pd.DataFrame, result: dict, path: Path = FIGURE_PATH) -> None:
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # validated categorical slots 1-2 (dataviz palette); shape is the secondary encoding
    families = {"vgg": ("#257de0", "o", "VGG"), "res": ("#f47230", "s", "ResNet")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    specs = ((axes[0], "total_parameters", "pareto_parameters", 1e-6, "Toplam parametre (milyon, log)"),
             (axes[1], "gpu_mean_ms", "pareto_time", 1.0, "GPU çıkarım süresi, batch 1 (ms)"))
    from src.models.cv_candidates import get_candidate

    for ax, col, front, scale, label in specs:
        for key, (color, marker, name) in families.items():
            part = table[[get_candidate(c).backbone.startswith("vgg") == (key == "vgg") for c in table["candidate"]]]
            ax.scatter(part[col] * scale, part["oof_mae_m"], s=40, color=color, marker=marker, alpha=0.8,
                       edgecolor="white", linewidth=0.8, label=name, zorder=2)
        fr = table[table[front]].sort_values(col)
        ax.step(fr[col] * scale, fr["oof_mae_m"], where="post", color="#444444", lw=1.5, zorder=1,
                label="Pareto cephesi")
        ax.scatter(fr[col] * scale, fr["oof_mae_m"], s=90, facecolor="none", edgecolor="#222222",
                   lw=1.2, zorder=3)
        marks = set(fr["candidate"]) | {result["winner"], result["paper_model"], result["recommendation"]["candidate"]}
        placed = []
        for _, row in table[table["candidate"].isin(marks)].sort_values("oof_mae_m").iterrows():
            xy = (row[col] * scale, row["oof_mae_m"])
            # merge labels of points that sit on top of each other (e.g. B-VGG16G and its attention variants)
            near = [p for p in placed if abs(np.log(p["xy"][0] / xy[0])) < 0.03 and abs(p["xy"][1] - xy[1]) < 0.8]
            if near:
                near[0]["names"].append(row["candidate"])
                continue
            placed.append({"xy": xy, "names": [row["candidate"]]})
        span = np.ptp(np.log(table[col] * scale)) if col == "total_parameters" else np.ptp(table[col] * scale)
        position = (lambda v: np.log(v)) if col == "total_parameters" else (lambda v: v)
        drawn = []
        for item in placed:
            names = item["names"]
            text = names[0] if len(names) == 1 else f"{min(names, key=len)} (+{len(names) - 1})"
            # a label whose neighbour sits close below it goes above the point instead
            clash = any(abs(position(d[0]) - position(item["xy"][0])) < 0.15 * span
                        and abs(d[1] - item["xy"][1]) < 1.5 and not up for d, up in drawn)
            offset, va = ((7, 6), "bottom") if clash else ((7, -2), "top")
            ax.annotate(text, item["xy"], fontsize=7.5, xytext=offset, textcoords="offset points",
                        color="#222222", va=va)
            drawn.append((item["xy"], clash))
        if col == "total_parameters":
            ax.set_xscale("log")
            ax.set_xticks([10, 15, 20, 30, 40])
            ax.set_xticks([], minor=True)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(label)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("CV dışı MAE (m, %2 ölçeği)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("MAE–karmaşıklık Pareto cepheleri (47 aday)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_analyze() -> None:
    analysis_path = OUTPUT_DIR / "analysis.json"
    if analysis_path.exists():
        raise FileExistsError(f"{analysis_path} already exists.")
    timing = pd.read_csv(TIMING_PATH)
    candidates = pd.read_csv(CANDIDATES_CSV)
    cv = json.loads(CV_ANALYSIS_JSON.read_text(encoding="utf-8"))
    result, table = analyze(timing, candidates, cv["best_set"], cv["winner"])
    meta_path = OUTPUT_DIR / "timing_meta.json"
    if meta_path.exists():
        result["timing"] = json.loads(meta_path.read_text(encoding="utf-8"))
    table.to_csv(OUTPUT_DIR / "complexity.csv", index=False)
    analysis_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(table, result)
    print(json.dumps({k: result[k] for k in ("parameter_check", "round_difference_pct", "pareto_parameters",
                                             "pareto_time", "recommendation")}, indent=2))


def run_plot() -> None:
    """Re-render the figure from the saved table and analysis (no new computation)."""

    table = pd.read_csv(OUTPUT_DIR / "complexity.csv")
    result = json.loads((OUTPUT_DIR / "analysis.json").read_text(encoding="utf-8"))
    plot(table, result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 9.4: complexity and GPU timing.")
    parser.add_argument("command", choices=["time", "analyze", "plot"])
    args = parser.parse_args()
    {"time": run_time, "analyze": run_analyze, "plot": run_plot}[args.command]()


if __name__ == "__main__":
    main()
