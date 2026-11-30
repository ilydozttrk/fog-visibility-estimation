"""
cv_reproducibility.py

Extended study: reproducibility check of the primary CV repeat that
saved checkpoints (docs/EXTENDED_STUDY_PROTOCOL.md, Section 13, row of
29.11.2026, item 2). For every run, best_validation_mae_m and
best_epoch of the repeat (results/cv/primary_checkpoints/) are compared
with the original (results/cv/primary/). The original remains the only
source of the Section 6 results.

Usage
-----
python -m src.evaluation.cv_reproducibility

Outputs
-------
results/cv/primary_checkpoints/reproducibility.json
docs/reports/cv_reproducibility.md

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.cv_candidates import ALL_CANDIDATES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_DIR = PROJECT_ROOT / "results" / "cv" / "primary"
REPEAT_DIR = PROJECT_ROOT / "results" / "cv" / "primary_checkpoints"
OUTPUT_JSON = REPEAT_DIR / "reproducibility.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "cv_reproducibility.md"
CHECKPOINT_NAME = "trainable.pth"


def compare_runs(original: Path = ORIGINAL_DIR, repeat: Path = REPEAT_DIR) -> pd.DataFrame:
    rows = []

    for path in sorted(original.rglob("summary.json")):
        relative = path.relative_to(original)
        repeat_path = repeat / relative
        if not repeat_path.exists():
            raise FileNotFoundError(f"Missing repeat run: {repeat_path.parent}")

        a = json.loads(path.read_text(encoding="utf-8"))
        b = json.loads(repeat_path.read_text(encoding="utf-8"))

        rows.append({
            "run": relative.parent.as_posix(),
            "candidate_id": a["candidate_id"],
            "original_validation_mae_m": a["best_validation_mae_m"],
            "repeat_validation_mae_m": b["best_validation_mae_m"],
            "original_best_epoch": a["best_epoch"],
            "repeat_best_epoch": b["best_epoch"],
            "checkpoint_saved": bool(b.get("checkpoint_saved")) and (repeat_path.parent / CHECKPOINT_NAME).exists(),
        })

    table = pd.DataFrame(rows)
    table["absolute_difference_m"] = (
        table["repeat_validation_mae_m"] - table["original_validation_mae_m"]
    ).abs()
    return table


def winner(table: pd.DataFrame, column: str) -> str:
    """W of Section 6.2 recomputed from one set of validation MAEs (no tie handling needed here)."""
    fold = table["run"].str.split("/").str[1]
    per_fold = table.assign(fold=fold).groupby(["candidate_id", "fold"])[column].mean()
    return per_fold.groupby("candidate_id").mean().idxmin()


def summarise(table: pd.DataFrame, expected_runs: int) -> dict:
    return {
        "runs_compared": int(len(table)),
        "expected_runs": expected_runs,
        "checkpoints_saved": int(table["checkpoint_saved"].sum()),
        "max_absolute_difference_m": float(table["absolute_difference_m"].max()),
        "mean_absolute_difference_m": float(table["absolute_difference_m"].mean()),
        "identical_validation_mae_runs": int((table["absolute_difference_m"] == 0).sum()),
        "different_best_epoch_runs": int(
            (table["original_best_epoch"] != table["repeat_best_epoch"]).sum()
        ),
        "winner_original": winner(table, "original_validation_mae_m"),
        "winner_repeat": winner(table, "repeat_validation_mae_m"),
    }


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# Birincil CV tekrarının tekrarlanabilirliği",
        "",
        f"Üretim: {datetime.now().strftime('%Y-%m-%d %H:%M')} — `python -m src.evaluation.cv_reproducibility`",
        "",
        "Protokol: §13, 29.11.2026 satırı, madde 2. Birincil CV (Bölüm 6) aynı kod yolu, ayarlar, katlar ve "
        "seed'lerle, başlık ve attention ağırlıkları kaydedilerek tekrarlandı. Bölüm 6'nın sonuçları orijinal "
        "koşulardan gelir; tekrar yalnızca Bölüm 9.1–9.3'teki modelleri sağlar.",
        "",
        "| Ölçüt | Değer |",
        "|---|---:|",
        f"| Karşılaştırılan koşu | {summary['runs_compared']} / {summary['expected_runs']} |",
        f"| Kaydedilen checkpoint | {summary['checkpoints_saved']} |",
        f"| `best_validation_mae_m` en büyük mutlak fark (m) | {summary['max_absolute_difference_m']:.6f} |",
        f"| `best_validation_mae_m` ortalama mutlak fark (m) | {summary['mean_absolute_difference_m']:.6f} |",
        f"| Doğrulama MAE'si bire bir aynı olan koşu | {summary['identical_validation_mae_runs']} |",
        f"| En iyi epoch'u farklı olan koşu | {summary['different_best_epoch_runs']} |",
        f"| Sentetik kazanan W (orijinal → tekrar) | {summary['winner_original']} → {summary['winner_repeat']} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    table = compare_runs()
    summary = summarise(table, expected_runs=len(ALL_CANDIDATES) * 6 * 3)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, REPORT_PATH)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
