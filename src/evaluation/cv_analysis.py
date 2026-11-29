"""
cv_analysis.py

Extended study, synthetic stage: selection and evaluation of the
47 pre-registered candidates (docs/EXTENDED_STUDY_PROTOCOL.md,
Section 6). Implementation details that the protocol leaves open are
fixed in Section 13 (row of 29.11.2026) before this script is run on
the real results.

Definitions
-----------
v(c, k)  mean inner-validation MAE of candidate c in outer fold k
         (mean of best_validation_mae_m over the seeds)
t(c, k)  MAE on outer test fold k of the seed-averaged predictions
OOF      out-of-fold predictions: every image appears once, predicted
         by the seed-averaged models of the fold in which it is test

Primary result (6.1): nested selection error
    c*_k = argmin_c v(c, k),  E = mean_k t(c*_k, k)
Synthetic winner (6.2): W = argmin_c mean_k v(c, k)
Comparisons (6.3/6.4): group-level two-sided Wilcoxon over the 70
scene groups, Holm within each family, group bootstrap 95% CI of the
image-level MAE difference (10 000 resamples, seed 42) and fold
consistency.

Usage
-----
python -m src.evaluation.cv_analysis

Outputs
-------
docs/reports/cv_analysis.md
results/cv/analysis/cv_analysis.json
results/cv/analysis/candidates.csv
results/cv/analysis/comparisons.csv
results/cv/analysis/per_level.csv

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import page_trend_test, t as student_t, wilcoxon

from src.evaluation.statistical_analysis import (
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    cluster_bootstrap_mean,
    holm_correction,
    paired_wilcoxon,
)
from src.models.cv_candidates import ALL_CANDIDATES, CANDIDATES_BY_ID


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRIMARY_DIR = PROJECT_ROOT / "results" / "cv" / "primary"
ANALYSIS_DIR = PROJECT_ROOT / "results" / "cv" / "analysis"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "cv_analysis.md"

N_FOLDS = 6
PROTOCOL_SEEDS = (42, 7, 123)
MAX_EPOCHS = 200
PATIENCE = 20

ALPHA = 0.05
EQUIVALENCE_MARGIN_M = 5.0
MIN_CONSISTENT_FOLDS = 5
MOR_FACTOR = 0.7658

# Nadeau-Bengio correction: n_test / n_train of one outer fold.
NB_TEST_TRAIN_RATIO = 112 / 448

LABEL_IMPROVEMENT = "Anlamlı iyileşme"
LABEL_WORSENING = "Anlamlı kötüleşme"
LABEL_EQUIVALENCE = "Pratik eşdeğerlik"
LABEL_PARTIAL = "Kısmi kanıt"
LABEL_UNCLEAR = "Belirsiz"

VGG_DEPTH = ("B-VGG11", "B-VGG13", "B-VGG16", "B-VGG19")
RESNET_DEPTH = ("B-R18", "B-R34", "B-R50v1", "B-R101")
MECHANISMS = ("SE", "CBAM", "CA")


# =============================================================================
# Loading
# =============================================================================

def load_candidate(candidate_dir: Path, seeds: tuple[int, ...]) -> dict:
    """
    Read the 6 x len(seeds) runs of one candidate.

    Returns v (fold -> mean inner-validation MAE), the seed-averaged
    OOF frame, and the run summaries.
    """

    summaries = []
    validation = {}
    folds = []

    for k in range(N_FOLDS):
        fold_predictions = []
        fold_validation = []

        for seed in seeds:
            run_dir = candidate_dir / f"fold_{k}" / f"seed_{seed}"
            summary_path = run_dir / "summary.json"

            if not summary_path.exists():
                raise FileNotFoundError(f"Missing run: {run_dir}")

            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if summary.get("dry_run"):
                raise ValueError(f"Dry-run output in primary results: {run_dir}")
            if summary["max_epochs"] != MAX_EPOCHS or summary["patience"] != PATIENCE:
                raise ValueError(f"Non-protocol budget: {run_dir}")

            summaries.append(summary)
            fold_validation.append(summary["best_validation_mae_m"])

            predictions = pd.read_csv(run_dir / "test_predictions.csv")
            predictions["seed"] = seed
            fold_predictions.append(predictions)

        validation[k] = float(np.mean(fold_validation))

        stacked = pd.concat(fold_predictions, ignore_index=True)
        averaged = (
            stacked.groupby(
                ["filename", "scene_key", "group_id", "environment",
                 "cv_fold", "ground_truth_m"],
                as_index=False,
                sort=False,
            )["prediction_m"].mean()
        )

        if len(averaged) * len(seeds) != len(stacked):
            raise ValueError(f"Seeds disagree on test images: {candidate_dir}, fold {k}")
        if set(averaged["cv_fold"]) != {k}:
            raise ValueError(f"Test images outside fold {k}: {candidate_dir}")

        folds.append(averaged)

    oof = pd.concat(folds, ignore_index=True)
    oof["error_m"] = oof["prediction_m"] - oof["ground_truth_m"]
    oof["absolute_error_m"] = oof["error_m"].abs()

    if oof["filename"].duplicated().any():
        raise ValueError(f"Image predicted in more than one fold: {candidate_dir}")

    oof = oof.sort_values("filename").reset_index(drop=True)

    return {"v": validation, "oof": oof, "summaries": summaries}


def load_all(
    root: Path = PRIMARY_DIR,
    candidate_ids: list[str] | None = None,
    seeds: tuple[int, ...] = PROTOCOL_SEEDS,
) -> dict[str, dict]:
    candidate_ids = candidate_ids or [c.candidate_id for c in ALL_CANDIDATES]
    data = {cid: load_candidate(root / cid, seeds) for cid in candidate_ids}

    reference = data[candidate_ids[0]]["oof"]["filename"].tolist()
    for cid, entry in data.items():
        if entry["oof"]["filename"].tolist() != reference:
            raise ValueError(f"{cid} does not cover the same images.")

    return data


def detect_seeds(root: Path = PRIMARY_DIR) -> tuple[int, ...]:
    """Seeds 42, 7, 123, or 42, 7 if the Section 4.1 reduction was used."""

    first = root / ALL_CANDIDATES[0].candidate_id / "fold_0"
    found = {int(p.name.split("_")[1]) for p in first.glob("seed_*")}
    if found == set(PROTOCOL_SEEDS):
        return PROTOCOL_SEEDS
    if found == {42, 7}:
        return (42, 7)
    raise ValueError(f"Unexpected seeds: {sorted(found)}")


# =============================================================================
# Per-candidate quantities
# =============================================================================

def fold_mae(oof: pd.DataFrame) -> dict[int, float]:
    return oof.groupby("cv_fold")["absolute_error_m"].mean().to_dict()


def group_mae(oof: pd.DataFrame) -> pd.Series:
    return oof.groupby("group_id")["absolute_error_m"].mean().sort_index()


def parameter_key(entry: dict) -> tuple[int, int]:
    parameters = entry["summaries"][0]["parameters"]
    return parameters["total"], parameters["trainable"]


def argmin_with_tiebreak(scores: dict[str, float], data: dict[str, dict]) -> str:
    """Lowest score; ties -> fewer total, then trainable parameters, then id."""

    return min(scores, key=lambda c: (scores[c], *parameter_key(data[c]), c))


def candidate_table(data: dict[str, dict]) -> pd.DataFrame:
    rows = []

    for cid, entry in data.items():
        candidate = CANDIDATES_BY_ID.get(cid)
        oof = entry["oof"]
        folds = fold_mae(oof)
        summaries = entry["summaries"]
        gammas = [s["final_gamma"] for s in summaries if s["final_gamma"] is not None]
        target = oof["ground_truth_m"].to_numpy()
        prediction = oof["prediction_m"].to_numpy()
        ss_tot = np.sum((target - target.mean()) ** 2)

        rows.append({
            "candidate_id": cid,
            "round": candidate.round if candidate else None,
            "mean_validation_mae_m": float(np.mean(list(entry["v"].values()))),
            "oof_mae_m": float(oof["absolute_error_m"].mean()),
            "oof_rmse_m": float(np.sqrt(np.mean(oof["error_m"] ** 2))),
            "oof_r2": float(1 - np.sum((target - prediction) ** 2) / ss_tot),
            "mean_signed_error_m": float(oof["error_m"].mean()),
            "fold_mae_sd_m": float(np.std(list(folds.values()), ddof=1)),
            "total_parameters": parameter_key(entry)[0],
            "trainable_parameters": parameter_key(entry)[1],
            "median_best_epoch": float(np.median([s["best_epoch"] for s in summaries])),
            "not_converged_runs": sum(not s["converged_within_budget"] for s in summaries),
            "runs": len(summaries),
            "median_final_gamma": float(np.median(gammas)) if gammas else None,
        })

    table = pd.DataFrame(rows)
    return table.sort_values(["mean_validation_mae_m", "candidate_id"]).reset_index(drop=True)


def per_level_table(data: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for cid, entry in data.items():
        levels = entry["oof"].groupby("ground_truth_m")["absolute_error_m"].mean()
        for level, value in levels.items():
            rows.append({"candidate_id": cid, "ground_truth_m": level, "mae_m": value})
    return pd.DataFrame(rows)


# =============================================================================
# Statistics
# =============================================================================

def nadeau_bengio(fold_differences: np.ndarray) -> dict:
    """Corrected resampled t-test (Nadeau and Bengio, 2003), two-sided."""

    d = np.asarray(fold_differences, dtype=float)
    j = len(d)
    variance = np.var(d, ddof=1)

    if variance == 0:
        p = 1.0 if np.isclose(d.mean(), 0.0) else 0.0
        return {"t": float("nan"), "p_value": p}

    t_value = d.mean() / np.sqrt((1 / j + NB_TEST_TRAIN_RATIO) * variance)
    p = 2 * student_t.sf(abs(t_value), df=j - 1)
    return {"t": float(t_value), "p_value": float(p)}


def compare(reference: pd.DataFrame, compared: pd.DataFrame) -> dict:
    """
    Compare two OOF frames (difference = compared - reference).
    """

    if not reference["filename"].equals(compared["filename"]):
        raise ValueError("OOF frames are not aligned.")

    image_difference = (
        compared["absolute_error_m"].to_numpy()
        - reference["absolute_error_m"].to_numpy()
    )
    interval = cluster_bootstrap_mean(
        image_difference,
        reference["group_id"].to_numpy(),
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED,
    )

    reference_groups = group_mae(reference)
    compared_groups = group_mae(compared)
    test = paired_wilcoxon(reference_groups.to_numpy(), compared_groups.to_numpy())

    reference_folds = fold_mae(reference)
    compared_folds = fold_mae(compared)
    fold_differences = np.array(
        [compared_folds[k] - reference_folds[k] for k in sorted(reference_folds)]
    )

    return {
        "reference_mae_m": float(reference["absolute_error_m"].mean()),
        "compared_mae_m": float(compared["absolute_error_m"].mean()),
        "difference_m": interval.estimate,
        "ci95_lower_m": interval.lower,
        "ci95_upper_m": interval.upper,
        "median_group_difference_m": float(np.median(compared_groups - reference_groups)),
        "wilcoxon_statistic": test["statistic"],
        "p_value": test["p_value"],
        "n_groups": test["n"],
        "folds_compared_better": int(np.sum(fold_differences < 0)),
        "folds_reference_better": int(np.sum(fold_differences > 0)),
        "nadeau_bengio_p": nadeau_bengio(fold_differences)["p_value"],
    }


def comparison_label(
    holm_p: float,
    lower: float,
    upper: float,
    folds_compared_better: int,
    folds_reference_better: int,
    margin: float = EQUIVALENCE_MARGIN_M,
) -> str:
    """Section 6.4, checked in the order given there."""

    significant = holm_p < ALPHA

    if significant and upper < 0 and folds_compared_better >= MIN_CONSISTENT_FOLDS:
        return LABEL_IMPROVEMENT
    if significant and lower > 0 and folds_reference_better >= MIN_CONSISTENT_FOLDS:
        return LABEL_WORSENING
    if lower >= -margin and upper <= margin:
        return LABEL_EQUIVALENCE
    if lower > 0 or upper < 0 or significant:
        return LABEL_PARTIAL
    return LABEL_UNCLEAR


def two_sided_page(matrix: np.ndarray) -> dict:
    """
    Page's trend test over ordered columns (blocks = rows), two-sided:
    twice the smaller of the increasing and decreasing one-sided p.
    """

    increasing = page_trend_test(matrix).pvalue
    decreasing = page_trend_test(matrix[:, ::-1]).pvalue
    return {
        "p_value": float(min(1.0, 2 * min(increasing, decreasing))),
        "direction": "artan MAE" if increasing <= decreasing else "azalan MAE",
        "p_increasing": float(increasing),
        "p_decreasing": float(decreasing),
    }


def apply_holm(rows: list[dict]) -> list[dict]:
    adjusted = holm_correction([row["p_value"] for row in rows])
    for row, p in zip(rows, adjusted):
        row["holm_p"] = p
        if "ci95_lower_m" in row and row.get("kind", "pair") == "pair":
            row["label"] = comparison_label(
                p,
                row["ci95_lower_m"],
                row["ci95_upper_m"],
                row["folds_compared_better"],
                row["folds_reference_better"],
            )
    return rows


# =============================================================================
# Selection (Sections 6.1, 6.2)
# =============================================================================

def nested_selection(data: dict[str, dict]) -> dict:
    chosen = {}
    parts = []

    for k in range(N_FOLDS):
        scores = {cid: entry["v"][k] for cid, entry in data.items()}
        winner = argmin_with_tiebreak(scores, data)
        chosen[k] = winner
        oof = data[winner]["oof"]
        parts.append(oof[oof["cv_fold"] == k])

    combined = pd.concat(parts).sort_values("filename").reset_index(drop=True)
    fold_errors = [
        float(data[chosen[k]]["oof"].query("cv_fold == @k")["absolute_error_m"].mean())
        for k in range(N_FOLDS)
    ]
    interval = cluster_bootstrap_mean(
        combined["absolute_error_m"].to_numpy(),
        combined["group_id"].to_numpy(),
    )

    return {
        "chosen_per_fold": chosen,
        "fold_test_mae_m": fold_errors,
        "selection_error_m": float(np.mean(fold_errors)),
        "pooled_mae_m": interval.estimate,
        "ci95_lower_m": interval.lower,
        "ci95_upper_m": interval.upper,
        "distinct_choices": len(set(chosen.values())),
    }


def synthetic_winner(data: dict[str, dict]) -> str:
    scores = {cid: float(np.mean(list(entry["v"].values()))) for cid, entry in data.items()}
    return argmin_with_tiebreak(scores, data)


# =============================================================================
# Families (Section 6.3)
# =============================================================================

def _pair(data, family, reference, compared, note=""):
    row = {
        "family": family,
        "kind": "pair",
        "reference": reference,
        "compared": compared,
        "note": note,
    }
    row.update(compare(data[reference]["oof"], data[compared]["oof"]))
    return row


def family_k(data, winner):
    rows = []
    not_applicable = []
    for reference, compared in (
        ("B-VGG16", winner),
        ("B-R50v2", winner),
        ("B-VGG16", "B-R50v2"),
    ):
        if reference == compared:
            not_applicable.append({"reference": reference, "compared": compared})
            continue
        rows.append(_pair(data, "F-K", reference, compared))
    return apply_holm(rows), not_applicable


def family_set(data, winner):
    rows = [
        _pair(data, "F-Set", winner, cid)
        for cid in data
        if cid != winner
    ]
    return apply_holm(rows)


def family_a(data):
    return apply_holm([
        _pair(data, "F-A", "B-VGG16", "B-VGG16G", "başlık"),
        _pair(data, "F-A", "B-R50v1", "B-R50v2", "ağırlık tarifi"),
    ])


def family_b(data):
    pairs = list(zip(VGG_DEPTH, VGG_DEPTH[1:])) + list(zip(RESNET_DEPTH, RESNET_DEPTH[1:]))
    return apply_holm([_pair(data, "F-B", a, b) for a, b in pairs])


def family_t(data):
    rows = []
    for name, ids in (("VGG", VGG_DEPTH), ("ResNet", RESNET_DEPTH)):
        matrix = np.column_stack([group_mae(data[c]["oof"]).to_numpy() for c in ids])
        result = two_sided_page(matrix)
        rows.append({
            "family": "F-T",
            "kind": "trend",
            "reference": name,
            "compared": " < ".join(ids),
            "note": "",
            "group_mae_medians_m": [float(np.median(matrix[:, i])) for i in range(len(ids))],
            **result,
        })
    rows = apply_holm(rows)
    for row in rows:
        row["label"] = (
            f"Monoton eğilim ({row['direction']})" if row["holm_p"] < ALPHA else "Eğilim yok"
        )
    return rows


def family_c(data):
    rows = []
    for base in (c.candidate_id for c in ALL_CANDIDATES if c.round == 1):
        for mechanism in MECHANISMS:
            rows.append(_pair(data, "F-C", base, f"{base}+{mechanism}@L"))
    return apply_holm(rows)


def family_p(data):
    rows = [_pair(data, "F-P", "B-VGG16", f"P{i}") for i in (1, 2, 3, 4)]
    rows += [_pair(data, "F-P", "B-R50v1", f"P{i}") for i in (5, 6, 7)]
    return apply_holm(rows)


def difference_in_differences(data) -> dict:
    """H3: Delta = (VGG16G - VGG16G+CA) - (VGG16 - VGG16+CA)."""

    oof = {c: data[c]["oof"] for c in ("B-VGG16G", "B-VGG16G+CA@L", "B-VGG16", "B-VGG16+CA@L")}

    image_delta = (
        (oof["B-VGG16G"]["absolute_error_m"] - oof["B-VGG16G+CA@L"]["absolute_error_m"])
        - (oof["B-VGG16"]["absolute_error_m"] - oof["B-VGG16+CA@L"]["absolute_error_m"])
    ).to_numpy()
    groups = oof["B-VGG16"]["group_id"].to_numpy()

    group_delta = (
        pd.Series(image_delta).groupby(groups).mean().sort_index().to_numpy()
    )
    if np.allclose(group_delta, 0.0):
        p = 1.0
    else:
        p = float(wilcoxon(group_delta, zero_method="wilcox", alternative="two-sided").pvalue)

    interval = cluster_bootstrap_mean(image_delta, groups)

    return {
        "family": "F-H",
        "kind": "did",
        "reference": "H3",
        "compared": "Δ_g (fark-içinde-fark)",
        "note": "",
        "difference_m": interval.estimate,
        "ci95_lower_m": interval.lower,
        "ci95_upper_m": interval.upper,
        "median_group_difference_m": float(np.median(group_delta)),
        "p_value": p,
        "n_groups": int(len(group_delta)),
    }


def family_h(data):
    rows = [
        _pair(data, "F-H", "B-VGG16+SE@L", "B-VGG16+CA@L", "H2a"),
        _pair(data, "F-H", "B-VGG16+CA@L", "P3", "yerleşim"),
        difference_in_differences(data),
    ]
    rows = apply_holm(rows)
    did = rows[2]
    supported = (
        did["median_group_difference_m"] > 0
        and did["holm_p"] < ALPHA
        and did["ci95_lower_m"] > 0
    )
    did["label"] = "Desteklendi" if supported else "Desteklenmedi"
    return rows


def find_row(rows, reference, compared):
    for row in rows:
        if row["reference"] == reference and row["compared"] == compared:
            return row
    return None


def hypotheses(families: dict, winner: str) -> list[dict]:
    def status(row, wanted):
        if row is None:
            return "Uygulanamaz", None
        return ("Desteklendi" if row["label"] == wanted else "Desteklenmedi"), row["label"]

    h0a = find_row(families["F-A"], "B-VGG16", "B-VGG16G")
    h0b = find_row(families["F-A"], "B-R50v1", "B-R50v2")
    h2a = find_row(families["F-H"], "B-VGG16+SE@L", "B-VGG16+CA@L")
    h3 = families["F-H"][2]
    fk = find_row(families["F-K"], "B-VGG16", winner)

    rows = []
    for code, row, wanted in (
        ("H0a", h0a, LABEL_WORSENING),
        ("H0b", h0b, LABEL_WORSENING),
        ("H2a", h2a, LABEL_IMPROVEMENT),
    ):
        result, label = status(row, wanted)
        rows.append({"hypothesis": code, "result": result, "label": label})

    rows.append({"hypothesis": "H3", "result": h3["label"], "label": None})

    result, label = status(fk, LABEL_IMPROVEMENT)
    rows.append({
        "hypothesis": "Kazanan resmî VGG16'dan anlamlı iyi",
        "result": result if fk is not None else "Uygulanamaz (W = B-VGG16)",
        "label": label,
    })

    helped = [
        row["compared"]
        for row in families["F-C"] + families["F-P"]
        if row["label"] == LABEL_IMPROVEMENT
    ]
    rows.append({
        "hypothesis": "Attention katkısı (F-C, F-P)",
        "result": ", ".join(helped) if helped else "Hiçbir karşılaştırmada anlamlı iyileşme yok",
        "label": None,
    })
    return rows


def run_analysis(data: dict[str, dict]) -> dict:
    winner = synthetic_winner(data)
    family_k_rows, family_k_skipped = family_k(data, winner)
    families = {
        "F-K": family_k_rows,
        "F-Set": family_set(data, winner),
        "F-A": family_a(data),
        "F-B": family_b(data),
        "F-T": family_t(data),
        "F-C": family_c(data),
        "F-P": family_p(data),
        "F-H": family_h(data),
    }
    best_set = [winner] + [
        row["compared"] for row in families["F-Set"] if row["label"] != LABEL_WORSENING
    ]

    return {
        "seeds": None,
        "nested_selection": nested_selection(data),
        "winner": winner,
        "best_set": best_set,
        "families": families,
        "family_k_not_applicable": family_k_skipped,
        "hypotheses": hypotheses(families, winner),
    }


# =============================================================================
# Reporting
# =============================================================================

def _m(value: float) -> str:
    """Metres on the 2% scale and the MOR scale."""
    return f"{value:.2f} / {value * MOR_FACTOR:.2f}"


def _ci_m(lower: float, upper: float) -> str:
    return (
        f"[{lower:.2f}, {upper:.2f}] / "
        f"[{lower * MOR_FACTOR:.2f}, {upper * MOR_FACTOR:.2f}]"
    )


def _p(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def _name(cid: str, flagged: set[str]) -> str:
    return f"{cid} ⚠" if cid in flagged else cid


def _pair_table(rows: list[dict], flagged: set[str]) -> list[str]:
    lines = [
        "| Referans | Karşılaştırılan | MAE ref. | MAE karş. | Fark | %95 GA | Holm p "
        "| Kat (karş./ref. iyi) | Etiket |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for row in rows:
        if row["kind"] != "pair":
            continue
        note = f" ({row['note']})" if row["note"] else ""
        lines.append(
            f"| {_name(row['reference'], flagged)} | {_name(row['compared'], flagged)}{note} "
            f"| {_m(row['reference_mae_m'])} | {_m(row['compared_mae_m'])} "
            f"| {_m(row['difference_m'])} | {_ci_m(row['ci95_lower_m'], row['ci95_upper_m'])} "
            f"| {_p(row['holm_p'])} "
            f"| {row['folds_compared_better']}/{row['folds_reference_better']} "
            f"| {row['label']} |"
        )
    return lines


def write_markdown(
    results: dict,
    table: pd.DataFrame,
    per_level: pd.DataFrame,
    path: Path,
) -> None:
    flagged = set(table.loc[table["not_converged_runs"] > 0, "candidate_id"])
    nested = results["nested_selection"]
    winner = results["winner"]
    families = results["families"]
    params = table.set_index("candidate_id")
    seeds = results["seeds"]

    lines = [
        "# Genişletilmiş Çalışma — Sentetik CV Analizi",
        "",
        "Bu rapor `src/evaluation/cv_analysis.py` tarafından otomatik üretilir "
        "(`docs/EXTENDED_STUDY_PROTOCOL.md`, Bölüm 6; uygulama ayrıntıları Bölüm 13).",
        "",
        f"- Aday: {len(table)}, dış kat: {N_FOLDS}, seed: {', '.join(map(str, seeds))}, "
        f"koşu: {int(table['runs'].sum())}.",
        f"- Tüm metre değerleri **%2 ölçeği / MOR ölçeği** (MOR = {MOR_FACTOR} × V%2) "
        "olarak verilir. Kararlar %2 ölçeğinde verilir.",
        f"- Karşılaştırmalar: 70 sahne grubu üzerinde iki yönlü Wilcoxon, aile içi Holm "
        f"(α = {ALPHA}), grup-bootstrap %95 GA ({N_BOOTSTRAP} yeniden örnekleme, "
        f"seed {BOOTSTRAP_SEED}). Fark = MAE(karşılaştırılan) − MAE(referans); negatif fark "
        "karşılaştırılanın daha iyi olduğunu gösterir.",
        "- ⚠: adayın en az bir koşusu 200 epoch'a erken durmadan ulaştı "
        "(yakınsama uyarısı, bu raporun 13. bölümü).",
        "",
        "## 1. Birincil sonuç: iç içe seçim hatası (Bölüm 6.1)",
        "",
        f"**E_seçim = {_m(nested['selection_error_m'])} m**, grup-bootstrap %95 GA "
        f"{_ci_m(nested['ci95_lower_m'], nested['ci95_upper_m'])} m.",
        "",
        "Bu değer, 47 aday arasından iç doğrulama MAE'siyle seçim yapma yönteminin "
        "yeni sahnelerdeki yansız hata tahminidir.",
        "",
        "| Dış kat | Seçilen aday | Dış test MAE |",
        "|---:|---|---:|",
    ]
    for k in range(N_FOLDS):
        lines.append(
            f"| {k} | {_name(nested['chosen_per_fold'][k], flagged)} "
            f"| {_m(nested['fold_test_mae_m'][k])} |"
        )
    lines += [
        "",
        f"Seçim kararlılığı: 6 katta {nested['distinct_choices']} farklı aday seçildi.",
        "",
        "## 2. Sentetik kazanan ve en iyiler kümesi (Bölüm 6.2)",
        "",
        f"**W = {_name(winner, flagged)}** (ortalama iç doğrulama MAE "
        f"{_m(params.loc[winner, 'mean_validation_mae_m'])} m; CV dışı test MAE "
        f"{_m(params.loc[winner, 'oof_mae_m'])} m). W'nin CV dışı MAE'si seçimle aynı "
        "katları paylaştığı için iyimser olabilir; yansız tahmin 1. bölümdedir.",
        "",
        f"**En iyiler kümesi** ({len(results['best_set'])} aday; W'den "
        f"\"{LABEL_WORSENING}\" etiketi almayanlar): "
        + ", ".join(_name(c, flagged) for c in results["best_set"]) + ".",
        "",
        "| Aday | CV dışı MAE | Toplam parametre | Eğitilebilir parametre |",
        "|---|---:|---:|---:|",
    ]
    for cid in sorted(results["best_set"], key=lambda c: params.loc[c, "total_parameters"]):
        lines.append(
            f"| {_name(cid, flagged)} | {_m(params.loc[cid, 'oof_mae_m'])} "
            f"| {params.loc[cid, 'total_parameters']:,} "
            f"| {params.loc[cid, 'trainable_parameters']:,} |"
        )

    lines += ["", "## 3. Onaylayıcı aile F-K", ""]
    lines += _pair_table(families["F-K"], flagged)
    for skipped in results["family_k_not_applicable"]:
        lines += [
            "",
            f"- {skipped['reference']} → {skipped['compared']}: W referansla aynı olduğu "
            "için karşılaştırma tanımsızdır; aileden çıkarıldı ve Holm aile boyutu buna "
            "göre küçüldü.",
        ]

    lines += [
        "",
        "## 4. Tüm adaylar",
        "",
        "Ortalama iç doğrulama MAE'sine (seçim ölçütü) göre sıralı.",
        "",
        "| # | Aday | Tur | Ort. iç doğrulama MAE | CV dışı MAE | RMSE | R² "
        "| Ort. işaretli hata | Kat MAE SS | Eğitilebilir param. | Medyan en iyi epoch "
        "| Yakınsamayan koşu | Medyan γ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, row in table.iterrows():
        gamma = row["median_final_gamma"]
        gamma = "—" if gamma is None or pd.isna(gamma) else f"{gamma:.3f}"
        lines.append(
            f"| {i + 1} | {_name(row['candidate_id'], flagged)} | {row['round']} "
            f"| {_m(row['mean_validation_mae_m'])} | {_m(row['oof_mae_m'])} "
            f"| {_m(row['oof_rmse_m'])} | {row['oof_r2']:.3f} "
            f"| {_m(row['mean_signed_error_m'])} | {_m(row['fold_mae_sd_m'])} "
            f"| {row['trainable_parameters']:,} | {row['median_best_epoch']:.0f} "
            f"| {row['not_converged_runs']}/{row['runs']} | {gamma} |"
        )

    for key, title in (
        ("F-Set", "## 5. En iyiler kümesi ailesi F-Set (W → diğer adaylar)"),
        ("F-A", "## 6. F-A — başlık ve ağırlık tarifi (RQ0)"),
        ("F-B", "## 7. F-B — bitişik derinlik (RQ1)"),
    ):
        lines += ["", title, ""]
        lines += _pair_table(families[key], flagged)

    lines += [
        "",
        "## 8. F-T — derinlik eğilimi (Page testi, iki yönlü)",
        "",
        "| Aile | Sıra | Grup MAE medyanları (%2) | Holm p | Sonuç |",
        "|---|---|---|---:|---|",
    ]
    for row in families["F-T"]:
        medians = ", ".join(f"{m:.2f}" for m in row["group_mae_medians_m"])
        lines.append(
            f"| {row['reference']} | {row['compared']} | {medians} "
            f"| {_p(row['holm_p'])} | {row['label']} |"
        )

    for key, title in (
        ("F-C", "## 9. F-C — geç attention (RQ2/RQ3)"),
        ("F-P", "## 10. F-P — yerleşim (RQ2)"),
    ):
        lines += ["", title, ""]
        lines += _pair_table(families[key], flagged)

    did = families["F-H"][2]
    lines += ["", "## 11. F-H — hipotez karşılaştırmaları", ""]
    lines += _pair_table(families["F-H"], flagged)
    lines += [
        "",
        f"- H3, fark-içinde-fark Δ_g: ortalama {_m(did['difference_m'])} m, %95 GA "
        f"{_ci_m(did['ci95_lower_m'], did['ci95_upper_m'])} m, grup medyanı "
        f"{_m(did['median_group_difference_m'])} m, Holm p = {_p(did['holm_p'])} "
        f"→ **{did['label']}**.",
        "",
        "## 12. Hipotezler (Bölüm 6.5)",
        "",
        "| Hipotez | Sonuç | Karşılaştırma etiketi |",
        "|---|---|---|",
    ]
    for row in results["hypotheses"]:
        lines.append(f"| {row['hypothesis']} | {row['result']} | {row['label'] or '—'} |")

    lines += [
        "",
        "## 13. Yakınsama uyarıları",
        "",
        f"Toplam {int(table['not_converged_runs'].sum())} / {int(table['runs'].sum())} koşu, "
        f"{MAX_EPOCHS} epoch'luk bütçede erken durmadan bitti "
        "(`converged_within_budget: false`). Protokol gereği bütçe artırılmadı; bu "
        "adayların sonuçları bütçeye duyarlı olabilir.",
        "",
        "| Aday | Yakınsamayan koşu | Medyan en iyi epoch |",
        "|---|---:|---:|",
    ]
    flagged_rows = table[table["not_converged_runs"] > 0].sort_values(
        ["not_converged_runs", "candidate_id"], ascending=[False, True]
    )
    for _, row in flagged_rows.iterrows():
        lines.append(
            f"| {row['candidate_id']} | {row['not_converged_runs']}/{row['runs']} "
            f"| {row['median_best_epoch']:.0f} |"
        )

    key_models = list(dict.fromkeys([winner, "B-VGG16", "B-R50v2"]))
    level = per_level[per_level["candidate_id"].isin(key_models)].pivot(
        index="ground_truth_m", columns="candidate_id", values="mae_m"
    )[key_models]
    lines += [
        "",
        "## 14. İkincil göstergeler (karar üretmez)",
        "",
        "Düzey bazında CV dışı MAE (tüm adaylar: `results/cv/analysis/per_level.csv`):",
        "",
        "| Gerçek görüş (m) | " + " | ".join(key_models) + " |",
        "|---:|" + "---:|" * len(key_models),
    ]
    for gt, values in level.iterrows():
        lines.append(f"| {gt:g} | " + " | ".join(_m(v) for v in values) + " |")

    lines += [
        "",
        "Nadeau–Bengio düzeltilmiş t-testi (6 katın MAE farkları, düzeltme 1/6 + 112/448; "
        "Holm'a girmez):",
        "",
        "| Aile | Referans | Karşılaştırılan | p |",
        "|---|---|---|---:|",
    ]
    for key in ("F-K", "F-A"):
        for row in families[key]:
            lines.append(
                f"| {key} | {row['reference']} | {row['compared']} "
                f"| {_p(row['nadeau_bengio_p'])} |"
            )
    lines += [
        "",
        "Tüm karşılaştırmaların Nadeau–Bengio p değerleri: "
        "`results/cv/analysis/comparisons.csv`.",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended study CV analysis (Section 6).")
    parser.add_argument("--primary-dir", type=Path, default=PRIMARY_DIR)
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    seeds = detect_seeds(args.primary_dir)
    data = load_all(args.primary_dir, seeds=seeds)

    results = run_analysis(data)
    results["seeds"] = list(seeds)
    table = candidate_table(data)
    per_level = per_level_table(data)

    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.analysis_dir / "candidates.csv", index=False)
    per_level.to_csv(args.analysis_dir / "per_level.csv", index=False)
    comparisons = [row for rows in results["families"].values() for row in rows]
    pd.DataFrame(comparisons).to_csv(args.analysis_dir / "comparisons.csv", index=False)
    (args.analysis_dir / "cv_analysis.json").write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_markdown(results, table, per_level, args.report)
    print(f"Report: {args.report}")
    print(f"Tables: {args.analysis_dir}")


if __name__ == "__main__":
    main()
