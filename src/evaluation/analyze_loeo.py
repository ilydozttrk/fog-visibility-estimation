"""
analyze_loeo.py

Extended study: descriptive summary of the leave-one-environment-out
sensitivity CV (docs/EXTENDED_STUDY_PROTOCOL.md, Section 3.4). The
summary rule was fixed in Section 13 (row of 30.11.2026) before this
script was written and run.

Definitions
-----------
v(c, e)  mean inner-validation MAE of configuration c when environment
         e is held out (mean of best_validation_mae_m over the seeds)
t(c, e)  MAE on the test images of environment e of the seed-averaged
         predictions
t_bar(c) macro mean over the 4 environments (primary LOEO summary)

Reported (rule items 2-5)
-------------------------
- t(c, e), t_bar(c), pooled MAE over all 672 images, worst environment
- 95% CI: group bootstrap stratified by environment (groups are
  resampled within their environment; 10 000 resamples, seed 42),
  for t_bar(c) and for the pooled MAE
- LOEO selection error: c*_e = argmin_c v(c, e) (ties: fewer
  parameters), E = mean_e t(c*_e, e), with the same CI
- environment-shift cost: t_bar(c) - primary CV out-of-fold MAE;
  Spearman correlation of the two rankings; rank of W
- environment x visibility level MAE for W and B-VGG16; runs that did
  not converge within the budget

No hypothesis tests, no Holm correction, no significance labels. LOEO
does not change W, the finalists, the paper model or the locked test.

Usage
-----
python -m src.evaluation.analyze_loeo

Outputs
-------
results/cv/loeo/analysis/loeo_analysis.json
results/cv/loeo/analysis/configurations.csv
results/cv/loeo/analysis/environment_level.csv
docs/reports/cv_loeo.md

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.evaluation.cv_analysis import (
    PRIMARY_DIR,
    PROTOCOL_SEEDS,
    _ci_m,
    _m,
    argmin_with_tiebreak,
    load_candidate,
)
from src.evaluation.statistical_analysis import BOOTSTRAP_SEED, N_BOOTSTRAP
from src.models.cv_candidates import ROUND1


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOEO_DIR = PROJECT_ROOT / "results" / "cv" / "loeo"
OUTPUT_DIR = LOEO_DIR / "analysis"
ANALYSIS_JSON = PROJECT_ROOT / "results" / "cv" / "analysis" / "cv_analysis.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "cv_loeo.md"

ENVIRONMENTS = ("frida_urban", "frida2_highway", "frida2_rural", "frida2_urban")
MAX_EPOCHS = 200
PATIENCE = 20
LEVEL_TABLE_CONFIGS = ("W", "B-VGG16")

KEYS = ["filename", "scene_key", "group_id", "environment", "ground_truth_m"]


# =============================================================================
# Loading
# =============================================================================

def scope(analysis_path: Path = ANALYSIS_JSON) -> tuple[list[str], str]:
    """Round 1 backbones and the synthetic winner W (Section 3.4)."""

    winner = json.loads(analysis_path.read_text(encoding="utf-8"))["winner"]
    ids = [c.candidate_id for c in ROUND1]
    if winner not in ids:
        ids.append(winner)
    return ids, winner


def load_configuration(
    config_dir: Path,
    seeds: tuple[int, ...] = PROTOCOL_SEEDS,
) -> dict:
    """
    Read the 4 x len(seeds) LOEO runs of one configuration.

    Returns v (environment -> mean inner-validation MAE), the
    seed-averaged predictions of all test images, and the summaries.
    """

    summaries = []
    validation = {}
    parts = []

    for environment in ENVIRONMENTS:
        frames = []
        values = []

        for seed in seeds:
            run_dir = config_dir / f"env_{environment}" / f"seed_{seed}"
            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Missing run: {run_dir}")

            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if summary.get("dry_run"):
                raise ValueError(f"Dry-run output in LOEO results: {run_dir}")
            if summary.get("cv") != "loeo" or summary.get("test_environment") != environment:
                raise ValueError(f"Not a LOEO run for {environment}: {run_dir}")
            if summary["max_epochs"] != MAX_EPOCHS or summary["patience"] != PATIENCE:
                raise ValueError(f"Non-protocol budget: {run_dir}")

            summaries.append(summary)
            values.append(summary["best_validation_mae_m"])

            predictions = pd.read_csv(run_dir / "test_predictions.csv")
            frames.append(predictions)

        validation[environment] = float(np.mean(values))

        stacked = pd.concat(frames, ignore_index=True)
        averaged = stacked.groupby(KEYS, as_index=False, sort=False)["prediction_m"].mean()

        if len(averaged) * len(seeds) != len(stacked):
            raise ValueError(f"Seeds disagree on test images: {config_dir}, {environment}")
        if set(averaged["environment"]) != {environment}:
            raise ValueError(f"Test images outside {environment}: {config_dir}")

        parts.append(averaged)

    predictions = pd.concat(parts, ignore_index=True)
    predictions["error_m"] = predictions["prediction_m"] - predictions["ground_truth_m"]
    predictions["absolute_error_m"] = predictions["error_m"].abs()

    if predictions["filename"].duplicated().any():
        raise ValueError(f"Image tested in more than one environment: {config_dir}")

    predictions = predictions.sort_values("filename").reset_index(drop=True)
    return {"v": validation, "predictions": predictions, "summaries": summaries}


def load_all(
    root: Path = LOEO_DIR,
    config_ids: list[str] | None = None,
    seeds: tuple[int, ...] = PROTOCOL_SEEDS,
) -> dict[str, dict]:
    data = {cid: load_configuration(root / cid, seeds) for cid in config_ids}

    reference = data[config_ids[0]]["predictions"]["filename"].tolist()
    for cid, entry in data.items():
        if entry["predictions"]["filename"].tolist() != reference:
            raise ValueError(f"{cid} does not cover the same images.")

    return data


# =============================================================================
# Quantities
# =============================================================================

def environment_mae(predictions: pd.DataFrame) -> dict[str, float]:
    means = predictions.groupby("environment")["absolute_error_m"].mean()
    return {e: float(means[e]) for e in ENVIRONMENTS if e in means.index}


def macro_mae(predictions: pd.DataFrame) -> float:
    return float(np.mean(list(environment_mae(predictions).values())))


def stratified_group_bootstrap(
    predictions: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """
    95% percentile CIs of the macro MAE and the pooled MAE.

    Within every environment, its scene groups are resampled with
    replacement (groups never span environments), so each bootstrap
    sample keeps all 4 environments.
    """

    environments = [e for e in ENVIRONMENTS if e in set(predictions["environment"])]
    strata = []

    for environment in environments:
        part = predictions[predictions["environment"] == environment]
        sums = part.groupby("group_id")["absolute_error_m"].sum().to_numpy()
        counts = part.groupby("group_id")["absolute_error_m"].size().to_numpy().astype(float)
        if len(sums) < 2:
            raise ValueError(f"At least two groups are required in {environment}.")
        strata.append((sums, counts))

    rng = np.random.default_rng(seed)
    macro = np.empty(n_bootstrap)
    pooled = np.empty(n_bootstrap)

    for b in range(n_bootstrap):
        total_sum = 0.0
        total_count = 0.0
        env_means = []
        for sums, counts in strata:
            draw = rng.integers(0, len(sums), size=len(sums))
            s, n = sums[draw].sum(), counts[draw].sum()
            env_means.append(s / n)
            total_sum += s
            total_count += n
        macro[b] = np.mean(env_means)
        pooled[b] = total_sum / total_count

    def interval(estimate, samples):
        lower, upper = np.percentile(samples, [2.5, 97.5])
        return {"estimate": float(estimate), "ci95_lower": float(lower), "ci95_upper": float(upper)}

    return {
        "macro_mae_m": interval(macro_mae(predictions), macro),
        "pooled_mae_m": interval(predictions["absolute_error_m"].mean(), pooled),
    }


def configuration_table(
    data: dict[str, dict],
    primary_oof_mae: dict[str, float],
) -> pd.DataFrame:
    rows = []

    for cid, entry in data.items():
        predictions = entry["predictions"]
        per_env = environment_mae(predictions)
        worst = max(per_env, key=per_env.get)
        ci = stratified_group_bootstrap(predictions)
        summaries = entry["summaries"]
        t_bar = ci["macro_mae_m"]["estimate"]

        row = {
            "configuration": cid,
            **{f"t_{e}_m": per_env[e] for e in ENVIRONMENTS},
            "t_bar_m": t_bar,
            "t_bar_ci95_lower_m": ci["macro_mae_m"]["ci95_lower"],
            "t_bar_ci95_upper_m": ci["macro_mae_m"]["ci95_upper"],
            "pooled_mae_m": ci["pooled_mae_m"]["estimate"],
            "pooled_ci95_lower_m": ci["pooled_mae_m"]["ci95_lower"],
            "pooled_ci95_upper_m": ci["pooled_mae_m"]["ci95_upper"],
            "worst_environment": worst,
            "worst_environment_mae_m": per_env[worst],
            "mean_validation_mae_m": float(np.mean(list(entry["v"].values()))),
            "primary_oof_mae_m": primary_oof_mae.get(cid),
            "environment_shift_cost_m": (
                t_bar - primary_oof_mae[cid] if cid in primary_oof_mae else None
            ),
            "not_converged_runs": sum(not s["converged_within_budget"] for s in summaries),
            "runs": len(summaries),
            "total_parameters": summaries[0]["parameters"]["total"],
        }
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(["t_bar_m", "configuration"]).reset_index(drop=True)
    table.insert(1, "loeo_rank", np.arange(1, len(table) + 1))
    return table


def loeo_selection(data: dict[str, dict]) -> dict:
    """Section 6.1 analogue: choose by v(c, e), evaluate on environment e."""

    chosen = {}
    parts = []

    for environment in ENVIRONMENTS:
        scores = {cid: entry["v"][environment] for cid, entry in data.items()}
        winner = argmin_with_tiebreak(scores, data)
        chosen[environment] = winner
        predictions = data[winner]["predictions"]
        parts.append(predictions[predictions["environment"] == environment])

    combined = pd.concat(parts, ignore_index=True).sort_values("filename").reset_index(drop=True)
    per_env = environment_mae(combined)
    ci = stratified_group_bootstrap(combined)

    return {
        "chosen_per_environment": chosen,
        "environment_test_mae_m": per_env,
        "selection_error_m": ci["macro_mae_m"]["estimate"],
        "ci95_lower_m": ci["macro_mae_m"]["ci95_lower"],
        "ci95_upper_m": ci["macro_mae_m"]["ci95_upper"],
        "pooled_mae_m": ci["pooled_mae_m"]["estimate"],
        "distinct_choices": len(set(chosen.values())),
    }


def ranking_agreement(table: pd.DataFrame) -> dict:
    complete = table.dropna(subset=["primary_oof_mae_m"])
    rho, p = spearmanr(complete["primary_oof_mae_m"], complete["t_bar_m"])
    return {"spearman_rho": float(rho), "n_configurations": int(len(complete)), "p_value_descriptive": float(p)}


def environment_level_table(data: dict[str, dict], config_ids: list[str]) -> pd.DataFrame:
    rows = []
    for cid in config_ids:
        predictions = data[cid]["predictions"]
        means = predictions.groupby(["environment", "ground_truth_m"])["absolute_error_m"].agg(["mean", "size"])
        for (environment, level), values in means.iterrows():
            rows.append({
                "configuration": cid,
                "environment": environment,
                "ground_truth_m": level,
                "mae_m": float(values["mean"]),
                "images": int(values["size"]),
            })
    return pd.DataFrame(rows)


def primary_oof(config_ids: list[str], root: Path = PRIMARY_DIR) -> dict[str, float]:
    """Seed-averaged out-of-fold MAE of the primary CV (Section 6)."""

    result = {}
    for cid in config_ids:
        if (root / cid).exists():
            result[cid] = float(load_candidate(root / cid, PROTOCOL_SEEDS)["oof"]["absolute_error_m"].mean())
    return result


def run_analysis(data: dict[str, dict], winner: str, primary_oof_mae: dict[str, float]) -> dict:
    table = configuration_table(data, primary_oof_mae)
    level_ids = [winner if c == "W" else c for c in LEVEL_TABLE_CONFIGS]
    level_ids = list(dict.fromkeys(c for c in level_ids if c in data))

    return {
        "winner": winner,
        "configurations": table,
        "selection": loeo_selection(data),
        "ranking": ranking_agreement(table),
        "winner_loeo_rank": int(table.loc[table["configuration"] == winner, "loeo_rank"].iloc[0]),
        "environment_level": environment_level_table(data, level_ids),
        "test_images": {e: int((data[winner]["predictions"]["environment"] == e).sum()) for e in ENVIRONMENTS},
        "test_groups": {
            e: int(data[winner]["predictions"].query("environment == @e")["group_id"].nunique())
            for e in ENVIRONMENTS
        },
    }


# =============================================================================
# Report
# =============================================================================

def write_markdown(results: dict, path: Path) -> None:
    table = results["configurations"]
    selection = results["selection"]
    ranking = results["ranking"]
    winner = results["winner"]
    short = {e: e.replace("frida2_", "F2-").replace("frida_", "F1-") for e in ENVIRONMENTS}

    lines = [
        "# Ortam-dışarıda-bırakma (LOEO) duyarlılık CV'si",
        "",
        f"Üretim: {datetime.now().strftime('%Y-%m-%d %H:%M')} — `python -m src.evaluation.analyze_loeo`",
        "",
        "Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 3.4; özet kuralı §13, 30.11.2026 satırı "
        "(betik yazılmadan önce commit edildi, 818e7db). **Betimleyicidir, karar üretmez:** W, finalistler, "
        "makale modeli (P7) ve kilitli test raporu değişmez. Hipotez testi ve anlamlılık etiketi yoktur.",
        "",
        "Değerler metre cinsindendir; `a / b` biçiminde a = %2 kontrast ölçeği, b = MOR ölçeği (× 0.7658).",
        "",
        "## Veri",
        "",
        "| Test ortamı | Test görüntüsü | Test grubu |",
        "|---|---:|---:|",
    ]
    for e in ENVIRONMENTS:
        lines.append(f"| {e} | {results['test_images'][e]} | {results['test_groups'][e]} |")
    lines += [
        "",
        "GA'lar her ortamın grupları kendi içinde yeniden örneklenerek hesaplanır. Grup sayısı az olan "
        "ortamlarda (özellikle frida2_highway) GA kaba bir belirsizlik göstergesidir.",
        "",
        "## 1. Yapılandırma başına LOEO test MAE'si",
        "",
        "Sıra $\\bar t(c)$'ye (4 ortamın makro ortalaması) göredir. Her hücre 3 seed tahmin ortalamasının MAE'sidir.",
        "",
        "| Sıra | Yapılandırma | " + " | ".join(short[e] for e in ENVIRONMENTS)
        + " | $\\bar t(c)$ | %95 GA | Birleştirilmiş MAE | En kötü ortam |",
        "|---:|---|" + "---:|" * len(ENVIRONMENTS) + "---:|---|---:|---|",
    ]
    for _, row in table.iterrows():
        name = f"**{row['configuration']}** (W)" if row["configuration"] == winner else row["configuration"]
        cells = " | ".join(f"{row[f't_{e}_m']:.2f}" for e in ENVIRONMENTS)
        lines.append(
            f"| {row['loeo_rank']} | {name} | {cells} | {_m(row['t_bar_m'])} | "
            f"{_ci_m(row['t_bar_ci95_lower_m'], row['t_bar_ci95_upper_m'])} | "
            f"{row['pooled_mae_m']:.2f} | {short[row['worst_environment']]} |"
        )

    lines += [
        "",
        "## 2. LOEO seçim hatası (Bölüm 6.1'in karşılığı)",
        "",
        "Her test ortamı için yapılandırma yalnızca iç doğrulama MAE'siyle $v(c,e)$ seçildi; test ortamı seçimde görülmedi.",
        "",
        "| Test ortamı | Seçilen | Test MAE |",
        "|---|---|---:|",
    ]
    for e in ENVIRONMENTS:
        lines.append(f"| {e} | {selection['chosen_per_environment'][e]} | {selection['environment_test_mae_m'][e]:.2f} |")
    lines += [
        "",
        f"$E^{{\\text{{LOEO}}}}_{{\\text{{seçim}}}}$ = **{_m(selection['selection_error_m'])} m**, "
        f"%95 GA {_ci_m(selection['ci95_lower_m'], selection['ci95_upper_m'])}; "
        f"birleştirilmiş MAE {selection['pooled_mae_m']:.2f} m; farklı seçim sayısı {selection['distinct_choices']}.",
        "",
        "## 3. Birincil CV ile karşılaştırma",
        "",
        "Ortam kayması bedeli = $\\bar t(c)$ − birincil CV dışı test MAE'si (Bölüm 6, aynı yapılandırma).",
        "",
        "| Yapılandırma | Birincil CV MAE | LOEO $\\bar t(c)$ | Ortam kayması bedeli |",
        "|---|---:|---:|---:|",
    ]
    for _, row in table.sort_values("primary_oof_mae_m").iterrows():
        if pd.isna(row["primary_oof_mae_m"]):
            continue
        lines.append(
            f"| {row['configuration']} | {row['primary_oof_mae_m']:.2f} | {row['t_bar_m']:.2f} | "
            f"{row['environment_shift_cost_m']:+.2f} |"
        )
    lines += [
        "",
        f"Sıralama uyumu (Spearman, {ranking['n_configurations']} yapılandırma): ρ = {ranking['spearman_rho']:.3f} "
        f"(p = {ranking['p_value_descriptive']:.3f}, yalnızca betimleyici). "
        f"W ({winner}) LOEO'da {len(table)} yapılandırma içinde {results['winner_loeo_rank']}. sırada.",
        "",
        "## 4. Ortam × görüş düzeyi MAE'si",
        "",
    ]
    levels = results["environment_level"]
    for cid in levels["configuration"].unique():
        part = levels[levels["configuration"] == cid].pivot(index="ground_truth_m", columns="environment", values="mae_m")
        title = f"{cid} (W)" if cid == winner else cid
        lines += [f"**{title}**", "", "| Görüş (m) | " + " | ".join(short[e] for e in ENVIRONMENTS) + " |",
                  "|---:|" + "---:|" * len(ENVIRONMENTS)]
        for level, row in part.iterrows():
            cells = " | ".join("—" if pd.isna(row.get(e)) else f"{row[e]:.2f}" for e in ENVIRONMENTS)
            lines.append(f"| {level:.0f} | {cells} |")
        lines.append("")

    lines += [
        "## 5. Yakınsama",
        "",
        "| Yapılandırma | Bütçe içinde yakınsamayan koşu |",
        "|---|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(f"| {row['configuration']} | {row['not_converged_runs']} / {row['runs']} |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _jsonable(value):
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    config_ids, winner = scope()
    data = load_all(LOEO_DIR, config_ids)
    results = run_analysis(data, winner, primary_oof(config_ids))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results["configurations"].to_csv(OUTPUT_DIR / "configurations.csv", index=False)
    results["environment_level"].to_csv(OUTPUT_DIR / "environment_level.csv", index=False)
    (OUTPUT_DIR / "loeo_analysis.json").write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown(results, REPORT_PATH)

    selection = results["selection"]
    print(f"LOEO selection error: {selection['selection_error_m']:.2f} m "
          f"[{selection['ci95_lower_m']:.2f}, {selection['ci95_upper_m']:.2f}]")
    print(f"Report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
