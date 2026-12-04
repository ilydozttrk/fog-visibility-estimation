"""
fvei_timestamp_ocr.py

Extended study, Section 8.5 step 1 (docs/EXTENDED_STUDY_PROTOCOL.md):
read the on-screen date-time stamp (OSD) of every FVEI frame by
character template matching, then measure the reading accuracy on a
manually checked random sample of 100 frames.

No OCR engine, network access or extra package is needed: the stamp has a
fixed position and a fixed font ("YYYY-MM-DD HH:MM:SS", white digits with
a black outline, top right of every 1920x1080 frame), so each of the 14
digits sits in a fixed cell and is compared with ten digit templates.

Method
------
- Cells: 14 digit cells of 33 x 48 px (rows 44-91), see DIGIT_STARTS.
- Feature per cell: white top-hat (thin bright strokes) and black top-hat
  (thin dark outline), 5 x 5 structuring element, each scaled by its own
  maximum, concatenated and z-scored. This works on dark, bright and
  textured backgrounds alike.
- Templates: mean feature per digit over the anchor frames, whose stamps
  were read by eye (anchors.csv, not committed). Anchors are excluded from
  the manual-check sample.
- Reading: per cell the digit with the highest correlation. No calendar
  constraint is imposed; impossible date-times are flagged, not corrected.
- Confidence: per frame the smallest margin (best minus second-best
  correlation) over the 14 cells.

Accuracy (fixed before the manual check, Section 13)
----------------------------------------------------
- Sample: 100 frames drawn with numpy.random.default_rng(42) from the
  non-anchor frames sorted by zip member name.
- Blind check: the person sees only the stamp crops and types the
  date-time; the OCR reading is not shown.
- A frame is correct when all 14 digits match. Accuracy = correct / 100.
  The OCR step passes when accuracy >= 0.95 (Section 8.5 step 1).
- Date-only accuracy is reported as descriptive.

Usage
-----
python -m src.evaluation.fvei_timestamp_ocr read --zip-path <FVEI.zip>
    (fill results/fvei/finalists/timestamp_ocr/manual_check/manual_check.csv)
python -m src.evaluation.fvei_timestamp_ocr score

Outputs (results/fvei/finalists/timestamp_ocr/)
-----------------------------------------------
anchors.csv, ocr_readings.csv, manual_check/*      (per frame, not committed)
summary.json, accuracy.json                         (aggregate, committed)

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "fvei" / "finalists" / "timestamp_ocr"
ANCHORS_PATH = OUTPUT_DIR / "anchors.csv"
READINGS_PATH = OUTPUT_DIR / "ocr_readings.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
CHECK_DIR = OUTPUT_DIR / "manual_check"
CHECK_CSV = CHECK_DIR / "manual_check.csv"
CHECK_KEY = CHECK_DIR / "ocr_key.csv"
ACCURACY_PATH = OUTPUT_DIR / "accuracy.json"

FRAME_SIZE = (1920, 1080)
DIGIT_STARTS = (
    [1042 + 35 * i for i in range(4)]          # year
    + [1203, 1238]                             # month
    + [1294, 1329]                             # day
    + [1379, 1414]                             # hour
    + [1465, 1500]                             # minute
    + [1551, 1586]                             # second
)
CELL_TOP, CELL_BOTTOM, CELL_WIDTH = 44, 92, 33
STAMP_BOX = (1030, 38, 1630, 98)               # crop shown in the manual check
TOPHAT_SIZE = (5, 5)
N_DIGITS = len(DIGIT_STARTS)

SAMPLE_SIZE = 100
SAMPLE_SEED = 42
PASS_THRESHOLD = 0.95
LOW_MARGIN = 0.05


# =============================================================================
# Features and templates
# =============================================================================

def extract_cells(gray: np.ndarray) -> np.ndarray:
    """Return the 14 digit cells of a full-size grayscale frame, (14, 48, 33)."""

    if gray.shape != (FRAME_SIZE[1], FRAME_SIZE[0]):
        raise ValueError(f"Unexpected frame size {gray.shape[::-1]}, expected {FRAME_SIZE}")
    return np.stack([
        gray[CELL_TOP:CELL_BOTTOM, s:s + CELL_WIDTH] for s in DIGIT_STARTS
    ]).astype(np.float32)


def cell_features(cells: np.ndarray) -> np.ndarray:
    """Top-hat features, one z-scored vector per cell, (n_cells, d)."""

    out = []
    for cell in cells:
        white = cell - ndimage.grey_opening(cell, size=TOPHAT_SIZE)
        black = ndimage.grey_closing(cell, size=TOPHAT_SIZE) - cell
        parts = [m / (m.max() + 1e-6) for m in (white, black)]
        f = np.concatenate([p.ravel() for p in parts])
        out.append((f - f.mean()) / (f.std() + 1e-6))
    return np.stack(out)


def build_templates(features: np.ndarray, digits: np.ndarray) -> np.ndarray:
    """Mean feature per digit, z-scored, (10, d). Every digit needs an example."""

    templates = []
    for d in range(10):
        mask = digits == d
        if not mask.any():
            raise ValueError(f"No anchor example for digit {d}")
        t = features[mask].mean(axis=0)
        templates.append((t - t.mean()) / (t.std() + 1e-6))
    return np.stack(templates)


def classify(features: np.ndarray, templates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Digit with the highest correlation and its margin over the runner-up."""

    scores = features @ templates.T / features.shape[1]
    ordered = np.sort(scores, axis=1)
    return scores.argmax(axis=1), ordered[:, -1] - ordered[:, -2]


def digits_to_text(digits) -> str:
    s = "".join(str(int(d)) for d in digits)
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]}:{s[12:14]}"


def normalise_timestamp(text) -> str | None:
    """Keep the 14 digits of a typed date-time; None if there are not 14."""

    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    digits = "".join(ch for ch in str(text) if ch.isdigit())
    return digits_to_text(digits) if len(digits) == N_DIGITS else None


def is_valid_datetime(text: str) -> bool:
    try:
        datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False


# =============================================================================
# Data
# =============================================================================

def frame_names(archive: zipfile.ZipFile) -> list[str]:
    return sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))


def load_gray(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(archive.read(name))).convert("L"))


def load_anchors(path: Path = ANCHORS_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (zip_member,timestamp; read by eye).")
    anchors = pd.read_csv(path)
    anchors["timestamp"] = anchors["timestamp"].map(normalise_timestamp)
    if anchors["timestamp"].isna().any() or anchors["zip_member"].duplicated().any():
        raise ValueError("Every anchor needs one 14-digit timestamp.")
    return anchors


def leave_one_out(anchor_features: np.ndarray, anchor_digits: np.ndarray) -> int:
    """Number of anchor frames misread when their own cells are left out."""

    errors = 0
    for i in range(len(anchor_features)):
        keep = np.arange(len(anchor_features)) != i
        templates = build_templates(
            anchor_features[keep].reshape(-1, anchor_features.shape[-1]),
            anchor_digits[keep].ravel(),
        )
        pred, _ = classify(anchor_features[i], templates)
        errors += int(not np.array_equal(pred, anchor_digits[i]))
    return errors


def draw_check_sheets(archive: zipfile.ZipFile, sample: list[str], out_dir: Path,
                      per_sheet: int = 20) -> list[Path]:
    """Numbered stamp crops for the blind manual check (no OCR reading shown)."""

    width = STAMP_BOX[2] - STAMP_BOX[0]
    height = STAMP_BOX[3] - STAMP_BOX[1]
    label_w = 70
    paths = []
    for start in range(0, len(sample), per_sheet):
        chunk = sample[start:start + per_sheet]
        sheet = Image.new("RGB", (label_w + width, height * len(chunk)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, name in enumerate(chunk):
            crop = Image.open(io.BytesIO(archive.read(name))).convert("RGB").crop(STAMP_BOX)
            sheet.paste(crop, (label_w, j * height))
            draw.text((10, j * height + height // 2 - 6), f"#{start + j + 1:03d}", fill="black")
        path = out_dir / f"sheet_{start // per_sheet + 1}.png"
        sheet.save(path)
        paths.append(path)
    return paths


# =============================================================================
# Commands
# =============================================================================

def run_read(zip_path: Path) -> dict:
    if CHECK_CSV.exists():
        raise FileExistsError(f"{CHECK_CSV} exists; the manual check is drawn once.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    anchors = load_anchors()

    with zipfile.ZipFile(zip_path) as archive:
        names = frame_names(archive)
        missing = set(anchors["zip_member"]) - set(names)
        if missing:
            raise ValueError(f"Anchors not in the archive: {sorted(missing)}")

        features = np.stack([cell_features(extract_cells(load_gray(archive, n))) for n in names])
        index = {n: i for i, n in enumerate(names)}

        anchor_idx = [index[n] for n in anchors["zip_member"]]
        anchor_digits = np.array([
            [int(c) for c in t if c.isdigit()] for t in anchors["timestamp"]
        ])
        anchor_features = features[anchor_idx]
        loo_errors = leave_one_out(anchor_features, anchor_digits)
        templates = build_templates(
            anchor_features.reshape(-1, anchor_features.shape[-1]), anchor_digits.ravel()
        )

        rows = []
        for n, f in zip(names, features):
            pred, margin = classify(f, templates)
            text = digits_to_text(pred)
            rows.append({
                "zip_member": n,
                "timestamp": text,
                "valid_datetime": is_valid_datetime(text),
                "min_margin": round(float(margin.min()), 4),
                "weakest_cell": int(margin.argmin()),
                "low_confidence": bool(margin.min() < LOW_MARGIN),
                "is_anchor": n in set(anchors["zip_member"]),
            })
        readings = pd.DataFrame(rows)
        readings.to_csv(READINGS_PATH, index=False)

        pool = [n for n in names if n not in set(anchors["zip_member"])]
        rng = np.random.default_rng(SAMPLE_SEED)
        sample = [pool[i] for i in sorted(rng.choice(len(pool), SAMPLE_SIZE, replace=False))]
        rng.shuffle(sample)

        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "sample_id": [f"#{i + 1:03d}" for i in range(SAMPLE_SIZE)],
            "manual_timestamp": [""] * SAMPLE_SIZE,
        }).to_csv(CHECK_CSV, index=False)
        lookup = readings.set_index("zip_member")["timestamp"]
        pd.DataFrame({
            "sample_id": [f"#{i + 1:03d}" for i in range(SAMPLE_SIZE)],
            "zip_member": sample,
            "ocr_timestamp": [lookup[n] for n in sample],
        }).to_csv(CHECK_KEY, index=False)
        sheets = draw_check_sheets(archive, sample, CHECK_DIR)

    years = readings["timestamp"].str[:4].value_counts().sort_index()
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "protocol": "docs/EXTENDED_STUDY_PROTOCOL.md Section 8.5 step 1",
        "method": "character template matching, top-hat features, 14 fixed digit cells",
        "n_frames": int(len(readings)),
        "n_anchors": int(len(anchors)),
        "anchor_leave_one_out_frame_errors": loo_errors,
        "n_invalid_datetime": int((~readings["valid_datetime"]).sum()),
        "n_low_confidence": int(readings["low_confidence"].sum()),
        "low_margin_threshold": LOW_MARGIN,
        "min_margin_percentiles": {
            str(p): round(float(np.percentile(readings["min_margin"], p)), 4)
            for p in (0.5, 1, 5, 50)
        },
        "frames_per_year": {k: int(v) for k, v in years.items()},
        "manual_check": {
            "sample_size": SAMPLE_SIZE,
            "sample_seed": SAMPLE_SEED,
            "pool": "non-anchor frames sorted by zip member",
            "pass_threshold": PASS_THRESHOLD,
            "sheets": [p.name for p in sheets],
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 4), round(centre + half, 4)


def score_check(manual: pd.DataFrame, key: pd.DataFrame) -> dict:
    merged = key.merge(manual, on="sample_id", how="left", validate="one_to_one")
    merged["manual"] = merged["manual_timestamp"].map(normalise_timestamp)
    unreadable = merged["manual"].isna()
    if unreadable.any():
        ids = merged.loc[unreadable, "sample_id"].tolist()
        raise ValueError(f"Manual timestamps missing or not 14 digits: {ids}")

    correct = merged["manual"] == merged["ocr_timestamp"]
    date_correct = merged["manual"].str[:10] == merged["ocr_timestamp"].str[:10]
    n = len(merged)
    k = int(correct.sum())
    return {
        "n_checked": n,
        "n_correct": k,
        "accuracy": round(k / n, 4),
        "accuracy_wilson_95": wilson_interval(k, n),
        "date_only_accuracy": round(float(date_correct.mean()), 4),
        "pass_threshold": PASS_THRESHOLD,
        "passed": bool(k / n >= PASS_THRESHOLD),
        "mismatched_sample_ids": merged.loc[~correct, "sample_id"].tolist(),
    }


def run_score() -> dict:
    if ACCURACY_PATH.exists():
        raise FileExistsError(f"{ACCURACY_PATH} exists; the check is scored once.")
    result = score_check(pd.read_csv(CHECK_CSV, dtype=str), pd.read_csv(CHECK_KEY, dtype=str))
    result["scored"] = datetime.now().isoformat(timespec="seconds")
    ACCURACY_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = parser.add_subparsers(dest="command", required=True)
    read = sub.add_parser("read", help="Read all stamps and draw the manual-check sample.")
    read.add_argument("--zip-path", type=Path, required=True)
    sub.add_parser("score", help="Score the filled manual check.")
    args = parser.parse_args()

    result = run_read(args.zip_path) if args.command == "read" else run_score()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
