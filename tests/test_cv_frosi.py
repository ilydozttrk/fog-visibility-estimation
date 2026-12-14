import io
import math
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.evaluation import cv_frosi as f
from src.training.dataloader import get_transforms


def _names(levels=f.LEVELS, signs=f.SIGN_TYPES, locations=f.N_LOCATIONS):
    names = ["Orig/pieton_0001.png", "Mask/0001.txt", "Fog/50/"]
    for lv in levels:
        for sign in signs:
            for loc in range(1, locations + 1):
                names.append(f"Fog/{lv}/{sign}_{loc:04d}_fog_{lv}.png")
    return names


def test_scale_factor():
    assert f.SCALES["A"] == 1.0
    assert f.SCALES["B"] == pytest.approx(math.log(0.02) / math.log(0.05))
    assert f.SCALES["B"] == pytest.approx(1.3058, abs=1e-4)


def test_frosi_frame_full_design():
    frame = f.frosi_frame(_names())
    assert len(frame) == 3528
    assert frame["sequence"].nunique() == 504
    assert frame.groupby("sequence")["level_m"].nunique().eq(7).all()


def test_frosi_frame_rejects_incomplete_design():
    names = _names()
    names.remove("Fog/400/stop_0007_fog_400.png")
    with pytest.raises(ValueError):
        f.frosi_frame(names)


def test_frosi_frame_rejects_level_mismatch():
    names = _names()
    names[-1] = "Fog/400/vitesse_0168_fog_300.png"
    with pytest.raises(ValueError):
        f.frosi_frame(names)


def test_load_and_normalise_match_training_transform(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "frosi.zip"
    arrays = [rng.integers(0, 256, size=(60, 140, 3), dtype=np.uint8) for _ in range(2)]
    with zipfile.ZipFile(path, "w") as archive:
        for i, arr in enumerate(arrays):
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            archive.writestr(f"Fog/50/pieton_000{i + 1}_fog_50.png", buf.getvalue())
    images = f.load_images(path, ["Fog/50/pieton_0001_fog_50.png", "Fog/50/pieton_0002_fog_50.png"])
    ours = f.normalise(images)
    reference = torch.stack([get_transforms()(Image.fromarray(a)) for a in arrays])
    assert torch.allclose(ours, reference, atol=1e-6)


def _pred(model, prediction_by_level):
    rows = []
    for lv in f.LEVELS:
        for loc in range(1, 5):
            for sign in f.SIGN_TYPES:
                rows.append({"model": model, "kind": "fvei", "level_m": lv, "sign": sign, "location": loc,
                             "sequence": f"{sign}_{loc}", "prediction_m": prediction_by_level(lv, loc)})
    return pd.DataFrame(rows)


def test_analyze_perfect_scale_a():
    pred = _pred("m", lambda lv, loc: float(lv))
    result, summary, levels = f.analyze(pred)
    m = result["models"]["m"]
    assert m["rho"] == pytest.approx(1.0)
    assert m["sequence_rho_mean"] == pytest.approx(1.0)
    assert m["monotone_share"] == 1.0
    assert m["scales"]["A"]["mae_m"] == pytest.approx(0.0)
    expected_b = np.mean([lv * (f.SCALES["B"] - 1) for lv in f.LEVELS])
    assert m["scales"]["B"]["mae_m"] == pytest.approx(expected_b)
    assert m["scales"]["B"]["mean_signed_error_m"] == pytest.approx(-expected_b)
    assert len(levels) == 7 and summary.loc[0, "rho"] == pytest.approx(1.0)


def test_analyze_constant_and_reversed():
    pred = pd.concat([_pred("const", lambda lv, loc: 200.0), _pred("rev", lambda lv, loc: 1000.0 - lv)])
    result, _, _ = f.analyze(pred)
    assert result["models"]["const"]["sequences_constant"] == 12
    assert math.isnan(result["models"]["const"]["rho"])
    assert result["models"]["rev"]["rho"] == pytest.approx(-1.0)
    assert result["models"]["rev"]["monotone_share"] == 0.0


def test_real_archive_design():
    if not f.FROSI_ZIP.exists():
        pytest.skip("FROSI archive not available")
    with zipfile.ZipFile(f.FROSI_ZIP) as archive:
        frame = f.frosi_frame(archive.namelist())
    assert len(frame) == 3528


def test_relabel_changes_only_label(tmp_path, monkeypatch):
    result, _, _ = f.analyze(_pred("m", lambda lv, loc: float(lv)))
    analysis, report, verification = tmp_path / "a.json", tmp_path / "r.md", tmp_path / "v.json"
    analysis.write_text(f.json.dumps(result), encoding="utf-8")
    verification.write_text(f.json.dumps({"runs_checked": 0, "max_abs_diff_m": 0.0, "tolerance_m": 0.01}),
                            encoding="utf-8")
    monkeypatch.setattr(f, "ANALYSIS_PATH", analysis)
    monkeypatch.setattr(f, "VERIFICATION_PATH", verification)
    monkeypatch.setattr(f, "REPORT_PATH", report)
    monkeypatch.setattr(f.write_report, "__defaults__", (report,))
    f.run_relabel()
    after = f.json.loads(analysis.read_text(encoding="utf-8"))
    assert after["scale_label"] == f.SCALE_LABEL_B
    assert after["models"] == f.json.loads(f.json.dumps(result))["models"]
    assert "ölçek B birincil" in report.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        f.run_relabel()
