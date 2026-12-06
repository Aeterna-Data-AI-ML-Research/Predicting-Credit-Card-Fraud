"""Integrity tests for the notebook data bundle and the exported submission."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "s6e11_private_recovery_094985"
BUNDLE = NB_DIR / "bundle"
FINAL = "18_champ_Z1_lt_131.csv"

pytestmark = pytest.mark.skipif(not (BUNDLE / "MANIFEST.json").exists(), reason="bundle not present")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def manifest():
    return json.loads((BUNDLE / "MANIFEST.json").read_text())


def test_manifest_checksums(manifest):
    assert manifest, "empty manifest"
    for rel, info in manifest.items():
        path = BUNDLE / rel
        assert path.exists(), rel
        assert path.stat().st_size == info["bytes"], rel
        assert sha256(path) == info["sha256"], rel


def test_bundled_engine_matches_package_source():
    assert sha256(BUNDLE / "s6e11_engine.py") == sha256(ROOT / "src" / "s6e11" / "engine.py"), (
        "bundle copy of the engine is stale: run scripts/build_notebook_bundle.py"
    )


def test_meta_shapes_and_folds():
    meta = np.load(BUNDLE / "meta_slim.npz")
    y, folds = meta["y"], meta["folds"]
    assert len(y) == len(folds) == len(meta["tr_risk"]) == 699_960
    assert len(meta["te_id"]) == len(meta["te_risk"]) == 299_984
    assert set(np.unique(folds)) == {0, 1, 2, 3, 4}
    assert set(np.unique(y)) == {0, 1}
    # stratified: positives per fold differ by at most 1
    pos = [int(y[folds == k].sum()) for k in range(5)]
    assert max(pos) - min(pos) <= 1


def test_late_scores_match_kaggle_snapshot():
    late = json.loads((BUNDLE / "late_submissions_scores.json").read_text())
    with open(BUNDLE / "kaggle_snapshot" / "submissions_snapshot.csv", newline="") as f:
        snap = {r["ref"]: r for r in csv.DictReader(f)}
    assert len(late) == 20
    for row in late:
        s = snap[row["ref"]]
        assert s["fileName"] == row["file"]
        assert float(s["publicScore"]) == pytest.approx(row["publicScore"])
        assert float(s["privateScore"]) == pytest.approx(row["privateScore"])


def test_final_submission_schema_and_zero_zone():
    meta = np.load(BUNDLE / "meta_slim.npz")
    with open(BUNDLE / "final_submission_18_champ_Z1_lt_131.csv", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == ["id", "is_fraud"]
        rows = list(reader)
    ids = np.array([int(r[0]) for r in rows])
    preds = np.array([float(r[1]) for r in rows])
    assert np.array_equal(ids, meta["te_id"])
    assert np.all(np.isfinite(preds)) and preds.min() >= 0 and preds.max() <= 1
    parked = meta["te_risk"].astype(np.float64) < 13.1
    assert parked.sum() == 5467
    assert preds[parked].max() < preds[~parked].min()


def test_champion_is_highest_oof_clean_candidate():
    champ = json.loads((BUNDLE / "champion_report.json").read_text())["models"]
    assert champ["champ_Z1_131"]["oof_auc"] == max(
        champ[k]["oof_auc"] for k in ("champ_cbag_noZ", "champ_Z1_128", "champ_Z1_131")
    )


def test_notebook_executed_and_claims_checked():
    nb = json.loads((NB_DIR / "s6e11-winning-recovery-private-lb-0-94985.ipynb").read_text())
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells and all(c["outputs"] for c in code_cells)
    assert not any(o.get("output_type") == "error" for c in code_cells for o in c["outputs"])
    text = "".join("".join(o.get("text", "")) for c in code_cells for o in c["outputs"])
    assert "quoted numbers match the data" in text
