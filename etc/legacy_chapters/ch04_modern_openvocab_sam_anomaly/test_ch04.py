"""Tests for ch04_modern_openvocab_sam_anomaly."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

CH_DIR = Path(__file__).resolve().parent
REPO_ROOT = CH_DIR.parents[1]


def _load(name: str):
    spec = spec_from_file_location(name, CH_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_beginner_and_expert():
    b = _load("01_beginner").run_beginner()
    e = _load("02_expert").run_expert()
    assert b["best_region_for_prompt0"] == 1
    assert b["defect_anomaly_score"] > b["normal_anomaly_score"]
    assert len(e["rtdetr_hungarian"]["matched_pairs"]) == 2
    assert e["openvocab_best_f1"] >= 0.8
    assert e["sam_decoder"]["prompt_box_iou"] > 0.5
    assert e["mean_anomaly_score"] > e["mean_normal_score"]
    assert e["patchcore_auroc"] >= 0.95
    assert (REPO_ROOT / "data" / "outputs" / "ch04_patchcore_sam.png").exists()
