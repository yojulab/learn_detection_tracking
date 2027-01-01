"""Tests for ch01_classic_transfer_classification."""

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
    assert b["num_samples"] == 180
    assert b["probe_accuracy"] > 0.7
    assert e["frozen_probe"]["macro_roc_auc"] > 0.6
    assert e["partial_unfreeze"]["macro_roc_auc"] > 0.6
    assert e["fine_tuned"]["macro_roc_auc"] > 0.7
    assert 0.0 <= e["fine_tuned"]["macro_f1"] <= 1.0
    assert (REPO_ROOT / "data" / "outputs" / "ch01_transfer_report.json").exists()
