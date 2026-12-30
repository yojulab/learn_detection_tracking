"""Tests for ch03_modern_vit_anchorfree_map."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

CH_DIR = Path(__file__).resolve().parent


def _load(name: str):
    spec = spec_from_file_location(name, CH_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_beginner_and_expert():
    b = _load("01_beginner").run_beginner()
    e = _load("02_expert").run_expert()
    assert b["patch_count"] == 16
    assert abs(b["zeroshot_prob_sum"] - 1.0) < 1e-4
    assert e["vit_seq_shape"] == [17, 32]
    assert e["map_50"] >= e["map_50_95"]
    assert e["map_50"] > 0.8
    assert 0.0 < e["fcos_centerness"] <= 1.0
