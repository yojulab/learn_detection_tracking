"""Tests for ch02_classic_detection_unet_gradcam."""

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
    assert b["num_scenes"] == 8
    assert b["nms_kept_indices"] == [0, 2]
    assert 0.0 <= b["dice_loss"] <= 1.0
    assert e["selective_search_proposals"] >= 1
    assert len(e["soft_nms_kept"]) >= len(e["greedy_nms_kept"])
    assert e["unet_fused_shape"] == [1, 16, 16, 16]
    assert 0.0 <= e["dice_loss"] <= 1.0
    assert 0.0 <= e["iou_loss"] <= 1.0
    assert e["error_breakdown"]["tp"] >= 1
    assert (REPO_ROOT / "data" / "outputs" / "ch02_gradcam_unet.png").exists()
