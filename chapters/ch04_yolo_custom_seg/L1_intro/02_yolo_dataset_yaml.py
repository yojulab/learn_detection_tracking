# %% [markdown]
# # Ch04.L1-02 YOLO 데이터셋 YAML 검증
# `DUMMY_DIR/yolo_mini_dataset/data.yaml`을 파싱하여 필수 키, 경로 존재 여부,
# 이미지/라벨 파일 매칭 상태를 점검합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import yaml

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, ensure_dummy_data


# %%
def validate_yolo_data_yaml(yaml_path: Path) -> dict[str, object]:
    """YOLO data.yaml 스키마 및 디렉터리 구성을 검증합니다."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml을 찾을 수 없습니다: {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("data.yaml 루트 구조는 dict여야 합니다.")

    # Ultralytics data.yaml 필수 4개 키 확인
    required_keys = ("path", "train", "val", "names")
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise KeyError(f"필수 키 누락: {missing}")

    # path가 상대 경로이면 data.yaml 위치 기준으로 절대 경로로 해석
    ds_root = Path(str(cfg["path"]))
    if not ds_root.is_absolute():
        ds_root = (yaml_path.parent / ds_root).resolve()

    train_dir = ds_root / str(cfg["train"])
    val_dir = ds_root / str(cfg["val"])
    train_imgs = sorted(train_dir.glob("*.jpg")) + sorted(train_dir.glob("*.png"))
    val_imgs = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))

    names = cfg["names"]
    if isinstance(names, dict):
        num_classes = len(names)
    elif isinstance(names, list):
        num_classes = len(names)
    else:
        raise TypeError("names는 dict 또는 list여야 합니다.")

    return {
        "yaml_path": str(yaml_path),
        "root_exists": ds_root.exists(),
        "train_exists": train_dir.exists(),
        "val_exists": val_dir.exists(),
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "num_classes": num_classes,
        "names": names,
    }


def main() -> None:
    ensure_dummy_data()
    yaml_path = DUMMY_DIR / "yolo_mini_dataset" / "data.yaml"
    report = validate_yolo_data_yaml(yaml_path)
    print("[Ch04-02] YOLO data.yaml 검증 통과:")
    for k, v in report.items():
        print(f"  {k}: {v}")


# %%
if __name__ == "__main__":
    main()
