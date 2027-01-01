# %% [markdown]
# # Ch04.L1-01 YOLO 기본 추론 (오프라인 안전)
# `shared.model_hub.load_yolo_model("detect")`로 초경량 `yolo11n.yaml` 구조를 로드하고
# `yolo_mini_dataset`의 더미 이미지에 대해 CPU 추론 파이프라인을 검증합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import cv2

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.model_hub import load_yolo_model


# %%
def main() -> None:
    set_seed(42)
    ensure_dummy_data()
    sample_img = DUMMY_DIR / "yolo_mini_dataset" / "images" / "val" / "val_00.jpg"
    if not sample_img.exists():
        raise FileNotFoundError(f"더미 이미지가 없습니다: {sample_img}")

    model = load_yolo_model("detect")
    results = model.predict(
        source=str(sample_img),
        imgsz=128,
        conf=0.05,
        device="cpu",
        verbose=False,
    )
    res = results[0]
    n_boxes = len(res.boxes) if res.boxes is not None else 0
    print(f"[Ch04-01] image={sample_img.name} | shape={res.orig_shape} | detections={n_boxes}")

    out_path = OUTPUT_DIR / "ch04_yolo_basic_preview.jpg"
    plotted = res.plot()
    cv2.imwrite(str(out_path), plotted)
    print(f"[Ch04-01] 시각화 저장 완료: {out_path}")


# %%
if __name__ == "__main__":
    main()
