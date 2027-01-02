"""Ch04.L3 YOLO-Seg vs RT-DETR 파라미터 수 및 CPU 추론 지연시간 비교."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, set_seed
from shared.model_hub import load_yolo_model


def profile_ultralytics_task(task: str, image: np.ndarray, imgsz: int = 128) -> dict[str, Any]:
    """Ultralytics 모델(seg / rtdetr)의 파라미터 수와 단일 이미지 CPU 추론 시간을 측정합니다."""
    # task="seg": 인스턴스 분할(Polygon 마스크), task="rtdetr": Transformer 기반 종단간 탐지
    model = load_yolo_model(task)
    nn_model = getattr(model, "model", None)
    params = sum(p.numel() for p in nn_model.parameters()) if nn_model is not None else 0

    # Warmup 1회로 초기 초기화 지연을 제거한 뒤 본 추론 지연시간(ms) 측정
    _ = model.predict(source=image, imgsz=imgsz, device="cpu", verbose=False)
    t0 = time.perf_counter()
    results = model.predict(source=image, imgsz=imgsz, device="cpu", verbose=False)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    res = results[0]
    n_boxes = len(res.boxes) if res.boxes is not None else 0
    # 분할 모델만 res.masks 속성에 픽셀 단위 마스크 텐서를 채워 반환
    has_masks = getattr(res, "masks", None) is not None
    return {
        "task": task,
        "params_m": round(params / 1e6, 3),
        "imgsz": imgsz,
        "latency_ms_cpu": round(latency_ms, 2),
        "num_boxes": n_boxes,
        "has_masks": has_masks,
    }


def main() -> None:
    set_seed(42)
    # 합성 BGR 이미지: (H=128, W=128, C=3) uint8
    dummy_img = np.full((128, 128, 3), 50, dtype=np.uint8)
    dummy_img[20:90, 25:80] = (60, 200, 90)

    reports: list[dict[str, Any]] = []
    print("[Ch04-L3] YOLO11n-Seg vs RT-DETR 오프라인 비교 (device=cpu, imgsz=128)")
    print("-" * 70)
    print(f"{'Task':<12} {'Params (M)':>12} {'Latency (ms)':>14} {'Boxes':>8} {'Masks':>8}")
    print("-" * 70)
    for task in ("seg", "rtdetr"):
        row = profile_ultralytics_task(task, dummy_img, imgsz=128)
        reports.append(row)
        print(
            f"{row['task']:<12} {row['params_m']:>12.3f} "
            f"{row['latency_ms_cpu']:>14.2f} {row['num_boxes']:>8} {str(row['has_masks']):>8}"
        )

    out_path = OUTPUT_DIR / "ch04_seg_vs_rtdetr.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\n[Ch04-L3] 비교 리포트 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
