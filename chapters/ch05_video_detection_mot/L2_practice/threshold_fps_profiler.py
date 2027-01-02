"""L2 실습: conf/iou 임계값 조합별 박스 수 및 후처리 지연시간(FPS) 프로파일러.

`frame_detections.json`과 합성 중복 후보 박스를 대상으로 여러 임계값 조합을 측정해
CSV(`ch05_threshold_profile.csv`)와 Markdown 보고서(`ch05_threshold_profile.md`)를 저장합니다.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import nms_numpy


def _build_candidates(
    frame_dets: list[dict], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """프레임 탐지마다 중복 후보 2개를 추가해 NMS 부하를 현실적으로 재현합니다."""
    boxes: list[list[float]] = []
    scores: list[float] = []
    for det in frame_dets:
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        sc = float(det["score"])
        boxes.append([x1, y1, x2, y2])
        scores.append(sc)
        # 실제 탐지기 출력처럼 원본 좌우(-4, +5px)에 낮은 신뢰도의 중복 후보 박스를 생성
        for delta in (-4, 5):
            jitter = int(rng.integers(-2, 3))
            boxes.append([x1 + delta, y1 + jitter, x2 + delta, y2 + jitter])
            scores.append(max(0.05, sc - 0.15))
    return np.asarray(boxes, dtype=np.float64), np.asarray(scores, dtype=np.float64)


def run_profiler(repeats: int = 20) -> tuple[Path, Path]:
    """임계값 조합별 박스 수·평균 지연(ms)·처리량(FPS)을 CSV 및 Markdown으로 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    frames = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    out_dir = OUTPUT_DIR / "ch05"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 운영 튜닝용 정량 테이블을 CSV(기계 가독)와 Markdown(문서 리포트) 두 형식으로 저장
    csv_path = out_dir / "ch05_threshold_profile.csv"
    md_path = out_dir / "ch05_threshold_profile.md"

    rng = np.random.default_rng(42)
    dataset = [_build_candidates(item["detections"], rng) for item in frames]
    conf_values = [0.15, 0.25, 0.45, 0.65, 0.85]
    iou_values = [0.30, 0.50, 0.70]

    rows: list[dict[str, float | int]] = []
    for conf in conf_values:
        for iou in iou_values:
            total_boxes = 0
            occ_boxes = 0
            occ_frames = 0
            t0 = time.perf_counter()
            for r in range(repeats):
                for f_idx, (boxes, scores) in enumerate(dataset):
                    mask = scores >= conf
                    if np.any(mask):
                        keep = nms_numpy(boxes[mask], scores[mask], iou_threshold=iou)
                        n_keep = len(keep)
                    else:
                        n_keep = 0
                    if r == 0:
                        total_boxes += n_keep
                        if 20 <= f_idx <= 25:
                            occ_boxes += n_keep
                            occ_frames += 1
            elapsed = time.perf_counter() - t0
            total_runs = len(dataset) * repeats
            latency_ms = (elapsed / total_runs) * 1000.0
            fps = total_runs / max(elapsed, 1e-9)
            rows.append(
                {
                    "conf_thresh": conf,
                    "iou_thresh": iou,
                    "avg_boxes_per_frame": round(total_boxes / len(dataset), 3),
                    "occlusion_avg_boxes": round(occ_boxes / max(1, occ_frames), 3),
                    "latency_ms": round(latency_ms, 4),
                    "throughput_fps": round(fps, 1),
                }
            )

    fieldnames = [
        "conf_thresh",
        "iou_thresh",
        "avg_boxes_per_frame",
        "occlusion_avg_boxes",
        "latency_ms",
        "throughput_fps",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Ch05 Threshold vs FPS Profile Report",
        "",
        f"- Frames evaluated: `{len(dataset)}` (repeats: `{repeats}`)",
        f"- Output CSV: `{csv_path.name}`",
        "",
        "| conf_thresh | iou_thresh | avg_boxes_per_frame | occlusion_avg_boxes "
        "| latency_ms | throughput_fps |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['conf_thresh']:.2f} | {row['iou_thresh']:.2f} | "
            f"{row['avg_boxes_per_frame']:.3f} | {row['occlusion_avg_boxes']:.3f} | "
            f"{row['latency_ms']:.4f} | {row['throughput_fps']:.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ch05/L2] 프로파일 저장 완료: {csv_path} / {md_path}")
    return csv_path, md_path


if __name__ == "__main__":
    run_profiler()
