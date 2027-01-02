"""L2 실습: SORT vs ByteTrack 가림(Occlusion) 구간 ID 스위치/유지율 비교.

`frame_detections.json`의 가림 구간(f=20..25, worker score=0.25)에서
`MinimalSORT`와 `MinimalByteTrack`의 ID 전환(ID Switch) 및 재현 유지율을 정량 비교합니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import MinimalByteTrack, MinimalSORT, compute_iou_xyxy


def _evaluate_tracker(tracker: Any, frames: list[dict]) -> dict[str, Any]:
    """트래커를 전체 프레임에 적용하고 GT별 ID 스위치와 가림 구간 유지율을 계산합니다."""
    gt_last_tid: dict[int, int] = {}
    id_switches = 0
    total_unique_ids: set[int] = set()
    occ_gt_count = 0
    occ_matched_count = 0
    active_per_frame: list[int] = []

    for item in frames:
        f_idx = int(item["frame_idx"])
        dets = item["detections"]
        boxes = np.array([d["bbox"] for d in dets], dtype=np.float64).reshape(-1, 4)
        scores = np.array([d["score"] for d in dets], dtype=np.float64)
        tracks = tracker.update(boxes, scores)
        active_per_frame.append(len(tracks))
        for t in tracks:
            total_unique_ids.add(int(t["track_id"]))

        is_occ = 20 <= f_idx <= 25
        for d in dets:
            gt_id = int(d["gt_id"])
            if is_occ:
                occ_gt_count += 1
            best_tid = None
            best_iou = 0.0
            for t in tracks:
                iou = compute_iou_xyxy(d["bbox"], t["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = int(t["track_id"])
            if best_tid is not None and best_iou >= 0.3:
                if is_occ:
                    occ_matched_count += 1
                if gt_id in gt_last_tid and gt_last_tid[gt_id] != best_tid:
                    id_switches += 1
                gt_last_tid[gt_id] = best_tid

    retention = occ_matched_count / max(1, occ_gt_count)
    return {
        "unique_ids": len(total_unique_ids),
        "id_switches": id_switches,
        "occlusion_retention": round(retention, 4),
        "active_per_frame": active_per_frame,
    }


def run_comparison() -> tuple[Path, Path]:
    """MinimalSORT vs MinimalByteTrack 비교 결과 JSON과 차트를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    frames = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    out_dir = OUTPUT_DIR / "ch06"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "sort_vs_bytetrack_report.json"
    out_plot = out_dir / "sort_vs_bytetrack_compare.png"

    # 가림 구간(f=20..25): worker의 score가 0.25로 낮아져
    # SORT(min_score=0.45)는 탐지를 버리지만 ByteTrack(low_thresh=0.1)은 2단계 매칭으로 ID를 유지
    sort_res = _evaluate_tracker(MinimalSORT(iou_threshold=0.25, max_age=5, min_score=0.45), frames)
    bt_res = _evaluate_tracker(
        MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=10),
        frames,
    )

    frame_indices = [int(item["frame_idx"]) for item in frames]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.axvspan(20, 25, color="#f39c12", alpha=0.2, label="Occlusion (f=20..25)")
    ax1.plot(frame_indices, sort_res["active_per_frame"], "o-", markersize=3, label="MinimalSORT")
    ax1.plot(
        frame_indices, bt_res["active_per_frame"], "s--", markersize=3, label="MinimalByteTrack"
    )
    ax1.set_xlabel("Frame Index")
    ax1.set_ylabel("Active Tracks")
    ax1.set_title("Active Track Count Over Time")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    metrics = ["Unique IDs", "ID Switches", "Occ Retention (%)"]
    sort_vals = [
        sort_res["unique_ids"],
        sort_res["id_switches"],
        sort_res["occlusion_retention"] * 100.0,
    ]
    bt_vals = [bt_res["unique_ids"], bt_res["id_switches"], bt_res["occlusion_retention"] * 100.0]
    x = np.arange(len(metrics))
    w = 0.35
    ax2.bar(x - w / 2, sort_vals, width=w, label="MinimalSORT", color="#e74c3c")
    ax2.bar(x + w / 2, bt_vals, width=w, label="MinimalByteTrack", color="#27ae60")
    ax2.set_xticks(x, metrics)
    ax2.set_title("Quantitative Comparison")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Ch06-L2 MinimalSORT vs MinimalByteTrack (Occlusion Analysis)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_plot, dpi=120, bbox_inches="tight")
    plt.close(fig)

    report = {
        "MinimalSORT": {k: v for k, v in sort_res.items() if k != "active_per_frame"},
        "MinimalByteTrack": {k: v for k, v in bt_res.items() if k != "active_per_frame"},
        "plot_path": str(out_plot),
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ch06/L2] 비교 완료: {json.dumps(report, ensure_ascii=False)}")
    return out_json, out_plot


if __name__ == "__main__":
    run_comparison()
