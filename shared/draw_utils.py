"""Book 3 (learn_detection_tracking) 바운딩박스, 트래킹 ID, 궤적, Zone 시각화 헬퍼."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _color_for_id(idx: int) -> tuple[int, int, int]:
    palette = [
        (50, 210, 90),
        (255, 165, 20),
        (20, 140, 255),
        (220, 75, 220),
        (60, 225, 240),
        (80, 90, 250),
    ]
    return palette[int(idx) % len(palette)]


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """BGR 이미지를 RGB로 변환합니다."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_detection_boxes(
    frame_bgr: np.ndarray,
    boxes_xyxy: Sequence[Sequence[float]],
    labels: Sequence[str] | None = None,
    scores: Sequence[float] | None = None,
    class_ids: Sequence[int] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """탐지 바운딩박스와 클래스/신뢰도 태그를 그립니다."""
    canvas = frame_bgr.copy()
    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cid = class_ids[i] if class_ids is not None and i < len(class_ids) else i
        color = _color_for_id(cid)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        parts: list[str] = []
        if labels is not None and i < len(labels):
            parts.append(str(labels[i]))
        if scores is not None and i < len(scores):
            parts.append(f"{float(scores[i]):.2f}")
        if parts:
            tag = " ".join(parts)
            cv2.putText(
                canvas,
                tag,
                (max(0, x1), max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


def draw_tracks_and_trajectories(
    frame_bgr: np.ndarray,
    tracks: Sequence[Mapping[str, object]],
    trajectories: Mapping[int, Sequence[tuple[int, int]]] | None = None,
) -> np.ndarray:
    """트래킹 ID 배지와 객체별 이동 궤적(Polyline)을 그립니다."""
    canvas = frame_bgr.copy()
    if trajectories:
        for tid, pts in trajectories.items():
            if len(pts) >= 2:
                color = _color_for_id(tid)
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [arr], isClosed=False, color=color, thickness=2)
    for trk in tracks:
        tid = int(trk["track_id"])  # type: ignore[arg-type]
        box = trk["bbox"]  # type: ignore[assignment]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]  # type: ignore[union-attr]
        color = _color_for_id(tid)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        score = trk.get("score")
        text = f"ID:{tid}" if score is None else f"ID:{tid} ({float(score):.2f})"
        cv2.putText(
            canvas,
            text,
            (max(0, x1), max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_polygon_zone(
    frame_bgr: np.ndarray,
    polygon: Sequence[tuple[int, int]],
    color: tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.2,
    label: str = "ZONE",
) -> np.ndarray:
    """반투명 다각형 ROI 경계 및 라벨을 그립니다."""
    overlay = frame_bgr.copy()
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(overlay, [pts], color)
    canvas = cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)
    cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
    cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].min())
    cv2.putText(canvas, label, (cx - 24, max(16, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return canvas


def draw_line_zone(
    frame_bgr: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    in_count: int = 0,
    out_count: int = 0,
    color: tuple[int, int, int] = (0, 230, 255),
) -> np.ndarray:
    """가상 카운팅 선분 및 In/Out 카운트를 그립니다."""
    canvas = frame_bgr.copy()
    cv2.line(canvas, p1, p2, color, 3)
    mid = ((p1[0] + p2[0]) // 2, max(20, (p1[1] + p2[1]) // 2 - 10))
    cv2.putText(
        canvas,
        f"IN:{in_count} OUT:{out_count}",
        mid,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_comparison_grid(
    images: Sequence[np.ndarray],
    titles: Sequence[str],
    out_path: Path | str,
    suptitle: str = "",
    cols: int | None = None,
) -> Path:
    """여러 BGR 이미지를 Matplotlib 그리드 파일로 저장합니다 (헤드리스 안전)."""
    n = len(images)
    n_cols = cols or min(3, n)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.6 * n_rows))
    flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(flat):
        if i < n:
            ax.imshow(bgr_to_rgb(images[i]))
            ax.set_title(titles[i] if i < len(titles) else f"view_{i}", fontsize=10)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out
