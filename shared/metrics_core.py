"""learn_detection_tracking 객체탐지 평가지표 및 칼만/SORT/ByteTrack 핵심 구현.

- 모든 바운딩박스는 픽셀 좌표계 [x1, y1, x2, y2](xyxy) 형식, dtype=float64를 사용합니다.
- 외부 대형 라이브러리 없이 NumPy/SciPy만으로 IoU·NMS·PR/AP·mAP@50과
  칼만 필터 기반 다중 객체 추적(SORT, ByteTrack) 원리를 직접 이해할 수 있게 구성했습니다.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """두 바운딩박스 [x1, y1, x2, y2] 간의 IoU를 계산합니다."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    # 교집합(Intersection) 사각형의 좌상단(max)·우하단(min) 좌표
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # 합집합(Union) 면적 = A 면적 + B 면적 - 교집합 면적
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """(N, 4) vs (M, 4) xyxy 박스 쌍의 IoU 행렬 (N, M)을 벡터화 계산합니다."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    # 브로드캐스팅: (N, 1)과 (1, M)을 비교해 (N, M) 모든 쌍의 교집합을 한 번에 계산
    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    # 0으로 나누기를 방지하기 위해 분모에 최소값 1e-12 적용
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> list[int]:
    """신뢰도 정렬 및 IoU 임계값 기반 NMS를 수행하고 유지할 인덱스를 반환합니다."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(b) == 0:
        return []
    # 신뢰도가 높은 순서대로 인덱스를 내림차순 정렬
    order = s.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        # 현재 최고 신뢰도 박스와 나머지 후보 박스들의 IoU를 계산해 중복 제거
        ious = compute_iou_matrix(b[i : i + 1], b[order[1:]])[0]
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


def compute_pr_ap(
    tp_flags: Sequence[int],
    scores: Sequence[float],
    num_gt: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """예측별 TP 여부와 신뢰도, 전체 GT 개수로 Precision/Recall 곡선 및 AP를 계산합니다."""
    if num_gt <= 0:
        return np.array([]), np.array([]), 0.0
    if len(tp_flags) == 0:
        return np.array([0.0]), np.array([0.0]), 0.0

    # 신뢰도 내림차순 정렬 후 누적 TP / 누적 FP로 PR 곡선 산출
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    tp = np.asarray(tp_flags, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / float(num_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # All-point interpolation (VOC2010+ / COCO style): Precision 상단 포락선 적분
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return precisions, recalls, ap


def evaluate_map50(
    predictions: Sequence[dict[str, Any]],
    targets: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """이미지별 예측/정답 딕셔너리 목록으로 클래스별 AP와 전체 mAP@50을 계산합니다.

    각 원소 포맷:
      - prediction: {"image_id": int/str, "category_id": int, "bbox": [x1,y1,x2,y2], "score": float}
      - target:     {"image_id": int/str, "category_id": int, "bbox": [x1,y1,x2,y2]}
    """
    gt_by_cls_img: dict[int, dict[Any, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    pred_by_cls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    classes: set[int] = set()

    for gt in targets:
        cid = int(gt["category_id"])
        classes.add(cid)
        gt_by_cls_img[cid][gt["image_id"]].append([float(v) for v in gt["bbox"]])

    for pr in predictions:
        cid = int(pr["category_id"])
        classes.add(cid)
        pred_by_cls[cid].append(pr)

    ap_per_class: dict[int, float] = {}
    summary_counts: dict[int, dict[str, int]] = {}
    for cid in sorted(classes):
        preds = sorted(pred_by_cls[cid], key=lambda d: float(d["score"]), reverse=True)
        # 동일 정답 박스에 여러 예측이 중복 매칭되지 않도록 매칭 여부 bool 배열 관리
        matched: dict[Any, np.ndarray] = {
            img_id: np.zeros(len(boxes), dtype=bool)
            for img_id, boxes in gt_by_cls_img[cid].items()
        }
        num_gt = sum(len(boxes) for boxes in gt_by_cls_img[cid].values())
        tp_flags: list[int] = []
        scores: list[float] = []
        for pr in preds:
            img_id = pr["image_id"]
            pbox = pr["bbox"]
            scores.append(float(pr["score"]))
            gt_boxes = gt_by_cls_img[cid].get(img_id, [])
            if not gt_boxes:
                tp_flags.append(0)
                continue
            ious = [compute_iou_xyxy(pbox, gbox) for gbox in gt_boxes]
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_threshold and not matched[img_id][best_idx]:
                tp_flags.append(1)
                matched[img_id][best_idx] = True
            else:
                tp_flags.append(0)
        _, _, ap = compute_pr_ap(tp_flags, scores, num_gt)
        ap_per_class[cid] = round(ap, 4)
        tp_total = int(sum(tp_flags))
        summary_counts[cid] = {
            "gt": num_gt,
            "pred": len(preds),
            "tp": tp_total,
            "fp": len(preds) - tp_total,
        }

    # GT가 존재하는 클래스들의 AP 단순 평균이 mAP@50
    valid_aps = [ap_per_class[c] for c in sorted(classes) if summary_counts[c]["gt"] > 0]
    map50 = float(np.mean(valid_aps)) if valid_aps else 0.0
    return {
        "iou_threshold": iou_threshold,
        "map50": round(map50, 4),
        "ap_per_class": ap_per_class,
        "counts": summary_counts,
    }


class KalmanBoxTracker2D:
    """등속도(Constant Velocity) 모델 기반 2D 중심점/크기 칼만 필터 트래커."""

    _next_id = 1

    def __init__(self, bbox_xyxy: Sequence[float], track_id: int | None = None) -> None:
        if track_id is None:
            self.track_id = KalmanBoxTracker2D._next_id
            KalmanBoxTracker2D._next_id += 1
        else:
            self.track_id = track_id

        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)

        # 상태 벡터 x: (4, 1) = [중심x, 중심y, 속도x, 속도y]
        self.x = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float64)
        self.w = w
        self.h = h
        # 상태 전이 행렬 F: dt=1 프레임 등속 이동 모델 (x' = x + vx, y' = y + vy)
        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # 관측 행렬 H: (2, 4), 탐지기에서는 중심 위치 (cx, cy)만 직접 관측
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        # P: 초기 상태 오차 공분산, Q: 프로세스 노이즈, R: 측정 노이즈
        self.P = np.eye(4, dtype=np.float64) * 10.0
        self.Q = np.diag([1.0, 1.0, 2.5, 2.5])
        self.R = np.diag([4.0, 4.0])
        self.age = 0
        self.time_since_update = 0
        self.hits = 1
        self.last_score = 1.0

    def predict(self) -> np.ndarray:
        """이전 상태와 등속 모델로 다음 프레임의 위치와 공분산을 예측합니다."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.get_bbox()

    def update(self, bbox_xyxy: Sequence[float], score: float = 1.0) -> None:
        """관측된 BBox(xyxy)로 칼만 상태(위치·속도·크기 EMA)를 보정합니다."""
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        # 박스 크기(w, h)는 급격한 튐을 줄이기 위해 지수이동평균(EMA, 0.7/0.3)으로 평활화
        self.w = 0.7 * self.w + 0.3 * max(1.0, x2 - x1)
        self.h = 0.7 * self.h + 0.3 * max(1.0, y2 - y1)
        z = np.array([[cx], [cy]], dtype=np.float64)
        y = z - self.H @ self.x  # 혁신(잔차): 관측값 - 예측값
        s = self.H @ self.P @ self.H.T + self.R  # 잔차 공분산
        k = self.P @ self.H.T @ np.linalg.inv(s)  # 칼만 이득(Kalman Gain)
        self.x = self.x + k @ y
        self.P = (np.eye(4) - k @ self.H) @ self.P
        self.time_since_update = 0
        self.hits += 1
        self.last_score = float(score)

    def get_bbox(self) -> np.ndarray:
        """내부 상태(cx, cy, w, h)를 외부 표준 [x1, y1, x2, y2] 배열로 변환합니다."""
        cx, cy = float(self.x[0, 0]), float(self.x[1, 0])
        return np.array(
            [cx - self.w / 2.0, cy - self.h / 2.0, cx + self.w / 2.0, cy + self.h / 2.0],
            dtype=np.float64,
        )


def _match_iou(
    track_boxes: np.ndarray,
    det_boxes: np.ndarray,
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """헝가리안 알고리즘으로 비용(1 - IoU)이 최소가 되는 1:1 매칭을 수행합니다."""
    if len(track_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(track_boxes))), list(range(len(det_boxes)))
    iou_mat = compute_iou_matrix(track_boxes, det_boxes)
    row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
    matches: list[tuple[int, int]] = []
    unmatched_tracks = set(range(len(track_boxes)))
    unmatched_dets = set(range(len(det_boxes)))
    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_threshold:
            matches.append((int(r), int(c)))
            unmatched_tracks.discard(int(r))
            unmatched_dets.discard(int(c))
    return matches, sorted(unmatched_tracks), sorted(unmatched_dets)


class MinimalSORT:
    """Kalman Filter + Hungarian Algorithm 기반 최소 기능 SORT 트래커."""

    def __init__(
        self, iou_threshold: float = 0.25, max_age: int = 5, min_score: float = 0.45
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age  # 미관측 상태로 트랙을 유지할 최대 프레임 수
        self.min_score = min_score  # 이 신뢰도 미만의 탐지는 버림 (가림 구간 ID 손실 원인)
        self.trackers: list[KalmanBoxTracker2D] = []
        self._next_id = 1

    def update(self, dets_xyxy: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
        keep = [i for i, sc in enumerate(scores) if float(sc) >= self.min_score]
        det_boxes = (
            np.asarray(dets_xyxy, dtype=np.float64).reshape(-1, 4)[keep]
            if keep
            else np.empty((0, 4))
        )
        det_scores = np.asarray(scores, dtype=np.float64)[keep] if keep else np.empty((0,))

        pred_boxes = (
            np.array([t.predict() for t in self.trackers]) if self.trackers else np.empty((0, 4))
        )
        matches, _, unmatched_dets = _match_iou(pred_boxes, det_boxes, self.iou_threshold)

        for t_idx, d_idx in matches:
            self.trackers[t_idx].update(det_boxes[d_idx], float(det_scores[d_idx]))
        for d_idx in unmatched_dets:
            trk = KalmanBoxTracker2D(det_boxes[d_idx], track_id=self._next_id)
            trk.last_score = float(det_scores[d_idx])
            self._next_id += 1
            self.trackers.append(trk)

        # max_age를 초과해 갱신되지 않은 오래된 트랙 제거
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return [
            {"track_id": t.track_id, "bbox": t.get_bbox().tolist(), "score": t.last_score}
            for t in self.trackers
            if t.time_since_update == 0
        ]


class MinimalByteTrack:
    """고신뢰/저신뢰 2단계 매칭을 수행하는 최소 기능 ByteTrack 트래커."""

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        iou_threshold: float = 0.25,
        max_age: int = 10,
    ) -> None:
        self.high_thresh = high_thresh  # 1단계 매칭 기준(고신뢰 탐지)
        self.low_thresh = low_thresh  # 2단계 매칭 하한(저신뢰 탐지 보존)
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.trackers: list[KalmanBoxTracker2D] = []
        self._next_id = 1

    def update(self, dets_xyxy: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
        b = np.asarray(dets_xyxy, dtype=np.float64).reshape(-1, 4)
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        high_idx = np.where(s >= self.high_thresh)[0]
        low_idx = np.where((s >= self.low_thresh) & (s < self.high_thresh))[0]

        pred_boxes = (
            np.array([t.predict() for t in self.trackers]) if self.trackers else np.empty((0, 4))
        )

        # 1단계: 고신뢰 탐지 매칭
        m1, unmatched_t1, unmatched_h = _match_iou(pred_boxes, b[high_idx], self.iou_threshold)
        for t_idx, h_pos in m1:
            di = int(high_idx[h_pos])
            self.trackers[t_idx].update(b[di], float(s[di]))

        # 2단계: 미매칭 트랙을 저신뢰 탐지와 추가 매칭 (가림 상황 ID 유지)
        if unmatched_t1 and len(low_idx) > 0:
            rem_pred = pred_boxes[unmatched_t1]
            m2, _, _ = _match_iou(rem_pred, b[low_idx], self.iou_threshold)
            for r_pos, l_pos in m2:
                t_idx = unmatched_t1[r_pos]
                di = int(low_idx[l_pos])
                self.trackers[t_idx].update(b[di], float(s[di]))

        # 미매칭 고신뢰 탐지만 신규 트랙 생성 (저신뢰 노이즈가 새 ID를 만들지 않도록 차단)
        for h_pos in unmatched_h:
            di = int(high_idx[h_pos])
            trk = KalmanBoxTracker2D(b[di], track_id=self._next_id)
            trk.last_score = float(s[di])
            self._next_id += 1
            self.trackers.append(trk)

        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return [
            {"track_id": t.track_id, "bbox": t.get_bbox().tolist(), "score": t.last_score}
            for t in self.trackers
            if t.time_since_update == 0
        ]
