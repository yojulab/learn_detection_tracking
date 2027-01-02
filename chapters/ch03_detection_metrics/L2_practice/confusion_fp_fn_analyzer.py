"""Ch03.L2 객체탐지 TP/FP/FN 오류 분석기 — 이미지/클래스별 오탐·미탐 JSON 리포트 생성."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data
from shared.metrics_core import compute_iou_xyxy


def analyze_tp_fp_fn(
    predictions: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """클래스별 TP, FP, FN과 Precision/Recall/F1을 계산하고 오류 목록을 반환합니다."""
    gt_by_cls_img: dict[int, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    pred_by_cls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    classes: set[int] = set()

    for gt in targets:
        cid = int(gt["category_id"])
        classes.add(cid)
        gt_by_cls_img[cid][str(gt["image_id"])].append([float(v) for v in gt["bbox"]])
    for pr in predictions:
        cid = int(pr["category_id"])
        classes.add(cid)
        pred_by_cls[cid].append(pr)

    per_class: dict[str, dict[str, Any]] = {}
    fp_details: list[dict[str, Any]] = []
    fn_details: list[dict[str, Any]] = []

    for cid in sorted(classes):
        preds = sorted(pred_by_cls[cid], key=lambda d: float(d["score"]), reverse=True)
        # 동일 정답(GT) 박스에 2개 이상 예측이 중복 매칭되지 않도록 플래그 배열 관리
        matched = {
            img_id: [False] * len(boxes) for img_id, boxes in gt_by_cls_img[cid].items()
        }
        tp, fp = 0, 0
        for pr in preds:
            img_id = str(pr["image_id"])
            gt_boxes = gt_by_cls_img[cid].get(img_id, [])
            if not gt_boxes:
                # 해당 이미지에 같은 클래스 GT가 전혀 없는 배경 오탐
                fp += 1
                fp_details.append({"reason": "no_gt_in_image", **pr})
                continue
            ious = [compute_iou_xyxy(pr["bbox"], gb) for gb in gt_boxes]
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_threshold and not matched[img_id][best_idx]:
                matched[img_id][best_idx] = True
                tp += 1
            else:
                # 이미 다른 예측이 선점(duplicate_match)했거나 IoU가 기준 미달(low_iou)인 오탐
                fp += 1
                reason = "duplicate_match" if ious[best_idx] >= iou_threshold else "low_iou"
                fp_details.append(
                    {"reason": reason, "best_iou": round(float(ious[best_idx]), 4), **pr}
                )

        # 끝까지 매칭되지 않은 GT 박스는 모두 미탐(FN)으로 집계
        fn = 0
        for img_id, flags in matched.items():
            for g_idx, hit in enumerate(flags):
                if not hit:
                    fn += 1
                    fn_details.append(
                        {
                            "image_id": img_id,
                            "category_id": cid,
                            "bbox": gt_by_cls_img[cid][img_id][g_idx],
                        }
                    )

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        per_class[str(cid)] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "iou_threshold": iou_threshold,
        "per_class": per_class,
        "false_positives": fp_details,
        "false_negatives": fn_details,
    }


def main() -> None:
    # 더미 평가용 JSON이 없으면 자동 생성
    ensure_dummy_data()
    targets = json.loads((DUMMY_DIR / "gt_eval_targets.json").read_text(encoding="utf-8"))
    preds = json.loads((DUMMY_DIR / "gt_eval_preds.json").read_text(encoding="utf-8"))

    # 클래스별 TP/FP/FN과 원인별 오탐/미탐 목록을 JSON 리포트로 저장
    report = analyze_tp_fp_fn(preds, targets, iou_threshold=0.5)
    out_path = OUTPUT_DIR / "ch03_error_breakdown.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"[Ch03-L2] TP/FP/FN 오류 분석 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
