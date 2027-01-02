"""Ch03.L2 mAP@50 평가기 — DUMMY_DIR의 GT/예측 JSON을 읽어 클래스별 AP와 mAP@50을 계산합니다."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data
from shared.metrics_core import evaluate_map50


def main() -> None:
    # 더미 데이터(gt_eval_targets.json, gt_eval_preds.json) 자동 보장
    ensure_dummy_data()
    targets_path = DUMMY_DIR / "gt_eval_targets.json"
    preds_path = DUMMY_DIR / "gt_eval_preds.json"

    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    preds = json.loads(preds_path.read_text(encoding="utf-8"))

    # IoU >= 0.5 기준 클래스별 AP@50과 전체 평균 mAP@50을 계산하고 JSON 리포트로 저장
    result = evaluate_map50(preds, targets, iou_threshold=0.5)
    out_path = OUTPUT_DIR / "ch03_map50_report.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"[Ch03-L2] mAP@50 평가 결과 (IoU={result['iou_threshold']}): "
        f"mAP@50={result['map50']:.4f}"
    )
    for cid, ap in result["ap_per_class"].items():
        cnt = result["counts"][cid]
        print(
            f"  class={cid} AP@50={ap:.4f} "
            f"(gt={cnt['gt']}, pred={cnt['pred']}, tp={cnt['tp']}, fp={cnt['fp']})"
        )
    print(f"[Ch03-L2] 리포트 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
