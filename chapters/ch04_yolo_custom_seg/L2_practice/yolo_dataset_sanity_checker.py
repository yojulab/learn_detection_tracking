"""Ch04.L2 YOLO 데이터셋 무결성 검사기 — 누락 라벨, [0, 1] 정규화 범위, 클래스 분포 점검."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data


def check_yolo_dataset(dataset_root: Path) -> dict[str, Any]:
    """YOLO 탐지 데이터셋의 train/val 이미지·라벨 정합성과 좌표 범위를 검사합니다."""
    yaml_path = dataset_root / "data.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    valid_classes = (
        set(int(k) for k in names.keys()) if isinstance(names, dict) else set(range(len(names)))
    )

    missing_labels: list[str] = []
    range_errors: list[str] = []
    class_errors: list[str] = []
    class_counts: Counter[int] = Counter()
    total_images = 0
    total_boxes = 0

    for split in ("train", "val"):
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        total_images += len(imgs)
        for img_path in imgs:
            # 이미지 파일명(stem)과 동일한 .txt 라벨 파일이 labels/<split>/ 아래에 있어야 함
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels.append(f"{split}/{lbl_path.name}")
                continue
            for line_no, raw in enumerate(
                lbl_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                # YOLO 탐지 라벨 1행 표준 형식: <class_id> <cx> <cy> <w> <h>
                if len(parts) < 5:
                    range_errors.append(
                        f"{split}/{lbl_path.name}:{line_no} token_count={len(parts)}"
                    )
                    continue
                cid = int(parts[0])
                coords = [float(v) for v in parts[1:5]]
                if cid not in valid_classes:
                    class_errors.append(f"{split}/{lbl_path.name}:{line_no} invalid_class={cid}")
                # 정규화된 YOLO xywh 좌표는 반드시 [0.0, 1.0] 범위 안이어야 함
                if not all(0.0 <= v <= 1.0 for v in coords):
                    range_errors.append(f"{split}/{lbl_path.name}:{line_no} out_of_range={coords}")
                class_counts[cid] += 1
                total_boxes += 1

    passed = not (missing_labels or range_errors or class_errors)
    return {
        "dataset_root": str(dataset_root),
        "passed": passed,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "class_counts": {str(k): v for k, v in sorted(class_counts.items())},
        "missing_labels": missing_labels,
        "range_errors": range_errors,
        "class_errors": class_errors,
    }


def main() -> None:
    ensure_dummy_data()
    ds_root = DUMMY_DIR / "yolo_mini_dataset"
    report = check_yolo_dataset(ds_root)
    out_path = OUTPUT_DIR / "ch04_dataset_sanity_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[Ch04-L2] 무결성 리포트 저장 완료: {out_path}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
