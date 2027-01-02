# %% [markdown]
# # Ch03.L1-03 Precision-Recall 곡선 및 AP 계산
# 예측 결과의 TP/FP 플래그와 신뢰도를 이용해 Precision-Recall 곡선을 그리고 AP를 계산합니다.

# %%
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR
from shared.metrics_core import compute_pr_ap


# %%
def main() -> None:
    # tp_flags: 1=정탐(TP), 0=오탐(FP), scores: 모델 신뢰도, num_gt: 전체 정답 객체 수
    tp_flags = [1, 1, 0, 1, 0, 1, 0, 1]
    scores = [0.95, 0.90, 0.85, 0.80, 0.72, 0.65, 0.50, 0.42]
    num_gt = 6

    # 신뢰도 내림차순 누적 TP/FP로 Precision·Recall 곡선과 AP(곡선 아래 면적) 계산
    precisions, recalls, ap = compute_pr_ap(tp_flags, scores, num_gt=num_gt)
    print(f"[Ch03-03] num_gt={num_gt} | preds={len(tp_flags)} | AP={ap:.4f}")
    for i, (r, p) in enumerate(zip(recalls, precisions), start=1):
        print(f"  rank={i} Recall={r:.4f} Precision={p:.4f}")

    # PR 곡선을 시각화해 output/ch03_pr_curve.png로 저장 (Agg 백엔드 헤드리스 안전)
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.plot(recalls, precisions, marker="o", linewidth=2, color="#1f77b4", label=f"AP = {ap:.4f}")
    ax.fill_between(recalls, precisions, alpha=0.15, color="#1f77b4")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Ch03-L1)")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()

    out_path = OUTPUT_DIR / "ch03_pr_curve.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[Ch03-03] PR 곡선 저장 완료: {out_path}")


# %%
if __name__ == "__main__":
    main()
