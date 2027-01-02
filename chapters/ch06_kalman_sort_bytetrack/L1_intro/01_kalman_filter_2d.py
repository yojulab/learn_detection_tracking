# %% [markdown]
# # 01. 2D 칼만 필터(Kalman Filter) 예측/보정 스무딩
#
# 노이즈가 섞인 2D 중심점 관측치에 등속도(Constant Velocity) 모델 기반
# `KalmanBoxTracker2D`의 predict/update 루프를 적용하고 참값(GT), 관측치, 추정치 궤적을 비교합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import KalmanBoxTracker2D


# %%
def simulate_noisy_trajectory(n_steps: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """직선+사인 곡선 궤적과 가우시안 노이즈가 추가된 관측 좌표를 생성합니다."""
    rng = np.random.default_rng(42)
    t = np.arange(n_steps, dtype=np.float64)
    gt_x = 30.0 + t * 5.0
    gt_y = 120.0 + np.sin(t / 5.0) * 28.0
    noisy_x = gt_x + rng.normal(0.0, 6.5, size=n_steps)
    noisy_y = gt_y + rng.normal(0.0, 6.5, size=n_steps)
    gt = np.stack([gt_x, gt_y], axis=1)
    obs = np.stack([noisy_x, noisy_y], axis=1)
    return gt, obs


# %%
def run_kalman_smoothing() -> Path:
    """KalmanBoxTracker2D로 2D 노이즈 좌표를 평활화하고 RMSE 및 플롯을 저장합니다."""
    set_seed(42)
    ensure_dummy_data()
    out_dir = OUTPUT_DIR / "ch06"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_plot = out_dir / "01_kalman_smoothing.png"

    gt, obs = simulate_noisy_trajectory(n_steps=40)
    half_w, half_h = 18.0, 22.0
    # 초기 관측 중심점(obs[0]) 주변에 xyxy 박스를 구성해 칼만 트래커 초기화
    tracker = KalmanBoxTracker2D(
        [obs[0, 0] - half_w, obs[0, 1] - half_h, obs[0, 0] + half_w, obs[0, 1] + half_h],
        track_id=1,
    )

    est_pts = [obs[0]]
    pred_pts = [obs[0]]
    for i in range(1, len(obs)):
        # 1) Predict: 이전 속도 모델로 현재 프레임 위치 사전 예측
        pred_box = tracker.predict()
        pred_pts.append([(pred_box[0] + pred_box[2]) / 2.0, (pred_box[1] + pred_box[3]) / 2.0])
        # 2) Update: 노이즈 섞인 관측치(obs[i])와 칼만 이득(K)을 이용해 상태 보정
        ox, oy = obs[i]
        tracker.update([ox - half_w, oy - half_h, ox + half_w, oy + half_h], score=0.9)
        upd_box = tracker.get_bbox()
        est_pts.append([(upd_box[0] + upd_box[2]) / 2.0, (upd_box[1] + upd_box[3]) / 2.0])

    # 유클리드 위치 오차 RMSE 비교 (관측 노이즈 대비 칼만 보정 후 오차 감소 확인)
    pred_arr = np.asarray(pred_pts)
    est_arr = np.asarray(est_pts)
    obs_rmse = float(np.sqrt(np.mean(np.sum((obs - gt) ** 2, axis=1))))
    est_rmse = float(np.sqrt(np.mean(np.sum((est_arr - gt) ** 2, axis=1))))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(gt[:, 0], gt[:, 1], "k-", linewidth=2.0, label="Ground Truth")
    ax1.scatter(
        obs[:, 0],
        obs[:, 1],
        c="#e67e22",
        s=24,
        alpha=0.75,
        label=f"Noisy Obs (RMSE={obs_rmse:.2f})",
    )
    ax1.plot(pred_arr[:, 0], pred_arr[:, 1], "--", color="#7f8c8d", alpha=0.7, label="Predict Step")
    ax1.plot(
        est_arr[:, 0],
        est_arr[:, 1],
        "-",
        color="#2980b9",
        linewidth=2.2,
        label=f"KF Update ({est_rmse:.2f})",
    )
    ax1.set_title("2D Trajectory Smoothing")
    ax1.set_xlabel("X (px)")
    ax1.set_ylabel("Y (px)")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    steps = np.arange(len(gt))
    ax2.plot(steps, np.linalg.norm(obs - gt, axis=1), color="#e67e22", alpha=0.8, label="Obs Error")
    ax2.plot(
        steps,
        np.linalg.norm(est_arr - gt, axis=1),
        color="#2980b9",
        linewidth=2.0,
        label="KF Error",
    )
    ax2.set_title("Position Error Over Time")
    ax2.set_xlabel("Frame Step")
    ax2.set_ylabel("Euclidean Error (px)")
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Ch06-01 Kalman Filter 2D Predict/Update Smoothing", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out_plot, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"[ch06/01] Obs RMSE={obs_rmse:.2f}px -> KF RMSE={est_rmse:.2f}px | saved: {out_plot}")
    return out_plot


# %%
if __name__ == "__main__":
    run_kalman_smoothing()
