"""Book 3 (learn_detection_tracking) 공통 모듈 패키지."""

from shared.config import (
    DATA_DIR,
    DUMMY_DIR,
    MLFLOW_DIR,
    OUTPUT_DIR,
    REPO_ROOT,
    ensure_dummy_data,
    get_device,
    get_mlflow_sqlite_uri,
    set_seed,
)
from shared.draw_utils import (
    bgr_to_rgb,
    draw_detection_boxes,
    draw_line_zone,
    draw_polygon_zone,
    draw_tracks_and_trajectories,
    save_comparison_grid,
)
from shared.metrics_core import (
    KalmanBoxTracker2D,
    MinimalByteTrack,
    MinimalSORT,
    compute_iou_matrix,
    compute_iou_xyxy,
    compute_pr_ap,
    evaluate_map50,
    nms_numpy,
)

__all__ = [
    "REPO_ROOT",
    "DATA_DIR",
    "DUMMY_DIR",
    "OUTPUT_DIR",
    "MLFLOW_DIR",
    "set_seed",
    "get_device",
    "get_mlflow_sqlite_uri",
    "ensure_dummy_data",
    "bgr_to_rgb",
    "draw_detection_boxes",
    "draw_tracks_and_trajectories",
    "draw_polygon_zone",
    "draw_line_zone",
    "save_comparison_grid",
    "compute_iou_xyxy",
    "compute_iou_matrix",
    "nms_numpy",
    "compute_pr_ap",
    "evaluate_map50",
    "KalmanBoxTracker2D",
    "MinimalSORT",
    "MinimalByteTrack",
]
