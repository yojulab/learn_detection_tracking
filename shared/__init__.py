"""learn_detection_tracking 공통 모듈 패키지.

모든 챕터(ch01~ch07)에서 반복 사용하는 설정·시각화·평가지표·트래커 함수를
한곳에서 재내보내기(re-export)하여 import 경로를 단순화합니다.
"""

# 1) 전역 경로 상수, 시드 고정, 디바이스 자동 선택, MLflow URI, 더미 데이터 생성기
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
# 2) OpenCV/Matplotlib 기반 BBox·트랙 ID·궤적·다각형 ROI·카운팅 라인 시각화 헬퍼
from shared.draw_utils import (
    bgr_to_rgb,
    draw_detection_boxes,
    draw_line_zone,
    draw_polygon_zone,
    draw_tracks_and_trajectories,
    save_comparison_grid,
)
# 3) 객체탐지 평가지표(IoU, NMS, PR/AP, mAP@50)와 최소 구현 칼만/SORT/ByteTrack 트래커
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
