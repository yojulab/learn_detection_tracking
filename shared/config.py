"""learn_detection_tracking 전역 설정 및 경로 상수.

실행 환경(로컬/Docker/CI)에 관계없이 동일한 경로 구조, 재현 가능한 시드,
오프라인 안전 디바이스 폴백(CUDA -> CPU), MLflow SQLite URI를 제공합니다.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

# GUI 디스플레이가 없는 서버/컨테이너 환경에서도 Matplotlib 저장이 실패하지 않도록 설정
os.environ.setdefault("MPLBACKEND", "Agg")

# 저장소 루트 기준 핵심 디렉터리 경로 (환경변수 DATA_DIR, OUTPUT_DIR로 재정의 가능)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DUMMY_DIR = Path(os.getenv("DATA_DIR", str(DATA_DIR / "generated")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(REPO_ROOT / "output")))
MLFLOW_DIR = OUTPUT_DIR / "mlflow"
# 산출물 저장 폴더는 모듈 import 시점에 미리 생성해 FileNotFoundError를 예방
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """random, NumPy, PyTorch 시드를 고정합니다."""
    # 파이썬 기본 random, NumPy 난수, PyTorch CPU/GPU 난수를 모두 동일 시드로 맞춤
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """가용 디바이스를 반환합니다 (CUDA 없으면 CPU 자동 폴백)."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    # GPU가 없거나 비활성화된 환경에서는 안전하게 CPU로 폴백
    return torch.device("cpu")


def get_mlflow_sqlite_uri() -> tuple[str, str]:
    """MLflow 3.x 호환 SQLite tracking URI 및 artifact_location URI를 반환합니다."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = MLFLOW_DIR / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    # Windows/POSIX 경로 차이를 피하기 위해 as_posix()로 슬래시(/) 경로를 통일
    db_path = (MLFLOW_DIR / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}", artifacts.resolve().as_uri()


def ensure_dummy_data() -> Path:
    """더미 영상·라벨·YOLO 미니 데이터셋이 없으면 자동 생성합니다."""
    # 핵심 대표 산출물 2개(MOT 영상, YOLO data.yaml)가 모두 존재할 때만 생성을 건너뜀
    marker = DUMMY_DIR / "logistics_mot.mp4"
    yaml_marker = DUMMY_DIR / "yolo_mini_dataset" / "data.yaml"
    if not (marker.exists() and yaml_marker.exists()):
        gen_script = DATA_DIR / "generate_dummy_video.py"
        if gen_script.exists():
            # 현재 인터프리터(sys.executable)로 생성기를 호출해 의존성 환경을 일치시킴
            subprocess.run([sys.executable, str(gen_script)], cwd=str(REPO_ROOT), check=True)
    return DUMMY_DIR
