"""Book 3 (learn_detection_tracking) 전역 설정 및 경로 상수."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DUMMY_DIR = Path(os.getenv("DATA_DIR", str(DATA_DIR / "generated")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(REPO_ROOT / "output")))
MLFLOW_DIR = OUTPUT_DIR / "mlflow"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """random, NumPy, PyTorch 시드를 고정합니다."""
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
    return torch.device("cpu")


def get_mlflow_sqlite_uri() -> tuple[str, str]:
    """MLflow 3.x 호환 SQLite tracking URI 및 artifact_location URI를 반환합니다."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = MLFLOW_DIR / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    db_path = (MLFLOW_DIR / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}", artifacts.resolve().as_uri()


def ensure_dummy_data() -> Path:
    """더미 영상·라벨·YOLO 미니 데이터셋이 없으면 자동 생성합니다."""
    marker = DUMMY_DIR / "logistics_mot.mp4"
    yaml_marker = DUMMY_DIR / "yolo_mini_dataset" / "data.yaml"
    if not (marker.exists() and yaml_marker.exists()):
        gen_script = DATA_DIR / "generate_dummy_video.py"
        if gen_script.exists():
            subprocess.run([sys.executable, str(gen_script)], cwd=str(REPO_ROOT), check=True)
    return DUMMY_DIR
