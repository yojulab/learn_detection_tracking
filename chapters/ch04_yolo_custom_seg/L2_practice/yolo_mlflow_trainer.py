"""Ch04.L2 YOLO 학습 실험 추적 — MLflow SQLite URI 연동 및 파라미터/지표 로깅."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mlflow

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data, get_mlflow_sqlite_uri, set_seed
from shared.model_hub import load_yolo_model


def _extract_numeric_metrics(results: Any) -> dict[str, float]:
    """Ultralytics 학습 결과 객체에서 숫자형 메트릭만 안전하게 추출합니다."""
    raw = getattr(results, "results_dict", None) or {}
    out: dict[str, float] = {}
    for key, val in raw.items():
        if isinstance(val, (int, float)):
            # MLflow 메트릭 키 허용 문자에 맞추기 위해 괄호·슬래시를 치환
            safe_key = str(key).replace("(", "_").replace(")", "").replace("/", "_")
            out[safe_key] = float(val)
    return out


def main() -> None:
    set_seed(42)
    ensure_dummy_data()
    data_yaml = DUMMY_DIR / "yolo_mini_dataset" / "data.yaml"
    # 별도 서버 없이 로컬 SQLite DB(output/mlflow/mlflow.db)에 실험 메타데이터 기록
    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()

    mlflow.set_tracking_uri(tracking_uri)
    exp_name = "det_ch04_yolo_tracking"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_uri)
    mlflow.set_experiment(exp_name)

    params = {
        "model_cfg": "yolo11n.yaml",
        "epochs": 1,
        "imgsz": 64,
        "batch": 4,
        "device": "cpu",
    }

    # run 컨텍스트 내부에서 하이퍼파라미터 -> 학습 -> 메트릭을 한 세트로 로깅
    with mlflow.start_run(run_name="yolo11n_mini_1ep") as run:
        mlflow.log_params(params)
        model = load_yolo_model("detect")
        results = model.train(
            data=str(data_yaml),
            epochs=params["epochs"],
            imgsz=params["imgsz"],
            batch=params["batch"],
            device=params["device"],
            workers=0,
            amp=False,
            plots=False,
            verbose=False,
            project=str(OUTPUT_DIR / "yolo_runs"),
            name="ch04_mlflow",
            exist_ok=True,
        )
        metrics = _extract_numeric_metrics(results)
        if metrics:
            mlflow.log_metrics(metrics)
        else:
            mlflow.log_metric("completed", 1.0)
        print(
            f"[Ch04-L2] MLflow run_id={run.info.run_id} | tracking_uri={tracking_uri} "
            f"| logged_metrics={len(metrics)}"
        )


if __name__ == "__main__":
    main()
