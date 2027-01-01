# %% [markdown]
# # Ch04.L1-03 YOLO 최소 커스텀 학습 (1 Epoch, CPU)
# `yolo_mini_dataset/data.yaml`로 1 Epoch 초경량 학습을 실행해
# 커스텀 학습 루프와 산출물 디렉터리(`output/yolo_runs`)를 확인합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import DUMMY_DIR, OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.model_hub import load_yolo_model


# %%
def main() -> None:
    set_seed(42)
    ensure_dummy_data()
    data_yaml = DUMMY_DIR / "yolo_mini_dataset" / "data.yaml"
    project_dir = OUTPUT_DIR / "yolo_runs"

    model = load_yolo_model("detect")
    results = model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=64,
        batch=4,
        device="cpu",
        workers=0,
        amp=False,
        plots=False,
        verbose=False,
        project=str(project_dir),
        name="ch04_minimal",
        exist_ok=True,
    )
    save_dir = getattr(results, "save_dir", project_dir / "ch04_minimal")
    print(f"[Ch04-03] 1 Epoch CPU 학습 완료 | save_dir={save_dir}")


# %%
if __name__ == "__main__":
    main()
