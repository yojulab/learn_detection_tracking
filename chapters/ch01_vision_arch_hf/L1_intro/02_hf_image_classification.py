# %% [markdown]
# # Ch01.L1-02 Hugging Face 이미지 분류 파이프라인
# `shared.model_hub.build_hf_classification_pipeline()`을 활용해
# 네트워크 없이 오프라인 안전하게 초경량 ViT 분류 추론을 수행합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import set_seed
from shared.model_hub import build_hf_classification_pipeline


# %%
def make_synthetic_defect_image(size: int = 64) -> Image.Image:
    """결함 시나리오를 모사한 합성 RGB 이미지를 생성합니다."""
    rng = np.random.default_rng(42)
    # PIL RGB 입력 규격: (H, W, 3) uint8, 픽셀 값 범위 [0, 255]
    arr = rng.integers(170, 210, size=(size, size, 3), dtype=np.uint8)
    # 중앙에 어두운 가로 스크래치 결함 라인 추가
    arr[28:32, 12:52] = np.array([40, 45, 50], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main() -> None:
    set_seed(42)
    # hub_model=None이면 네트워크 호출 없이 오프라인 초경량 ViT 파이프라인을 생성
    clf = build_hf_classification_pipeline(hub_model=None, num_labels=4)
    img = make_synthetic_defect_image(size=64)

    # top_k=4로 4개 클래스 전체의 Softmax 확률 분포를 내림차순으로 확인
    preds = clf(img, top_k=4)
    print("[Ch01-02] Hugging Face Image Classification 결과 (오프라인 경량 ViT):")
    for rank, item in enumerate(preds, start=1):
        print(f"  {rank}. label={item['label']:<10} score={item['score']:.4f}")


# %%
if __name__ == "__main__":
    main()
