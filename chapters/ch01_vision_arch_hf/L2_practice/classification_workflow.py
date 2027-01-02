"""Ch01.L2 이미지 분류 표준 워크플로우 (load -> preprocess -> infer -> Top-K JSON)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone

CLASS_NAMES = ["normal", "scratch", "dent", "stain"]


def load_or_create_image(path: Path | None = None, size: int = 128) -> Image.Image:
    """입력 이미지 파일이 있으면 로드하고, 없으면 합성 RGB 이미지를 생성합니다."""
    if path is not None and path.exists():
        return Image.open(path).convert("RGB")
    rng = np.random.default_rng(7)
    arr = rng.integers(120, 190, size=(size, size, 3), dtype=np.uint8)
    arr[40:88, 50:78] = np.array([35, 35, 180], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def build_preprocess(img_size: int = 128) -> transforms.Compose:
    """ImageNet 정규화 기반 표준 전처리 파이프라인을 반환합니다."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            # HWC uint8 [0, 255] -> CHW float32 [0.0, 1.0] 텐서 변환
            transforms.ToTensor(),
            # 사전학습 백본(ImageNet)의 채널별 평균·표준편차로 분포 정렬
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def predict_topk(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    class_names: list[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """단일 배치 텐서에 대해 Softmax Top-K 결과를 반환합니다."""
    model.eval()
    with torch.no_grad():
        # tensor: (1, 3, H, W) -> logits: (1, num_classes) -> 확률 분포 (num_classes,)
        probs = torch.softmax(model(tensor), dim=-1)[0]
    k = min(top_k, len(class_names))
    values, indices = torch.topk(probs, k=k)
    return [
        {
            "rank": rank,
            "class_id": int(idx.item()),
            "label": class_names[int(idx.item())],
            "score": round(float(val.item()), 4),
        }
        for rank, (val, idx) in enumerate(zip(values, indices), start=1)
    ]


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    img = load_or_create_image(path=None, size=128)
    preprocess = build_preprocess(img_size=128)
    # unsqueeze(0)으로 배치 차원을 추가해 (C, H, W) -> (1, C, H, W) 형상으로 맞춤
    batch = preprocess(img).unsqueeze(0).to(device)

    model = load_torchvision_or_timm_backbone(
        "resnet18", pretrained=False, num_classes=len(CLASS_NAMES)
    )
    model.to(device)
    topk = predict_topk(model, batch, CLASS_NAMES, top_k=3)

    # Downstream 서비스 연동을 위한 구조화된 Top-K JSON 리포트
    payload = {
        "model": "resnet18",
        "pretrained": False,
        "image_size": list(img.size),
        "tensor_shape": list(batch.shape),
        "top_k": topk,
    }
    out_path = OUTPUT_DIR / "ch01_classification_topk.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Ch01-L2] Top-K JSON 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
