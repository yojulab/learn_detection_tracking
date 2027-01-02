# %% [markdown]
# # Ch01.L1-01 CNN vs ViT 아키텍처 개요
# 합성곱 신경망(ResNet/MobileNet)과 Vision Transformer(ViT)의
# 구조적 차이(지역 수용영역 vs 패치 어텐션) 및 파라미터 수를 오프라인에서 비교합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


# %%
def count_parameters(model: nn.Module) -> tuple[int, int]:
    """전체 파라미터 수와 학습 가능 파라미터 수를 반환합니다."""
    total = sum(p.numel() for p in model.parameters())
    # requires_grad=True인 텐서만 역전파(옵티마이저) 업데이트 대상
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main() -> None:
    # 재현성을 위한 시드 고정 및 오프라인 환경 안전 CPU 디바이스 선택
    set_seed(42)
    device = get_device("cpu")
    # CNN 표준 입력 텐서 형상: (Batch=1, Channel=3, Height=128, Width=128), dtype=float32
    x_cnn = torch.randn(1, 3, 128, 128, device=device)

    specs = [
        ("CNN (ResNet-18)", lambda: load_torchvision_or_timm_backbone("resnet18", False, 4), x_cnn),
        (
            "CNN (MobileNetV3-S)",
            lambda: load_torchvision_or_timm_backbone("mobilenet_v3_small", False, 4),
            x_cnn,
        ),
        # ViT는 패치 크기(16)로 정확히 나누어떨어지는 64x64 입력 텐서 사용
        (
            "ViT (Tiny Patch16)",
            lambda: _build_tiny_vit(num_classes=4),
            torch.randn(1, 3, 64, 64, device=device),
        ),
    ]

    print(f"[Ch01-01] device={device} | CNN vs ViT 오프라인 구조 비교")
    print("-" * 72)
    print(f"{'Model':<22} {'Input':<14} {'Output':<12} {'Params (M)':>12}")
    print("-" * 72)
    for label, factory, sample in specs:
        model = factory().to(device).eval()
        # 추론/구조 검증 단계에서는 기울기 그래프를 끄고 메모리와 연산을 절약
        with torch.no_grad():
            logits = model(sample)
        total, _ = count_parameters(model)
        in_shape = "x".join(str(d) for d in sample.shape[1:])
        out_shape = str(tuple(logits.shape))
        print(f"{label:<22} {in_shape:<14} {out_shape:<12} {total / 1e6:>12.3f}")

    # 패치 임베딩 개념 데모: Conv2d(kernel=16, stride=16)로 64x64를 겹침 없는 16개 패치로 분할
    # 출력 (1, 64, 4, 4) -> flatten(2) -> (1, 64, 16) -> transpose -> (1, 16, 64) 토큰 시퀀스
    patch_embed = nn.Conv2d(3, 64, kernel_size=16, stride=16)
    tokens = patch_embed(torch.randn(1, 3, 64, 64)).flatten(2).transpose(1, 2)
    print(
        f"\n[Patch Embedding] 64x64 -> patch_size=16 -> token sequence shape={tuple(tokens.shape)}"
    )


def _build_tiny_vit(num_classes: int = 4) -> nn.Module:
    # 네트워크 다운로드 없이 즉시 실행 가능한 초경량 2층 ViT 구성
    from transformers import ViTConfig, ViTForImageClassification

    cfg = ViTConfig(
        image_size=64,
        patch_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=64,
        intermediate_size=128,
        num_labels=num_classes,
    )
    wrapper = ViTForImageClassification(cfg)

    class _LogitsOnly(nn.Module):
        # HF 모델의 SequenceClassifierOutput 객체 대신 순수 logits 텐서만 반환하는 래퍼
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).logits

    return _LogitsOnly(wrapper)


# %%
if __name__ == "__main__":
    main()
