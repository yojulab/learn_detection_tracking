# %% [markdown]
# # Ch02.L1-02 Layer Unfreezing (점진적 계층 해제)
# ResNet-18의 상위 블록(`layer4`)과 분류 헤드(`fc`)를 단계적으로 해제하면서
# 학습 가능한 파라미터 비율과 기울기 전파 범위를 비교합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


# %%
def apply_unfreeze_stage(model: nn.Module, unfrozen_prefixes: tuple[str, ...]) -> tuple[int, int]:
    """지정된 접두사 레이어만 학습 가능하게 설정하고 (전체, 학습가능) 파라미터 수를 반환합니다."""
    # 상위 레이어부터 순차 해제해 도메인 적응력과 과적합 방지 사이의 균형을 조절
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(prefix) for prefix in unfrozen_prefixes)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main() -> None:
    set_seed(42)
    model = load_torchvision_or_timm_backbone("resnet18", pretrained=False, num_classes=4)

    # 점진적 Unfreezing 단계 정의: 빈 문자열("")은 모든 파라미터 해제(Full Fine-tuning)
    stages = [
        ("Stage 1: head only", ("fc.",)),
        ("Stage 2: layer4 + head", ("layer4.", "fc.")),
        ("Stage 3: layer3 + layer4 + head", ("layer3.", "layer4.", "fc.")),
        ("Stage 4: full fine-tuning", ("",)),
    ]

    print("[Ch02-02] 점진적 Unfreezing 단계별 학습 가능 파라미터 비교:")
    print("-" * 68)
    print(f"{'Stage':<34} {'Trainable':>12} {'Ratio (%)':>12}")
    print("-" * 68)
    for label, prefixes in stages:
        total, trainable = apply_unfreeze_stage(model, prefixes)
        print(f"{label:<34} {trainable:>12,} {trainable / total * 100:>11.2f}%")


# %%
if __name__ == "__main__":
    main()
