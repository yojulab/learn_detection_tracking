# %% [markdown]
# # Ch02.L1-01 Feature Extraction (백본 동결 전이학습)
# 사전학습 백본의 가중치를 동결(`requires_grad=False`)하고
# 분류 헤드(`fc`)만 학습시키는 가장 기본적인 전이학습 패턴을 확인합니다.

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
def freeze_backbone_only(model: nn.Module, head_attr: str = "fc") -> tuple[int, int]:
    """분류 헤드를 제외한 모든 파라미터를 동결하고 (전체, 학습가능) 파라미터 수를 반환합니다."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(f"{head_attr}.")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    model = load_torchvision_or_timm_backbone("resnet18", pretrained=False, num_classes=4).to(device)
    total, trainable = freeze_backbone_only(model, head_attr="fc")

    print(f"[Ch02-01] Feature Extraction | total={total:,} | trainable={trainable:,} "
          f"({trainable / total * 100:.2f}%)")

    # 헤드 파라미터만 Optimizer에 등록하고 1스텝 업데이트 검증
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 3, 64, 64, device=device)
    y = torch.tensor([0, 1, 2, 3], device=device)

    logits = model(x)
    loss = criterion(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    grad_count = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"[Ch02-01] 1-step loss={loss.item():.4f} | tensors_with_grad={grad_count}")


# %%
if __name__ == "__main__":
    main()
