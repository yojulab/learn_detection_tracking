"""Ch02.L2 차별적 학습률(Discriminative LR) 트레이너 — 백본 저학습률 vs 헤드 고학습률."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


def make_synthetic_loader(
    n_samples: int = 32,
    num_classes: int = 4,
    img_size: int = 64,
    batch_size: int = 8,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """클래스별 평균 색상이 다른 초경량 합성 분류 데이터셋 DataLoader를 생성합니다."""
    # 이미지 텐서 형상: (N, 3, H, W) float32
    x = torch.randn(n_samples, 3, img_size, img_size) * 0.35
    y = torch.arange(n_samples) % num_classes
    for i in range(n_samples):
        cls_id = int(y[i].item())
        x[i, cls_id % 3] += 0.6 + 0.1 * cls_id
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


def build_discriminative_optimizer(
    model: nn.Module,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """백본(fc 제외)과 분류 헤드(fc)에 서로 다른 학습률을 부여하는 AdamW를 구성합니다."""
    # 사전학습 지식을 보존하려는 백본은 작은 LR(1e-4), 새로 학습할 헤드는 큰 LR(1e-3) 적용
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("fc."):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
            {"params": head_params, "lr": head_lr, "name": "head"},
        ],
        weight_decay=weight_decay,
    )


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    loader = make_synthetic_loader(n_samples=24, num_classes=4, img_size=64, batch_size=8)

    model = load_torchvision_or_timm_backbone(
        "resnet18", pretrained=False, num_classes=4
    ).to(device)
    optimizer = build_discriminative_optimizer(model, backbone_lr=1e-4, head_lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float | int]] = []
    epochs = 2
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)

        avg_loss = round(total_loss / max(1, total), 4)
        acc = round(correct / max(1, total), 4)
        history.append({"epoch": epoch, "loss": avg_loss, "acc": acc})
        print(
            f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} acc={acc:.4f} "
            f"| lr(backbone)={optimizer.param_groups[0]['lr']:.1e} "
            f"lr(head)={optimizer.param_groups[1]['lr']:.1e}"
        )

    # 에폭별 손실/정확도 추이를 JSON 로그로 저장
    out_path = OUTPUT_DIR / "ch02_discriminative_lr_history.json"
    out_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Ch02-L2] 학습 로그 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
