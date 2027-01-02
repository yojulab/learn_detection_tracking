"""Ch02.L3 불균형 데이터셋 대응 WeightedRandomSampler + Class-Weighted CrossEntropy 트레이너.

Hugging Face Trainer 호환 `compute_loss` 패턴과 순수 PyTorch 학습 루프를 모두 보여줍니다.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


def compute_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """역빈도 기반 클래스 가중치 텐서를 계산합니다."""
    # clamp(min=1.0)으로 특정 클래스 샘플이 0개일 때 0으로 나누기 오류를 방지
    counts = torch.bincount(labels, minlength=num_classes).float().clamp(min=1.0)
    # 전체 샘플 수 / (클래스 수 * 클래스 빈도): 소수 클래스에 더 큰 손실 가중치 부여
    weights = counts.sum() / (num_classes * counts)
    return weights


def build_balanced_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    batch_size: int = 8,
) -> tuple[DataLoader, torch.Tensor]:
    """WeightedRandomSampler가 적용된 DataLoader와 클래스 가중치를 반환합니다."""
    class_weights = compute_class_weights(y, num_classes=num_classes)
    # 각 샘플의 추출 확률을 해당 클래스 가중치에 비례하도록 설정 (복원 추출)
    sample_weights = class_weights[y]
    sampler = WeightedRandomSampler(
        weights=sample_weights.double().tolist(),
        num_samples=len(y),
        replacement=True,
    )
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, sampler=sampler), class_weights


class WeightedHFTrainerCompat:
    """HF Trainer.compute_loss() 시그니처를 모사한 가중 손실 래퍼."""

    def __init__(self, class_weights: torch.Tensor) -> None:
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def compute_loss(self, model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        logits = model(inputs["pixel_values"])
        return self.loss_fn(logits, inputs["labels"])


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    num_classes = 3

    # 심각한 클래스 불균형 시나리오: 정상 30개, 스크래치 6개, 찌그러짐 4개
    labels = torch.tensor([0] * 30 + [1] * 6 + [2] * 4, dtype=torch.long)
    # 입력 이미지 텐서: (40, 3, 64, 64) float32
    images = torch.randn(len(labels), 3, 64, 64) * 0.3
    for idx, cls_id in enumerate(labels.tolist()):
        images[idx, cls_id] += 0.6

    orig_dist = dict(sorted(Counter(labels.tolist()).items()))
    loader, class_weights = build_balanced_loader(
        images, labels, num_classes=num_classes, batch_size=8
    )

    model = load_torchvision_or_timm_backbone(
        "resnet18", pretrained=False, num_classes=num_classes
    )
    model.to(device)
    trainer_compat = WeightedHFTrainerCompat(class_weights=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    sampled_counter: Counter[int] = Counter()
    model.train()
    losses: list[float] = []
    for xb, yb in loader:
        sampled_counter.update(yb.tolist())
        optimizer.zero_grad()
        loss = trainer_compat.compute_loss(
            model,
            {"pixel_values": xb.to(device), "labels": yb.to(device)},
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    # 원본 불균형 분포 vs 1 에폭 리샘플링 분포 비교 리포트 저장
    report = {
        "original_distribution": orig_dist,
        "sampled_distribution_1epoch": dict(sorted(sampled_counter.items())),
        "class_weights": [round(float(w), 4) for w in class_weights],
        "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
    }
    out_path = OUTPUT_DIR / "ch02_imbalanced_trainer_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[Ch02-L3] 불균형 학습 리포트 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
