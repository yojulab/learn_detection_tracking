"""Ch02.L2 Freeze 스케줄 벤치마크 — Frozen vs Partial Unfreeze vs Full Fine-tuning."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


def _make_dataset(n_samples: int = 24, num_classes: int = 4, img_size: int = 64) -> DataLoader:
    x = torch.randn(n_samples, 3, img_size, img_size) * 0.4
    y = torch.arange(n_samples) % num_classes
    for i in range(n_samples):
        x[i, int(y[i]) % 3] += 0.5
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True)


def run_mode(
    mode: str,
    unfreeze_prefixes: tuple[str, ...],
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """단일 Freeze 전략으로 1 Epoch CPU 학습을 수행하고 속도/손실/파라미터를 반환합니다."""
    # 세 전략을 공정하게 비교하기 위해 매 실행마다 동일 시드로 모델 가중치 초기화
    set_seed(42)
    model = load_torchvision_or_timm_backbone(
        "resnet18", pretrained=False, num_classes=4
    ).to(device)
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in unfreeze_prefixes)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    model.train()
    loss_sum, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item()) * len(yb)
        count += len(yb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mode": mode,
        "trainable_params": trainable,
        "trainable_ratio_pct": round(trainable / total * 100.0, 2),
        "epoch_loss": round(loss_sum / max(1, count), 4),
        "elapsed_ms_cpu": round(elapsed_ms, 2),
    }


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    loader = _make_dataset(n_samples=24, num_classes=4, img_size=64)

    # 동결 범위(Head만 vs 상위 블록 일부 vs 전체)에 따른 학습 비용/손실 트레이드오프 비교
    configs = [
        ("frozen_head_only", ("fc.",)),
        ("partial_layer4_head", ("layer4.", "fc.")),
        ("full_finetune", ("",)),
    ]
    rows: list[dict[str, Any]] = []
    print("[Ch02-L2] Freeze 스케줄 벤치마크 (ResNet-18, 1 epoch, CPU)")
    print("-" * 72)
    print(f"{'Mode':<22} {'Trainable':>12} {'Ratio (%)':>10} {'Loss':>8} {'Time (ms)':>11}")
    print("-" * 72)
    for mode, prefixes in configs:
        res = run_mode(mode, prefixes, loader, device)
        rows.append(res)
        print(
            f"{res['mode']:<22} {res['trainable_params']:>12,} "
            f"{res['trainable_ratio_pct']:>10.2f} {res['epoch_loss']:>8.4f} "
            f"{res['elapsed_ms_cpu']:>11.2f}"
        )

    # 전략별 학습 가능 비율·손실·CPU 소요시간 JSON 리포트 저장
    out_path = OUTPUT_DIR / "ch02_freeze_schedule_benchmark.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n[Ch02-L2] 벤치마크 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
