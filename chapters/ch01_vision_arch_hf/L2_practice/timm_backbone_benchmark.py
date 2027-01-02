"""Ch01.L2 timm/torchvision 대표 백본 파라미터 수 및 CPU 추론 지연시간 벤치마크."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import timm
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.model_hub import load_torchvision_or_timm_backbone


def _build_backbone(name: str, num_classes: int = 4, img_size: int = 128) -> torch.nn.Module:
    """오프라인 안전(pretrained=False)으로 대표 백본을 생성합니다."""
    if name in ("resnet18", "mobilenet_v3_small"):
        return load_torchvision_or_timm_backbone(name, pretrained=False, num_classes=num_classes)
    # ViT 계열은 위치 임베딩 크기를 입력 해상도(img_size)에 맞춰 생성해야 함
    if name.startswith("vit_"):
        return timm.create_model(name, pretrained=False, num_classes=num_classes, img_size=img_size)
    return timm.create_model(name, pretrained=False, num_classes=num_classes)


def benchmark_model(
    name: str,
    model: torch.nn.Module,
    sample: torch.Tensor,
    warmup: int = 1,
    runs: int = 3,
) -> dict[str, Any]:
    """단일 모델의 파라미터 수와 평균 추론 지연시간(ms)을 측정합니다."""
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        # 워밍업 실행으로 초기 메모리 할당/캐시 오버헤드를 측정치에서 제외
        for _ in range(warmup):
            _ = model(sample)
        # 고해상도 단조 시계(perf_counter)로 순수 순전파 평균 시간(ms) 측정
        t0 = time.perf_counter()
        for _ in range(runs):
            out = model(sample)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    return {
        "model": name,
        "params_m": round(params / 1e6, 3),
        "input_shape": list(sample.shape),
        "output_shape": list(out.shape),
        "latency_ms_cpu": round(elapsed_ms, 2),
    }


def main() -> None:
    set_seed(42)
    device = get_device("cpu")
    img_size = 64
    # 입력 배치 텐서: (B=1, C=3, H=64, W=64) float32
    sample = torch.randn(1, 3, img_size, img_size, device=device)

    # 경량 CNN, 현대적 ConvNeXt, 패치 기반 ViT를 동일 조건에서 비교
    candidates = [
        "resnet18",
        "mobilenet_v3_small",
        "convnext_tiny",
        "vit_tiny_patch16_224",
    ]

    results: list[dict[str, Any]] = []
    print(f"[Ch01-L2] 백본 벤치마크 (device={device}, pretrained=False, img={img_size}x{img_size})")
    print("-" * 68)
    print(f"{'Backbone':<24} {'Params (M)':>12} {'Latency (ms)':>14} {'Output':>14}")
    print("-" * 68)
    for name in candidates:
        model = _build_backbone(name, num_classes=4, img_size=img_size).to(device)
        row = benchmark_model(name, model, sample, warmup=1, runs=3)
        results.append(row)
        print(
            f"{row['model']:<24} {row['params_m']:>12.3f} "
            f"{row['latency_ms_cpu']:>14.2f} {str(tuple(row['output_shape'])):>14}"
        )

    # 백본별 파라미터 수·CPU 지연시간 비교 결과를 JSON으로 저장
    out_path = OUTPUT_DIR / "ch01_backbone_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Ch01-L2] 벤치마크 리포트 저장 완료: {out_path}")


if __name__ == "__main__":
    main()
