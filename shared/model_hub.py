"""learn_detection_tracking 경량/오프라인 안전 모델 로더 허브.

네트워크가 없는 환경이나 CI에서도 즉시 실행할 수 있도록
사전학습 가중치 다운로드 실패 시 랜덤 초기화 초경량 모델로 자동 폴백합니다.
"""

from __future__ import annotations

from typing import Any

import timm
import torchvision.models as tv_models
from transformers import (
    ViTConfig,
    ViTForImageClassification,
    ViTImageProcessor,
    YolosConfig,
    YolosForObjectDetection,
    YolosImageProcessor,
    pipeline,
)


def load_torchvision_or_timm_backbone(
    name: str = "resnet18",
    pretrained: bool = False,
    num_classes: int = 4,
) -> Any:
    """torchvision 또는 timm 대표 백본을 로드합니다 (오프라인 시 pretrained=False 폴백)."""
    try:
        if name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            model = tv_models.resnet18(weights=weights)
            # 분류기 마지막 Linear 출력 차원을 과제 클래스 수(num_classes)로 교체
            model.fc = __import__("torch").nn.Linear(model.fc.in_features, num_classes)
            return model
        if name == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            model = tv_models.mobilenet_v3_small(weights=weights)
            # MobileNetV3는 classifier 시퀀스의 마지막 레이어를 교체해야 함
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = __import__("torch").nn.Linear(in_f, num_classes)
            return model
        # 그 외 백본 이름(예: convnext_tiny, swin_tiny 등)은 timm에서 생성
        return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    except Exception:
        # 오프라인 다운로드 실패 시 가중치 없는 동일 구조로 안전 폴백
        return timm.create_model(name, pretrained=False, num_classes=num_classes)


def build_hf_classification_pipeline(hub_model: str | None = None, num_labels: int = 4) -> Any:
    """Hugging Face image-classification pipeline을 생성합니다 (기본: 초경량 오프라인 ViT)."""
    if hub_model:
        # device=-1은 CPU 추론을 의미 (GPU 의존 없이 재현 가능)
        return pipeline("image-classification", model=hub_model, device=-1)
    # 64x64 입력, 16x16 패치(4x4=16 토큰), 2층 Encoder 초경량 ViT 구성
    cfg = ViTConfig(
        image_size=64,
        patch_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=64,
        intermediate_size=128,
        num_labels=num_labels,
        id2label={0: "normal", 1: "scratch", 2: "dent", 3: "stain"},
        label2id={"normal": 0, "scratch": 1, "dent": 2, "stain": 3},
    )
    model = ViTForImageClassification(cfg)
    processor = ViTImageProcessor(
        size={"height": 64, "width": 64}, do_normalize=True, do_rescale=True
    )
    return pipeline("image-classification", model=model, image_processor=processor, device=-1)


def build_hf_detection_pipeline(hub_model: str | None = None, num_labels: int = 3) -> Any:
    """Hugging Face object-detection pipeline을 생성합니다 (기본: 초경량 오프라인 YOLOS)."""
    if hub_model:
        return pipeline("object-detection", model=hub_model, device=-1)
    # YOLOS는 이미지 패치와 num_detection_tokens를 함께 Transformer에 넣어 박스/클래스를 예측
    cfg = YolosConfig(
        image_size=[64, 64],
        patch_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=64,
        intermediate_size=128,
        num_detection_tokens=10,
        num_labels=num_labels,
        id2label={0: "worker", 1: "pallet", 2: "box"},
        label2id={"worker": 0, "pallet": 1, "box": 2},
    )
    model = YolosForObjectDetection(cfg)
    processor = YolosImageProcessor(size={"shortest_edge": 64, "longest_edge": 64}, do_pad=False)
    return pipeline("object-detection", model=model, image_processor=processor, device=-1)


def load_yolo_model(task: str = "detect", weights: str | None = None) -> Any:
    """Ultralytics YOLO / YOLO-Seg / RT-DETR 모델을 오프라인 안전하게 로드합니다."""
    from ultralytics import RTDETR, YOLO

    # 사전학습 가중치 경로가 주어지면 직접 로드, 없으면 아키텍처 yaml로 오프라인 초기화
    if weights:
        return RTDETR(weights) if task == "rtdetr" else YOLO(weights)
    if task == "seg":
        return YOLO("yolo11n-seg.yaml")
    if task == "rtdetr":
        return RTDETR("rtdetr-l.yaml")
    return YOLO("yolo11n.yaml")
