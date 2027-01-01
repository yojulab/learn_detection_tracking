"""Book 3 (learn_detection_tracking) 경량/오프라인 안전 모델 로더 허브."""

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
            model.fc = __import__("torch").nn.Linear(model.fc.in_features, num_classes)
            return model
        if name == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            model = tv_models.mobilenet_v3_small(weights=weights)
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = __import__("torch").nn.Linear(in_f, num_classes)
            return model
        return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    except Exception:
        return timm.create_model(name, pretrained=False, num_classes=num_classes)


def build_hf_classification_pipeline(hub_model: str | None = None, num_labels: int = 4) -> Any:
    """Hugging Face image-classification pipeline을 생성합니다 (기본: 초경량 오프라인 ViT)."""
    if hub_model:
        return pipeline("image-classification", model=hub_model, device=-1)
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
    processor = ViTImageProcessor(size={"height": 64, "width": 64}, do_normalize=True, do_rescale=True)
    return pipeline("image-classification", model=model, image_processor=processor, device=-1)


def build_hf_detection_pipeline(hub_model: str | None = None, num_labels: int = 3) -> Any:
    """Hugging Face object-detection pipeline을 생성합니다 (기본: 초경량 오프라인 YOLOS)."""
    if hub_model:
        return pipeline("object-detection", model=hub_model, device=-1)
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

    if weights:
        return RTDETR(weights) if task == "rtdetr" else YOLO(weights)
    if task == "seg":
        return YOLO("yolo11n-seg.yaml")
    if task == "rtdetr":
        return RTDETR("rtdetr-l.yaml")
    return YOLO("yolo11n.yaml")
