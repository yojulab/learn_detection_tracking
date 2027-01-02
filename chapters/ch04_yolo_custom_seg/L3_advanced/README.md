# Ch.04 / L3_advanced — YOLO-Seg vs RT-DETR 비교

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_yolo_custom_seg.md](../../../docs/ch04_yolo_custom_seg.md)

단일 단계 CNN 탐지/분할 모델(`yolo11n-seg`)과 End-to-End Transformer 탐지기(`rtdetr-l`)의 파라미터 규모와 CPU 추론 지연을 비교합니다.

## 1. 비교 구조

```mermaid
flowchart LR
    IMG["합성 128x128 이미지"] --> SEG["YOLO11n-Seg (CNN + Mask Head)"]
    IMG --> DETR["RT-DETR (Transformer Encoder-Decoder)"]
    SEG --> RPT["output/ch04_seg_vs_rtdetr.json"]
    DETR --> RPT
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [yolo_seg_and_rtdetr_compare.py](./yolo_seg_and_rtdetr_compare.py) | `seg` 및 `rtdetr` 파라미터/지연시간 프로파일링 | `output/ch04_seg_vs_rtdetr.json` |
