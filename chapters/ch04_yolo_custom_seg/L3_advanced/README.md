# Ch.04 / L3_advanced — YOLO-Seg vs RT-DETR 비교

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_yolo_custom_seg.md](../../../docs/ch04_yolo_custom_seg.md)

단일 단계 CNN 탐지/분할 모델(`yolo11n-seg`)과 End-to-End Transformer 탐지기(`rtdetr-l`)의 파라미터 규모와 CPU 추론 지연을 비교합니다.

- **L3 단계의 필요성**: `L2_practice`의 표준 박스 탐지(YOLO)는 비정형 결함 면적 측정과 밀집 객체 NMS 오삭제에 한계가 있습니다. 운영 요건에 맞는 분할·트랜스포머 대안을 정량 비교합니다.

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
| [yolo_seg_and_rtdetr_compare.py](./yolo_seg_and_rtdetr_compare.py) | `yolo11n-seg` vs `rtdetr-l` 프로파일링 — 박스 한계·NMS 병목 해소(단, RT-DETR 연산량 큼·프레임 간 ID 부재 → Ch.5 비디오 MOT) | `output/ch04_seg_vs_rtdetr.json` |
