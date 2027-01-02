# Chapter 05 — L1_intro (입문)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch05_video_detection_mot.md](../../../docs/ch05_video_detection_mot.md)

동영상 프레임 단위 YOLO 추론, 신뢰도/IoU 임계값 스윕, 프레임별 탐지와 영속 ID 추적의 차이를 최소 코드로 실습합니다.

- **L1 단계의 필요성**: `L2_practice`의 정량 FPS 프로파일링 전에 정지 이미지 탐지를 영상 루프로 옮길 때 발생하는 임계값 민감성과 ID 깜빡임을 직관적으로 확인합니다.

## 1. 실행 흐름

```mermaid
flowchart LR
    S1["01_video_yolo_detect.py"] --> S2["02_conf_iou_threshold.py"]
    S2 --> S3["03_detect_vs_track.py"]
```

## 2. 스크립트 목록

| 파일 | 역할 | 주요 산출물 |
| :--- | :--- | :--- |
| [01_video_yolo_detect.py](./01_video_yolo_detect.py) | YOLO 추론·JSON 폴백 기반 MP4/그리드 생성 — 연속 스트림 처리 기본기(단, Stateless라 프레임 간 ID 연결 불가) | `output/ch05/01_video_yolo_out.mp4`, `01_video_yolo_grid.png` |
| [02_conf_iou_threshold.py](./02_conf_iou_threshold.py) | `conf`/`iou` 조합별 NMS 박스 수·가림 유지량 분석 — 고정 기본값 한계 체감(단, 정량 FPS 비교는 `L2` 필요) | `output/ch05/02_conf_iou_sweep.png` |
| [03_detect_vs_track.py](./03_detect_vs_track.py) | 박스 순서 셔플 시 Stateless 탐지 vs `MinimalByteTrack` 비교 — 수량 중복 계수 문제와 ID 필요성 입증(단, 가림·Re-ID 심화는 Ch.6) | `output/ch05/03_detect_vs_track.png` |

## 3. 실행 방법

```bash
python3 chapters/ch05_video_detection_mot/L1_intro/01_video_yolo_detect.py
python3 chapters/ch05_video_detection_mot/L1_intro/02_conf_iou_threshold.py
python3 chapters/ch05_video_detection_mot/L1_intro/03_detect_vs_track.py
```
