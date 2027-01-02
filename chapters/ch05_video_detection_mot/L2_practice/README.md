# Chapter 05 — L2_practice (실습)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch05_video_detection_mot.md](../../../docs/ch05_video_detection_mot.md)

`frame_detections.json`과 합성 중복 후보 박스를 대상으로 `conf`/`iou` 임계값 조합의 박스 수, 가림 구간 재현율, 후처리 지연시간(ms/FPS)을 정량 프로파일링합니다.

## 1. 프로파일링 구조

```mermaid
flowchart LR
    D["frame_detections.json"] --> P["threshold_fps_profiler.py"]
    P --> C["ch05_threshold_profile.csv"]
    P --> M["ch05_threshold_profile.md"]
```

## 2. 스크립트 및 산출물

| 항목 | 경로 | 설명 |
| :--- | :--- | :--- |
| 실행 스크립트 | [threshold_fps_profiler.py](./threshold_fps_profiler.py) | `conf` 5단계 × `iou` 3단계 벤치마크 실행 |
| CSV 산출물 | `output/ch05/ch05_threshold_profile.csv` | 조합별 평균 박스 수, 지연시간, FPS |
| Markdown 산출물 | `output/ch05/ch05_threshold_profile.md` | 표 형식 요약 리포트 |

## 3. 실행 방법

```bash
python3 chapters/ch05_video_detection_mot/L2_practice/threshold_fps_profiler.py
```
