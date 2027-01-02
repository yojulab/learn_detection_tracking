# Chapter 06 — L3_advanced (심화)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_kalman_sort_bytetrack.md](../../../docs/ch06_kalman_sort_bytetrack.md)

Ultralytics 호환 BoT-SORT YAML 설정 생성, 카메라 전역 이동 보정(GMC, 위상 상관 기반) 시연, HSV 히스토그램 기반 Re-ID 코사인 유사도 검증, 그리고 MOTChallenge 포맷 TXT 로그 출력을 다룹니다.

- **L3 단계의 필요성**: `L2_practice`의 ByteTrack은 고정 카메라·단기 가림에 강하지만, 카메라 패닝이나 장기 가림 후 재등장 객체는 외형 없이 ID가 바뀝니다. GMC·Re-ID로 운영급 안정성에 접근합니다.

## 1. BoT-SORT 개념 파이프라인

```mermaid
flowchart LR
    V["logistics_mot.mp4"] --> GMC["GMC (cv2.phaseCorrelate)"]
    V --> TRK["MinimalByteTrack + Re-ID Gallery"]
    GMC --> LOG["botsort_mot_log.txt"]
    TRK --> LOG
```

## 2. 스크립트 및 산출물

| 항목 | 경로 | 설명 |
| :--- | :--- | :--- |
| 실행 스크립트 | [botsort_reid_tracker.py](./botsort_reid_tracker.py) | YAML·GMC·HSV Re-ID·MOT 로그 — 카메라 이동/장기 가림 보완(단, 실운영에서는 딥러닝 Re-ID 임베딩·FPS 예산 고려 필요) |
| YAML 설정 | `output/ch06/botsort_custom.yaml` | `gmc_method`, `with_reid`, `track_buffer` 등 설정 |
| MOT 로그 | `output/ch06/botsort_mot_log.txt` | `frame,id,x,y,w,h,conf,-1,-1,-1` 형식 |

## 3. 실행 방법

```bash
python3 chapters/ch06_kalman_sort_bytetrack/L3_advanced/botsort_reid_tracker.py
```
