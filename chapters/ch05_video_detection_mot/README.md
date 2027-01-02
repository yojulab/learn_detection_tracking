# Chapter 05. 비디오 객체탐지 & MOT 기초

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch05_video_detection_mot.md](../../docs/ch05_video_detection_mot.md)

정지 이미지 탐지에서 동영상 프레임 스트림 추론으로 확장하고, `conf`/`iou` 임계값 튜닝과 Stateless 탐지 vs 영속 Track ID 추적의 차이를 학습합니다.

## 1. 학습 파이프라인

```mermaid
flowchart LR
    V["logistics_mot.mp4"] --> L1["L1_intro: 프레임 탐지 · 임계값 스윕 · Detect vs Track"]
    L1 --> L2["L2_practice: 임계값 vs 박스 수 · FPS 프로파일러"]
    L2 --> OUT["output/ch05: MP4 · PNG · CSV · Markdown"]
```

## 2. 하위 모듈 구성

| 단계 | 디렉터리 | 핵심 스크립트 | 설명 |
| :--- | :--- | :--- | :--- |
| 입문 | [L1_intro](./L1_intro/README.md) | `01_video_yolo_detect.py`, `02_conf_iou_threshold.py`, `03_detect_vs_track.py` | 비디오 루프, NMS 임계값 스윕, Stateless 탐지 vs 영속 ID 비교 |
| 실습 | [L2_practice](./L2_practice/README.md) | `threshold_fps_profiler.py` | `conf`/`iou` 조합별 평균 박스 수·가림 구간 재현율·지연시간(FPS) 측정 |

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **비디오 프레임 탐지 루프** | CCTV·공정 라인 연속 영상 실시간 모니터링 | 정지 이미지 단발 추론은 프레임 드롭·메모리 누적 고려 부재 → 연속 캡처·추론·출력 파이프라인 표준화 | 프레임별 독립 추론(Stateless)이라 같은 객체의 시간축 연결 정보 없음 |
| **`conf`/`iou` 임계값 스윕 & FPS 프로파일러** | 혼잡 물류·야간 보행자 환경별 최적 임계값 선정 | 기본값(`conf=0.25`) 고정 시 가림 구간 누락·오탐 폭주 → 정량 스윕으로 재현율·박스 수·FPS 균형점 도출 | 단일 임계값만으로는 가림 순간 급락하는 저신뢰 박스를 완전히 구제 불가(Ch.6 ByteTrack) |
| **Detect vs Track 비교** | 수량 중복 계수 방지 및 이동 경로 분석의 출발점 | 매 프레임 박스 개수 합산 시 동일 화물 중복 카운트 → 영속 Track ID 필요성을 정량 확인 | 단순 IoU 연결만으로는 교차·가림에서 ID Switch 빈발 → Kalman/ByteTrack 도입 필수 |

## 3. 관련 이론 문서

- [Ch.05 교안 및 해설](../../docs/ch05_video_detection_mot.md)
