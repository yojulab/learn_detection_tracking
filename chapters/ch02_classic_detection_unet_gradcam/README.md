# ch02. 앵커 탐지/Soft-NMS, U-Net 분할 및 Grad-CAM 오류 분석

## 1. 단원 학습 목표 & 아키텍처 위치

- Anchor 박스 생성, IoU 행렬, Greedy NMS vs Gaussian Soft-NMS, U-Net skip connection 병합과 Dice/IoU 손실, Grad-CAM 히트맵과 TP/FP/FN 분류기를 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch02.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    ANC["Anchor + IoU 행렬"] --> NMS["Greedy vs Gaussian Soft-NMS"]
    ENC["U-Net Encoder"] --> SKIP["Skip Concat + Dice/IoU"]
    FMAP["Feature Map + Grad"] --> CAM["Grad-CAM + FP/FN 분석"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch02_classic_detection_unet_gradcam/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch02.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch02_classic_detection_unet_gradcam/01_beginner.py
./run.sh exec app python chapters/ch02_classic_detection_unet_gradcam/02_expert.py
./run.sh exec app pytest chapters/ch02_classic_detection_unet_gradcam -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch02_classic_detection_unet_gradcam/01_beginner.py
PYTHONPATH=. python chapters/ch02_classic_detection_unet_gradcam/02_expert.py
PYTHONPATH=. pytest chapters/ch02_classic_detection_unet_gradcam -v
```

### AI CLI 추천 프롬프트
1. 밀집 객체 환경에서 Greedy NMS 대신 Gaussian Soft-NMS가 유리한 상황을 설명해줘.
2. 분할 문제에서 Cross-Entropy 대비 Dice Loss가 작은 객체에 강한 이유를 정리해줘.
3. Grad-CAM 히트맵에서 ReLU를 마지막에 적용하는 목적을 설명해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] Soft-NMS는 겹친 박스를 즉시 제거하지 않고 가우시안 감쇠시켜 재현율(Recall)을 높입니다.
- [x] U-Net 스킵 연결은 다운샘플링으로 잃어버린 공간 경계 정보를 디코더에 복원합니다.
- [x] Grad-CAM의 채널 가중치는 클래스 로짓 기울기의 전역 평균 풀링(GAP)으로 계산합니다.
