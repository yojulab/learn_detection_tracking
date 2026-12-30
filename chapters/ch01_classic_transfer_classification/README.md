# ch01. 전이학습 분류(Freeze vs Fine-tune) 및 불균형 평가 지표

## 1. 단원 학습 목표 & 아키텍처 위치

- 사전학습 특징 추출기 고정(Linear Probing)과 미세조정(Fine-tuning) 비교, 다중 클래스 혼동 행렬, Macro-F1, OvR Macro ROC-AUC를 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch01.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    BACK["사전학습 백본"] --> FRZ["Freeze + Linear Probe"]
    BACK --> FT["End-to-End Fine-tune"]
    FRZ --> MET["Confusion Matrix / F1 / ROC-AUC"]
    FT --> MET
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch01_classic_transfer_classification/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch01.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch01_classic_transfer_classification/01_beginner.py
./run.sh exec app python chapters/ch01_classic_transfer_classification/02_expert.py
./run.sh exec app pytest chapters/ch01_classic_transfer_classification -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch01_classic_transfer_classification/01_beginner.py
PYTHONPATH=. python chapters/ch01_classic_transfer_classification/02_expert.py
PYTHONPATH=. pytest chapters/ch01_classic_transfer_classification -v
```

### AI CLI 추천 프롬프트
1. 소량 데이터셋에서 백본을 바로 미세조정할 때 과적합 위험을 줄이는 전략을 제시해줘.
2. 클래스 불균형 환경에서 Accuracy 대신 Macro-F1과 ROC-AUC를 함께 봐야 하는 이유를 설명해줘.
3. 백본과 분류 헤드에 서로 다른 학습률(Differential LR)을 쓰는 실무 기준을 알려줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] 분류 헤드는 초기 랜덤 상태이므로 백본보다 5~10배 큰 학습률을 사용하거나 먼저 warmup 합니다.
- [x] 정확도만으로 평가하면 소수 클래스의 성능 저하를 놓치므로 Macro-F1을 확인합니다.
- [x] OvR ROC-AUC는 임계값 선택과 무관하게 클래스 분리도를 평가합니다.
