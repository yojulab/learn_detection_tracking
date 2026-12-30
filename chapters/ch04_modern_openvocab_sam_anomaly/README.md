# ch04. Open-Vocabulary 탐지, SAM 프롬프트 디코딩 및 PatchCore 이상탐지

## 1. 단원 학습 목표 & 아키텍처 위치

- 텍스트-영역 임베딩 코사인 유사도 기반 Open-Vocab 점수 보정, 점/박스 프롬프트 SAM 마스크 디코더, 정상 패치 Coreset 서브샘플링 메모리 뱅크(PatchCore) 이상탐지를 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch04.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    TXT["텍스트-영역 임베딩"] --> OV["Open-Vocab + F1 임계값 보정"]
    PRM["Point + Box 프롬프트"] --> SAM["SAM 스타일 마스크 디코더"]
    NOR["정상 패치 특징"] --> PC["Coreset Memory Bank + AUROC"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch04_modern_openvocab_sam_anomaly/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch04.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch04_modern_openvocab_sam_anomaly/01_beginner.py
./run.sh exec app python chapters/ch04_modern_openvocab_sam_anomaly/02_expert.py
./run.sh exec app pytest chapters/ch04_modern_openvocab_sam_anomaly -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch04_modern_openvocab_sam_anomaly/01_beginner.py
PYTHONPATH=. python chapters/ch04_modern_openvocab_sam_anomaly/02_expert.py
PYTHONPATH=. pytest chapters/ch04_modern_openvocab_sam_anomaly -v
```

### AI CLI 추천 프롬프트
1. Open-Vocabulary 탐지에서 클래스별 유사도 임계값 보정이 필요한 이유를 설명해줘.
2. PatchCore에서 전체 정상 패치 대신 Greedy Coreset 서브샘플링을 쓰는 속도/메모리 이점을 정리해줘.
3. 비지도 이상탐지에서 AUROC 외에 현장 운영 임계값을 결정하는 방법을 제안해줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] Greedy Coreset(최원점 샘플링)은 정상 특징 공간의 경계를 보존하면서 메모리 뱅크를 압축합니다.
- [x] Point+Box 프롬프트 결합은 모호한 단일 점 클릭보다 높은 IoU의 안정적 마스크를 생성합니다.
- [x] 이상 점수 분포는 정상 데이터의 분위수(예: 99%) 기반으로 알람 임계값을 설정합니다.
