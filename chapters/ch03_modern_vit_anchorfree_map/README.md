# ch03. Vision Transformer(ViT), FPN/Center-ness 및 COCO mAP 평가

## 1. 단원 학습 목표 & 아키텍처 위치

- 패치 임베딩과 `[CLS]` 토큰 기반 ViT 포워드 및 CLIP 제로샷 분류, FPN 하향식 특징 융합과 FCOS Center-ness, 101-point 보간 COCO `mAP@50` / `mAP@50:95` 평가기를 구현합니다.
- 본 단원은 **오프라인 결정론 환경(`RANDOM_SEED=42`)** 에서 외부 API 키나 GPU 없이 즉시 실행·검증할 수 있도록 구성되어 있습니다.
- `01_beginner.py`(핵심 원리 최소 구현) → `02_expert.py`(Pydantic 검증·정량 지표·실무 패턴) → `test_ch03.py`(자동 회귀 검증) 순서로 학습합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    PATCH["Patch Embed + CLS"] --> VIT["ViT + CLIP Zero-shot"]
    PYR["C3 / C4 / C5"] --> FPN["FPN 융합 + Center-ness"]
    BOX["Pred / GT Boxes"] --> MAP["COCO 101-pt mAP@50:95"]
```

## 3. 디렉터리 및 소스 파일 구조

```text
chapters/ch03_modern_vit_anchorfree_map/
├── __init__.py
├── README.md
├── 01_beginner.py      # 핵심 개념 최소 동작 코드 (run_beginner)
├── 02_expert.py        # 검증·정량 지표 포함 실무 코드 (run_expert)
├── lab_minimal.ipynb   # 입문/심화 결과 비교 노트북
└── test_ch03.py         # pytest 자동 검증
```

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh --profile app up -d
./run.sh exec app python chapters/ch03_modern_vit_anchorfree_map/01_beginner.py
./run.sh exec app python chapters/ch03_modern_vit_anchorfree_map/02_expert.py
./run.sh exec app pytest chapters/ch03_modern_vit_anchorfree_map -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch03_modern_vit_anchorfree_map/01_beginner.py
PYTHONPATH=. python chapters/ch03_modern_vit_anchorfree_map/02_expert.py
PYTHONPATH=. pytest chapters/ch03_modern_vit_anchorfree_map -v
```

### AI CLI 추천 프롬프트
1. ViT에서 위치 임베딩(Positional Embedding)이 없으면 이미지 패치 순서 정보를 잃는 이유를 설명해줘.
2. FCOS Center-ness가 객체 가장자리의 저품질 예측 박스를 어떻게 억제하는지 계산해줘.
3. `mAP@50`과 `mAP@50:95`의 격차가 클 때 모델의 어떤 약점을 의심해야 하는지 알려줘.

## 5. 핵심 체크리스트 & 실무 팁

- [x] `mAP@50`은 높지만 `mAP@50:95`가 낮으면 분류는 맞으나 bbox 위치 정밀도가 부족한 상태입니다.
- [x] FPN은 상위 시맨틱 특징과 하위 고해상도 특징을 결합해 소형 객체 탐지력을 높입니다.
- [x] COCO 공식 평가는 101개 Recall 구간(0.00~1.00)에 대한 정밀도 포락선 평균을 사용합니다.
