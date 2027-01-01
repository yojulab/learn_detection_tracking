# 레거시 보관 디렉터리 (`etc/`)

Book 3 표준 명세(`learn_detection_tracking`) 재편 이전의 챕터·공유 유틸리티·데이터를 보관합니다.

```mermaid
flowchart LR
    OLD["기존 learn_vision_recognition"] --> LC["legacy_chapters/"]
    OLD --> LS["legacy_shared/"]
    OLD --> LD["legacy_datas/"]
```

| 경로 | 보관 내용 |
| :--- | :--- |
| `legacy_chapters/` | 재편 이전 `ch01_classic_*` ~ `ch04_modern_*` |
| `legacy_shared/` | 기존 `env_config.py`, `lecture_data.py` |
| `legacy_datas/` | 기존 `anomaly/`, `detection/`, `features/` |
