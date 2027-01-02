"""learn_detection_tracking Definition of Done (DoD) 자동 검증 테스트."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from shared.metrics_core import (
    MinimalByteTrack,
    MinimalSORT,
    compute_iou_xyxy,
    compute_pr_ap,
    evaluate_map50,
    nms_numpy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = REPO_ROOT / "chapters"
DOCS_DIR = REPO_ROOT / "docs"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*(.*?)```", re.DOTALL)


def _iter_repo_text_files(exclude_self: bool = True):
    """검증 대상 텍스트 파일을 순회합니다 (.git, etc/legacy*, 캐시 제외)."""
    binary_exts = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".mp4",
        ".avi",
        ".pt",
        ".onnx",
        ".zip",
        ".whl",
        ".ico",
        ".woff2",
        ".db",
        ".sqlite",
    }
    self_path = (REPO_ROOT / "tests" / "test_dod.py").resolve()
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(p in (".git", ".pytest_cache", "__pycache__") for p in rel_parts):
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "etc" and rel_parts[1].startswith("legacy"):
            continue
        if exclude_self and path.resolve() == self_path:
            continue
        if path.suffix.lower() in binary_exts:
            continue
        yield path


def test_ch03_iou_nms_ap_map50_math() -> None:
    """Ch.3 핵심 평가 항목(IoU, NMS, PR/AP, mAP@50) 수동 계산 로직을 단위 테스트합니다."""
    assert abs(compute_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6
    assert abs(compute_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) - 0.0) < 1e-6
    assert abs(compute_iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) - (50.0 / 150.0)) < 1e-6

    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    scores = np.array([0.9, 0.75, 0.8])
    keep = nms_numpy(boxes, scores, iou_threshold=0.5)
    assert keep == [0, 2]

    prec, rec, ap = compute_pr_ap([1, 0, 1], [0.9, 0.7, 0.5], num_gt=2)
    assert len(prec) == 3 and len(rec) == 3
    assert 0.8 <= ap <= 1.0

    targets = [
        {"image_id": "a", "category_id": 0, "bbox": [0, 0, 10, 10]},
        {"image_id": "a", "category_id": 1, "bbox": [20, 20, 30, 30]},
    ]
    preds = [
        {"image_id": "a", "category_id": 0, "bbox": [0, 0, 10, 10], "score": 0.95},
        {"image_id": "a", "category_id": 1, "bbox": [20, 20, 30, 30], "score": 0.90},
    ]
    res = evaluate_map50(preds, targets, iou_threshold=0.5)
    assert res["map50"] == 1.0

    # SORT vs ByteTrack 기본 동작 확인
    sort_trk = MinimalSORT()
    bt_trk = MinimalByteTrack()
    dets = np.array([[10, 10, 40, 40]])
    assert len(sort_trk.update(dets, np.array([0.9]))) == 1
    assert len(bt_trk.update(dets, np.array([0.9]))) == 1


def test_l1_intro_notebooks_one_to_one() -> None:
    """모든 L1_intro/*.py에 대응하는 .ipynb가 1:1 존재하고 L2/L3에는 .ipynb가 없어야 합니다."""
    l1_scripts = sorted(CHAPTERS_DIR.glob("ch*/L1_intro/*.py"))
    assert len(l1_scripts) == 20, f"Expected 20 L1_intro scripts, found {len(l1_scripts)}"
    for py_path in l1_scripts:
        assert py_path.with_suffix(".ipynb").exists(), f"Missing Jupytext notebook: {py_path}"

    for level in ("L2_practice", "L3_advanced"):
        unexpected = list(CHAPTERS_DIR.glob(f"ch*/{level}/*.ipynb"))
        assert not unexpected, f"Unexpected notebooks inside {level}: {unexpected}"


def test_all_chapter_and_subchapter_readmes_have_diagrams_and_tables() -> None:
    """허브·모든 챕터·모든 하위 챕터 README가 Mermaid 다이어그램과 표를 포함하는지 검증합니다."""
    required_readmes = [
        REPO_ROOT / "README.md",
        CHAPTERS_DIR / "README.md",
        DOCS_DIR / "README.md",
        REPO_ROOT / "shared" / "README.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "etc" / "README.md",
    ]
    for ch_dir in sorted(CHAPTERS_DIR.glob("ch*")):
        if not ch_dir.is_dir():
            continue
        required_readmes.append(ch_dir / "README.md")
        for sub_dir in sorted(ch_dir.iterdir()):
            if sub_dir.is_dir() and sub_dir.name.startswith("L"):
                required_readmes.append(sub_dir / "README.md")

    errors: list[str] = []
    for path in required_readmes:
        if not path.exists():
            errors.append(f"MISSING: {path.relative_to(REPO_ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        blocks = MERMAID_BLOCK_RE.findall(text)
        if not blocks:
            errors.append(f"NO MERMAID: {path.relative_to(REPO_ROOT)}")
        for blk in blocks:
            if "<br" in blk.lower() or "<b>" in blk.lower():
                errors.append(f"HTML IN MERMAID: {path.relative_to(REPO_ROOT)}")
        if "| :---" not in text and "| :---:" not in text and "|---" not in text:
            errors.append(f"NO TABLE: {path.relative_to(REPO_ROOT)}")

    assert not errors, "README diagram/table check failed:\n" + "\n".join(errors)


def test_root_readme_standard_structure() -> None:
    """루트 README.md가 표준 4개 섹션 제목과 2개 이상의 Mermaid 블록을 포함하는지 검증합니다."""
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    required_headings = [
        "## 1. 전체 학습 아키텍처",
        "## 2. 표준 디렉터리 구조 및 허브 문서",
        "## 3. 챕터별 교안 및 실습 코드 맵",
        "## 4. 설치 및 실행 가이드",
    ]
    missing = [h for h in required_headings if h not in text]
    assert not missing, f"Missing standard root README headings: {missing}"
    blocks = MERMAID_BLOCK_RE.findall(text)
    assert len(blocks) >= 2, f"Expected >= 2 Mermaid blocks in root README, found {len(blocks)}"


def test_docs_and_readme_no_broken_relative_links() -> None:
    """핵심 Markdown 문서 내 깨진 내부 상대 경로 링크가 0건인지 검증합니다."""
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "etc" / "README.md",
        REPO_ROOT / "shared" / "README.md",
        *sorted(DOCS_DIR.glob("*.md")),
        *sorted(CHAPTERS_DIR.rglob("*.md")),
    ]
    md_files = [p for p in md_files if p.exists()]
    broken: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = target.split("#", 1)[0]
            if not target_no_anchor:
                continue
            if not (md_path.parent / target_no_anchor).resolve().exists():
                broken.append(f"{md_path.relative_to(REPO_ROOT)} -> {target}")

    assert not broken, "Broken relative links found:\n" + "\n".join(broken)


def test_smoke_ch01_to_ch07_headless() -> None:
    """generate_dummy_video 생성 후 Ch.1~Ch.4 대표 및 Ch.5~Ch.7 전체 스크립트를 헤드리스 검증합니다."""
    gen = subprocess.run(
        [sys.executable, str(REPO_ROOT / "data" / "generate_dummy_video.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert gen.returncode == 0, f"generate_dummy_video failed:\n{gen.stderr}"

    ch1_4_smoke = [
        "chapters/ch01_vision_arch_hf/L1_intro/01_cnn_vit_overview.py",
        "chapters/ch01_vision_arch_hf/L1_intro/02_hf_image_classification.py",
        "chapters/ch01_vision_arch_hf/L1_intro/03_hf_object_detection.py",
        "chapters/ch01_vision_arch_hf/L2_practice/timm_backbone_benchmark.py",
        "chapters/ch02_transfer_finetuning/L1_intro/01_feature_extraction.py",
        "chapters/ch02_transfer_finetuning/L2_practice/discriminative_lr_trainer.py",
        "chapters/ch03_detection_metrics/L1_intro/02_nms_algorithm.py",
        "chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py",
        "chapters/ch04_yolo_custom_seg/L1_intro/01_yolo_inference_basic.py",
        "chapters/ch04_yolo_custom_seg/L1_intro/02_yolo_dataset_yaml.py",
        "chapters/ch04_yolo_custom_seg/L2_practice/yolo_dataset_sanity_checker.py",
    ]
    ch5_7_all = sorted(
        str(p.relative_to(REPO_ROOT))
        for ch in ("ch05_video_detection_mot", "ch06_kalman_sort_bytetrack", "ch07_spatial_counting_app")
        for p in (CHAPTERS_DIR / ch).glob("L*/*.py")
    )
    for rel in [*ch1_4_smoke, *ch5_7_all]:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"Smoke failed: {rel}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"


def test_web_ppt_and_workflows_dod() -> None:
    """GitHub Pages Web PPT, 시각화 대시보드, 워크플로 및 링크 무결성을 검증합니다."""
    required_files = [
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "pages.yml",
        DOCS_DIR / ".nojekyll",
        DOCS_DIR / "index.html",
        DOCS_DIR / "prologue.html",
        DOCS_DIR / "lecture.html",
        DOCS_DIR / "presenter.html",
        DOCS_DIR / "engine.js",
        DOCS_DIR / "ui.js",
        DOCS_DIR / "deck.css",
        DOCS_DIR / "slides" / "00_manifest.js",
        DOCS_DIR / "slides" / "p_prologue.js",
        DOCS_DIR / "slides" / "s0_opening.js",
        DOCS_DIR / "slides" / "s1_part1.js",
        DOCS_DIR / "slides" / "s2_part2.js",
        DOCS_DIR / "slides" / "s3_part3.js",
        DOCS_DIR / "slides" / "s4_closing.js",
        DOCS_DIR / "viz" / "ch01_vision_arch_hf.html",
        DOCS_DIR / "viz" / "ch02_transfer_finetuning.html",
        DOCS_DIR / "viz" / "ch03_detection_metrics.html",
        DOCS_DIR / "viz" / "ch04_yolo_custom_seg.html",
        DOCS_DIR / "viz" / "ch05_video_detection_mot.html",
        DOCS_DIR / "viz" / "ch06_kalman_sort_bytetrack.html",
        DOCS_DIR / "viz" / "ch07_spatial_counting_app.html",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_files if not p.exists()]
    assert not missing, f"Missing Web PPT/workflow files: {missing}"

    # 1. Workflows must NOT reference develop branch
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        wf_text = wf.read_text(encoding="utf-8")
        assert "develop" not in wf_text, f"Forbidden 'develop' reference in {wf.relative_to(REPO_ROOT)}"

    # 2. Zero Book N labels or book[0-9] filenames across repo
    book_re = re.compile(r"\bbook\s*[_-]?\s*[0-9]+\b", re.IGNORECASE)
    book_hits: list[str] = []
    book_names: list[str] = []
    for p in _iter_repo_text_files(exclude_self=True):
        rel = str(p.relative_to(REPO_ROOT))
        if re.search(r"book[0-9]", rel, re.IGNORECASE):
            book_names.append(rel)
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if book_re.search(txt):
            book_hits.append(rel)
    assert not book_names, f"Forbidden 'book[0-9]' filenames found: {book_names}"
    assert not book_hits, f"Forbidden 'Book N' label found in: {book_hits}"

    # 3. Zero duration/day tokens across repo
    duration_tokens = ("48시간", "6일", "08:00:00", "(0.5h)", "일일 과제")
    duration_hits: list[str] = []
    for p in _iter_repo_text_files(exclude_self=True):
        rel = str(p.relative_to(REPO_ROOT))
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for tok in duration_tokens:
            if tok in txt:
                duration_hits.append(f"{rel} contains {tok!r}")
    assert not duration_hits, "Forbidden duration/day tokens found:\n" + "\n".join(duration_hits)

    # 4. Home hero card check in docs/index.html
    index_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    home_sub_m = re.search(r'<p class="home-sub">(.*?)</p>', index_html, re.DOTALL)
    assert home_sub_m is not None, "Missing .home-sub in docs/index.html"
    assert "Part 1" not in home_sub_m.group(1), ".home-sub must not contain 'Part 1'"
    hero_m = re.search(r'<section class="home-hero">(.*?)</section>', index_html, re.DOTALL)
    assert hero_m is not None, "Missing .home-hero in docs/index.html"
    hero_html = hero_m.group(1)
    assert ">선수 지식<" in hero_html, "Hero card must contain '>선수 지식<'"
    for banned in ("초급자 선수 지식", "실행 환경", "실행 ("):
        assert banned not in hero_html, f"Hero card must not contain {banned!r}"

    # 5. Zero cartoons, exercises, mermaid, foreignObject, mermaid CDN in Web PPT HTML/JS
    web_ppt_files = [
        *sorted(DOCS_DIR.glob("*.html")),
        *sorted(DOCS_DIR.glob("*.js")),
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]
    forbidden_tokens = [
        "카툰",
        "cartoon",
        "실습 미션",
        "모범 답안",
        "buildLabSlide",
        'class="mermaid"',
        "<foreignObject",
        "mermaid.min.js",
        "cdn.jsdelivr.net/npm/mermaid",
    ]
    bad_tokens = []
    for p in web_ppt_files:
        txt = p.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            if tok.lower() in txt.lower():
                bad_tokens.append(f"{p.relative_to(REPO_ROOT)} contains {tok!r}")
    assert not bad_tokens, "Forbidden Web PPT tokens found:\n" + "\n".join(bad_tokens)

    # 6. Every viz/*.html must contain inline <svg
    viz_files = sorted((DOCS_DIR / "viz").glob("*.html"))
    assert len(viz_files) == 7
    for vf in viz_files:
        assert "<svg" in vf.read_text(encoding="utf-8"), (
            f"Missing inline <svg> in {vf.relative_to(REPO_ROOT)}"
        )

    # 7. Verify GitHub blob/tree links & codeLinkPill paths & local href/src exist on disk
    gh_prefix = "https://github.com/yojulab/learn_detection_tracking/"
    gh_re = re.compile(
        r"https://github\.com/yojulab/learn_detection_tracking/(?:blob|tree)/main/([^\"'\s)#]+)"
    )
    pill_re = re.compile(
        r"codeLinkPill\(\s*['\"](?:ipynb|py|l2|l3|doc)['\"]\s*,"
        r"\s*['\"][^'\"]+['\"]\s*,\s*['\"]([^'\"]+)['\"]"
    )
    local_attr_re = re.compile(r"""(?:href|src)=["']([^"']+)["']""")
    broken_refs = []
    for p in web_ppt_files:
        txt = p.read_text(encoding="utf-8")
        for m in gh_re.finditer(txt):
            rel = m.group(1)
            if not (REPO_ROOT / rel).exists():
                broken_refs.append(f"{p.relative_to(REPO_ROOT)} -> {rel}")
        for m in pill_re.finditer(txt):
            rel = m.group(1)
            if rel.startswith(("http://", "https://")):
                continue
            if not (REPO_ROOT / rel).exists():
                broken_refs.append(f"{p.relative_to(REPO_ROOT)} (pill) -> {rel}")
        if p.suffix == ".html":
            for m in local_attr_re.finditer(txt):
                target = m.group(1)
                if target.startswith(("http://", "https://", "data:", "#", "mailto:")):
                    continue
                target_no_hash = target.split("#", 1)[0]
                if not target_no_hash:
                    continue
                if target.startswith(gh_prefix):
                    continue
                if not (p.parent / target_no_hash).resolve().exists():
                    broken_refs.append(f"{p.relative_to(REPO_ROOT)} (local) -> {target}")
    assert not broken_refs, "Broken Web PPT references found:\n" + "\n".join(broken_refs)
