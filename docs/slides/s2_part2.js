(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 2 Divider
  DECK.slide({
    id: 'p2-intro',
    part: 'p2',
    chap: 'Part 2 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 2 · 객체탐지 지표 & YOLO 커스텀·분할 (Ch.03~04)',
    notes: 'Part 2에서는 객체탐지의 핵심 평가 지표(IoU, NMS, PR/AP, mAP@50)를 손으로 계산하듯 이해하고, YOLO 커스텀 학습과 분할·RT-DETR까지 확장합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 2 · CH.03 ~ CH.04',
        heading: '객체탐지 지표 &amp; <span class="hl">YOLO 커스텀·분할</span>',
        badge: '2 Chapters · 8 Slides',
        badgeBg: 'rgba(245,165,36,.22)',
        badgeFg: '#FCD34D',
        diagramTitle: 'Part 2 처리 흐름',
        steps: [
          { badge: '01', title: '예측 vs 정답 박스', sub: 'BBox · 신뢰도 점수', tone: 'slate' },
          { badge: '02', title: 'Ch.03 IoU 계산', sub: '겹침 면적 비율', tone: 'blue' },
          { badge: '03', title: 'NMS 중복 제거', sub: '겹치는 후보 억제', tone: 'amber' },
          { badge: '04', title: 'PR 곡선 · mAP@50', sub: 'FP/FN 오류 진단', tone: 'violet' },
          { badge: '05', title: 'Ch.04 YOLO 학습', sub: 'YAML 점검 · MLflow', tone: 'teal' },
          { badge: '06', title: 'Seg · RT-DETR', sub: '마스크·트랜스포머 비교', tone: 'green' },
        ],
        tableTitle: 'Part 2 포함 챕터',
        rows: [
          ['Ch.03', '객체탐지 원리와 평가지표', 'IoU, NMS, Precision-Recall, AP, mAP@50, FP/FN', 'chapters/ch03_detection_metrics'],
          ['Ch.04', 'YOLO 커스텀 학습과 분할', '데이터셋 YAML, Sanity Check, MLflow, Seg/RT-DETR', 'chapters/ch04_yolo_custom_seg'],
        ],
        highlights: [
          ['평가 핵심 항목', 'Accuracy 한계 극복: IoU → NMS → PR → mAP@50(밀집·정밀도는 보완 필요)'],
          ['실무 실패 예방', '학습 전 data.yaml과 라벨 정규화 좌표(0~1)를 자동 검사'],
        ],
        callout: '박스 1개가 "잘 맞았다"는 기준은 무엇이고, 중복 박스는 어떻게 자동으로 지울까?',
        abbr: [['IoU', 'Intersection over Union'], ['NMS', 'Non-Maximum Suppression'], ['mAP', 'Mean Average Precision']],
      });
    },
  });

  // =========================================================================
  // Ch.03: 객체탐지 원리와 평가지표 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch03-concept',
    part: 'p2',
    chap: 'Ch.03 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.03 · IoU(겹침 비율)와 NMS(중복 박스 제거) 직관 도식',
    notes: 'IoU는 교집합/합집합 비율이며 보통 0.5 이상이면 정답(TP)으로 봅니다. NMS는 가장 점수가 높은 박스만 남기고 많이 겹친 박스를 제거합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.03 DETECTION METRICS', '정확도 판정의 출발점: <span class="hb">IoU &amp; NMS</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">IoU(교집합÷합집합) 계산과 NMS 중복 제거 과정</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 430" role="img" aria-label="IoU 교집합 합집합 도식과 NMS 중복 박스 억제 과정">
            <!-- Left: IoU -->
            <rect x="20" y="20" width="390" height="390" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="215" y="54" dy="0.35em" text-anchor="middle" font-size="21" font-weight="800" fill="#0F1B3D">IoU (Intersection over Union)</text>
            <rect x="92" y="102" width="160" height="145" rx="8" fill="#DBEAFE" fill-opacity="0.7" stroke="#2563EB" stroke-width="3"/>
            <rect x="166" y="146" width="160" height="145" rx="8" fill="#FEE2E2" fill-opacity="0.65" stroke="#DC2626" stroke-width="3"/>
            <rect x="166" y="146" width="86" height="101" fill="#FBBF24" fill-opacity="0.65" stroke="#D97706" stroke-width="2"/>
            <text x="148" y="126" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#1D4ED8">GT</text>
            <text x="276" y="268" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#B91C1C">Pred</text>
            <text x="209" y="196" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#78350F">교집합</text>
            <rect x="48" y="314" width="334" height="72" rx="12" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.8"/>
            <text x="215" y="338" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#1E3A8A">IoU = 교집합 면적 ÷ 합집합 면적</text>
            <text x="215" y="366" dy="0.35em" text-anchor="middle" font-size="14.5" font-weight="600" fill="#475569">0.0(완전 분리) ~ 1.0(완전 일치)</text>

            <!-- Right: NMS -->
            <rect x="450" y="20" width="390" height="390" rx="18" fill="#FFFBEB" stroke="#FBBF24" stroke-width="2"/>
            <text x="645" y="54" dy="0.35em" text-anchor="middle" font-size="21" font-weight="800" fill="#78350F">NMS (중복 박스 제거)</text>
            <!-- Before -->
            <rect x="482" y="102" width="128" height="150" rx="8" fill="none" stroke="#16A34A" stroke-width="3"/>
            <rect x="498" y="114" width="126" height="148" rx="8" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="6,4"/>
            <rect x="472" y="124" width="124" height="142" rx="8" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="6,4"/>
            <text x="546" y="92" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#15803D">0.92 / 0.81 / 0.65</text>
            <text x="546" y="286" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">적용 전 (3개)</text>
            <line x1="636" y1="184" x2="672" y2="184" stroke="#B45309" stroke-width="3"/>
            <polygon points="672,176 686,184 672,192" fill="#B45309"/>
            <!-- After -->
            <rect x="698" y="102" width="118" height="150" rx="8" fill="#DCFCE7" fill-opacity="0.45" stroke="#16A34A" stroke-width="3.2"/>
            <text x="757" y="92" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#15803D">0.92 생존</text>
            <text x="757" y="286" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#166534">적용 후 (1개)</text>
            <rect x="478" y="314" width="334" height="72" rx="12" fill="#FFFFFF" stroke="#FCD34D" stroke-width="1.8"/>
            <text x="645" y="338" dy="0.35em" text-anchor="middle" font-size="16.5" font-weight="800" fill="#78350F">1등 박스 선택 → IoU 초과 박스 제거</text>
            <text x="645" y="366" dy="0.35em" text-anchor="middle" font-size="14.5" font-weight="600" fill="#92400E">남은 박스 중 다음 1등 반복</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">TP · FP · FN과 PR 곡선 → AP → mAP@50</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>TP (True Positive · 정탐)</strong><span>예측 박스가 정답 박스와 IoU ≥ 0.50이고 클래스도 일치</span></div>
          <div class="mini-card"><strong>FP (False Positive · 오탐)</strong><span>배경을 객체로 착각했거나 IoU &lt; 0.50 또는 중복 검출</span></div>
          <div class="mini-card"><strong>FN (False Negative · 미탐)</strong><span>실제 정답 객체가 있는데 모델이 놓친 경우</span></div>
          <div class="mini-card"><strong>AP &amp; mAP@50</strong><span>PR 곡선 아래 면적이 클래스별 AP, 모든 클래스 AP 평균이 <b>mAP@50</b></span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">핵심 공식</span><span><b>Precision</b> = TP / (TP + FP) (오탐 억제력) · <b>Recall</b> = TP / (TP + FN) (놓치지 않는 힘)</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['GT', 'Ground Truth (정답 박스)'], ['TP', 'True Positive'], ['AP', 'Average Precision']]);
    },
  });

  DECK.slide({
    id: 'ch03-table',
    part: 'p2',
    chap: 'Ch.03 지표 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.03 · 객체탐지 평가지표 5종 & 오탐/미탐 진단표',
    notes: 'Precision, Recall, AP, mAP@50, mAP@50:95의 차이와 현업에서 어떤 지표를 우선 봐야 하는지 비교합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.03 METRICS COMPARISON', '실무에서 바로 쓰는 <span class="hl">탐지 평가지표 5종 완벽 정리</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="객체탐지 평가지표 5종 비교표">
        <table class="tbl">
          <thead>
            <tr>
              <th scope="col" style="width:190px">지표</th>
              <th scope="col" style="width:280px">의미</th>
              <th scope="col">높을수록 좋은 점</th>
              <th scope="col" style="width:260px">현업 우선순위 예시</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">IoU</th><td>교집합 ÷ 합집합 비율</td><td>위치 오차 정량화(미겹침=0 한계→GIoU)</td><td>정밀 치수·로봇 피킹</td></tr>
            <tr><th scope="row">Precision</th><td>탐지한 것 중 진짜 비율</td><td>거짓 경보(FP) 억제(Recall 저하 주의)</td><td>무인 알람·자동 정지 라인</td></tr>
            <tr><th scope="row">Recall</th><td>실제 객체 중 찾은 비율</td><td>결함·위험 누락(FN) 방지(FP 증가 주의)</td><td>안전모 미착용·결함 선별</td></tr>
            <tr><th scope="row">mAP@50</th><td>IoU=0.50 클래스 평균 AP</td><td>단일 임계값 한계 극복(위치 정밀도 관대)</td><td>대부분의 PoC·모델 비교</td></tr>
            <tr><th scope="row">mAP@50:95</th><td>IoU 0.50~0.95 평균 성적</td><td>엄격한 정밀도 평가(해석·달성 난도 높음)</td><td>COCO 벤치마크·최종 배포</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:24px">
        <div class="mini-card"><strong>conf 너무 낮으면?</strong><span>Recall↑ 대신 오탐(FP) 급증 → Precision↓(단, ByteTrack용으론 유지).</span></div>
        <div class="mini-card"><strong>conf 너무 높으면?</strong><span>Precision↑ 대신 가림·원거리 미탐(FN)↑ → ID 끊김 위험.</span></div>
        <div class="mini-card"><strong>NMS 한계 주의</strong><span>iou 너무 낮으면 밀집 객체 삭제, 높으면 중복 박스 잔존 → RT-DETR 검토.</span></div>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['PoC', 'Proof of Concept'], ['PR', 'Precision-Recall'], ['COCO', 'Common Objects in Context']]);
    },
  });

  DECK.slide({
    id: 'ch03-viz',
    part: 'p2',
    chap: 'Ch.03 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.03 · 시각화 대시보드: 객체탐지 지표 (IoU·NMS·mAP@50)',
    notes: 'IoU, NMS, PR 곡선, mAP@50 계산 흐름을 다크 테마 시각화 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 2 · CH.03 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">IoU · NMS · mAP@50</span>',
        href: 'viz/ch03_detection_metrics.html',
        iframeTitle: 'Ch.03 객체탐지 원리와 평가지표 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>IoU</b>: 두 박스의 겹침 정도를 0~1로 표현하는 모든 탐지 지표의 기반입니다.',
          '<b>NMS</b>: 예측 박스 수백 개를 깔끔한 대표 박스로 압축합니다.',
          '<b>mAP@50</b>: <code>shared/metrics_core.py</code>로 수동 계산 결과를 직접 검증할 수 있습니다.',
        ],
        noteTitle: '오류 분석 습관',
        note: 'confusion_fp_fn_analyzer.py로 어떤 클래스에서 오탐(FP)과 미탐(FN)이 몰리는지 먼저 확인하세요.',
        links: [
          ['doc', 'Ch.03 교안', 'docs/ch03_detection_metrics.md'],
          ['l2', 'mAP@50 평가기', 'chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py'],
        ],
        abbr: [['FP', 'False Positive'], ['FN', 'False Negative']],
      });
    },
  });

  DECK.slide({
    id: 'ch03-code',
    part: 'p2',
    chap: 'Ch.03 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.03 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.03의 L1_intro 3쌍과 L2_practice 2개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 2 · CH.03 CODE HUB',
        heading: 'Ch.03 <span class="hl">탐지 원리 &amp; 평가지표</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: 'IoU 계산', sub: '교집합÷합집합', tone: 'blue' },
          { badge: 'L1-02', title: 'NMS 알고리즘', sub: '중복 박스 억제', tone: 'teal' },
          { badge: 'L1-03', title: 'PR 곡선 · AP', sub: '면적 적분 계산', tone: 'amber' },
          { badge: 'L2', title: 'mAP@50 · FP/FN', sub: '혼동 원인 진단', tone: 'green' },
        ],
        docPath: 'docs/ch03_detection_metrics.md',
        readmePath: 'chapters/ch03_detection_metrics/README.md',
        vizHref: 'viz/ch03_detection_metrics.html',
        files: [
          { level: 'L1_intro', title: '01_iou_calculation', desc: '두 사각형 좌표로 IoU를 NumPy로 직접 계산', output: 'IoU 수치 검증', links: [['ipynb', '.ipynb', 'chapters/ch03_detection_metrics/L1_intro/01_iou_calculation.ipynb'], ['py', '.py', 'chapters/ch03_detection_metrics/L1_intro/01_iou_calculation.py']] },
          { level: 'L1_intro', title: '02_nms_algorithm', desc: '신뢰도 정렬 + IoU 임계값 기반 중복 제거', output: '생존 박스 인덱스', links: [['ipynb', '.ipynb', 'chapters/ch03_detection_metrics/L1_intro/02_nms_algorithm.ipynb'], ['py', '.py', 'chapters/ch03_detection_metrics/L1_intro/02_nms_algorithm.py']] },
          { level: 'L1_intro', title: '03_pr_curve_ap', desc: 'TP/FP 누적에서 Precision-Recall 곡선과 AP 산출', output: 'PR 곡선·AP 값', links: [['ipynb', '.ipynb', 'chapters/ch03_detection_metrics/L1_intro/03_pr_curve_ap.ipynb'], ['py', '.py', 'chapters/ch03_detection_metrics/L1_intro/03_pr_curve_ap.py']] },
          { level: 'L2_practice', title: 'map50_evaluator.py', desc: '다중 클래스 예측 JSON의 mAP@50 자동 채점', output: '클래스별 AP/mAP', links: [['l2', '.py', 'chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py']] },
          { level: 'L2_practice', title: 'confusion_fp_fn_analyzer.py', desc: '오탐(FP)·미탐(FN)·위치 오차 유형별 집계', output: '오류 분석 리포트', links: [['l2', '.py', 'chapters/ch03_detection_metrics/L2_practice/confusion_fp_fn_analyzer.py']] },
        ],
        abbr: [['AP', 'Average Precision'], ['mAP', 'Mean Average Precision']],
      });
    },
  });

  // =========================================================================
  // Ch.04: YOLO 커스텀 학습과 분할 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch04-concept',
    part: 'p2',
    chap: 'Ch.04 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.04 · YOLO 커스텀 학습 파이프라인 & 분할·RT-DETR 확장',
    notes: 'YOLO 데이터셋 폴더 구조(images/labels/data.yaml)부터 사전 무결성 검사, MLflow 실험 기록, YOLO-Seg 및 RT-DETR 비교까지 한눈에 봅니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.04 YOLO CUSTOM & SEG', '커스텀 YOLO 학습은 <span class="hb">데이터셋 YAML 점검</span>이 절반이다', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 204, w: 1720, h: 256, pad: 20,
        title: 'YOLO 커스텀 학습 표준 5단계 파이프라인',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: '데이터셋 구조화', sub: 'images · labels · yaml', tone: 'slate' },
          { badge: 'STEP 2', title: 'Sanity Check', sub: '범위(0~1)·누락 검사', tone: 'amber' },
          { badge: 'STEP 3', title: '최소 학습 검증', sub: '1~5 epoch 스모크', tone: 'blue' },
          { badge: 'STEP 4', title: 'MLflow 실험 추적', sub: 'mAP·가중치 자동 기록', tone: 'violet' },
          { badge: 'STEP 5', title: '모델 확장 비교', sub: 'YOLO-Seg / RT-DETR', tone: 'green' },
        ], { boxH: 112, gap: 50 }),
        boxH: 176,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const left = card(el, { x: 100, y: 482, w: 840, h: 416, pad: 24 });
      left.innerHTML = `<div class="h4" style="margin-bottom:12px">YOLO 라벨 TXT 규격 (정규화 좌표)</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="YOLO 라벨 포맷 규격표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">항목</th><th scope="col">범위</th><th scope="col">의미</th></tr></thead>
            <tbody>
              <tr><th scope="row">class_id</th><td>0, 1, 2, ...</td><td><code>data.yaml</code>의 <code>names</code> 인덱스</td></tr>
              <tr><th scope="row">cx, cy</th><td>0.0 ~ 1.0</td><td>박스 중심 좌표 (이미지 크기 대비 비율)</td></tr>
              <tr><th scope="row">w, h</th><td>0.0 ~ 1.0</td><td>박스 너비·높이 (이미지 크기 대비 비율)</td></tr>
            </tbody>
          </table>
        </div>`;
      A(left, 'up', 0.16, { dur: 0.42 });

      const right = card(el, { x: 966, y: 482, w: 854, h: 416, pad: 24 });
      right.innerHTML = `<div class="h4" style="margin-bottom:12px">자주 발생하는 커스텀 학습 실패 3가지</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:12px">
          <div class="mini-card"><strong>1. 경로 오류</strong><span><code>data.yaml</code>의 상대 경로 기준이 실행 위치와 달라 이미지를 못 찾음</span></div>
          <div class="mini-card"><strong>2. 좌표 범위 초과</strong><span>픽셀 좌표(예: 320)를 그대로 넣어 0~1 범위 검사를 통과 못 함</span></div>
          <div class="mini-card"><strong>3. 클래스 수 불일치</strong><span>라벨에는 <code>class_id=3</code>이 있는데 <code>nc: 3</code>(0~2)으로 선언됨</span></div>
        </div>`;
      A(right, 'up', 0.22, { dur: 0.42 });

      abbr(el, [['YAML', 'YAML Ain’t Markup Language'], ['RT-DETR', 'Real-Time DEtection TRansformer']]);
    },
  });

  DECK.slide({
    id: 'ch04-table',
    part: 'p2',
    chap: 'Ch.04 모델 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.04 · YOLO 탐지 vs YOLO-Seg 분할 vs RT-DETR 비교표',
    notes: '박스 탐지(YOLO), 픽셀 마스크 분할(YOLO-Seg), NMS 없는 트랜스포머 탐지기(RT-DETR)의 차이를 비교합니다.',
    build(el, A) {
      const T = title(el, 'PART 2 · CH.04 MODEL COMPARISON', '현장 목적에 맞는 <span class="hl">YOLO · YOLO-Seg · RT-DETR</span> 비교', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="YOLO, YOLO-Seg, RT-DETR 비교표">
        <table class="tbl">
          <thead>
            <tr>
              <th scope="col" style="width:200px">모델</th>
              <th scope="col" style="width:170px">출력 형태</th>
              <th scope="col" style="width:160px">후처리(NMS)</th>
              <th scope="col">장점</th>
              <th scope="col" style="width:280px">추천 현장 사례</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">YOLO (Detect)</th><td>BBox + 클래스</td><td>필요</td><td>2-Stage 대비 초고속(비정형 면적 한계)</td><td>작업자·차량·박스 실시간 탐지</td></tr>
            <tr><th scope="row">YOLO-Seg</th><td>BBox + 픽셀 마스크</td><td>필요</td><td>결함 면적·윤곽 정밀(라벨·연산 비용↑)</td><td>스크래치·오염 면적 검사</td></tr>
            <tr><th scope="row">RT-DETR</th><td>BBox + 클래스</td><td>불필요 (End-to-End)</td><td>NMS 오삭제 해소(엣지 배포엔 무거움)</td><td>밀집 물류·고정밀 서버 추론</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(2,1fr);margin-top:24px">
        <div class="mini-card"><strong>MLflow 실험 추적 (재현 한계 극복)</strong><span>수동 폴더명 대신 파라미터·mAP를 SQLite 기록(운영은 원격 DB 전환).</span></div>
        <div class="mini-card"><strong>남은 한계 → Ch.5 연결</strong><span>정지 프레임 추론은 시간축 ID가 없으므로 Ch.5 비디오 MOT로 확장합니다.</span></div>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['Seg', 'Instance Segmentation'], ['MLflow', 'ML Lifecycle Tracking Platform']]);
    },
  });

  DECK.slide({
    id: 'ch04-viz',
    part: 'p2',
    chap: 'Ch.04 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.04 · 시각화 대시보드: YOLO 커스텀 학습 & 분할',
    notes: 'YOLO 학습 파이프라인, 데이터셋 점검 체크리스트, YOLO-Seg 및 RT-DETR 비교를 시각화 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 2 · CH.04 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">YOLO 커스텀 &amp; 분할</span>',
        href: 'viz/ch04_yolo_custom_seg.html',
        iframeTitle: 'Ch.04 YOLO 커스텀 학습과 분할 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>Sanity Check</b>: 학습 돌리기 전에 라벨 좌표·클래스 ID·빈 파일을 먼저 검사합니다.',
          '<b>최소 학습</b>: 1~2 epoch 스모크 테스트로 파이프라인 이상 여부를 즉시 확인합니다.',
          '<b>Seg / RT-DETR</b>: 동일한 데이터셋 인터페이스에서 모델 계열을 바꿔 비교할 수 있습니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: '라벨이 틀린 채 100 epoch를 돌리면 시간만 버립니다. 항상 샘플 이미지 위에 정답 박스를 그려 확인하세요.',
        links: [
          ['doc', 'Ch.04 교안', 'docs/ch04_yolo_custom_seg.md'],
          ['l2', '데이터셋 점검기', 'chapters/ch04_yolo_custom_seg/L2_practice/yolo_dataset_sanity_checker.py'],
          ['l3', 'Seg·RT-DETR 비교', 'chapters/ch04_yolo_custom_seg/L3_advanced/yolo_seg_and_rtdetr_compare.py'],
        ],
        abbr: [['YAML', 'YAML Ain’t Markup Language'], ['NMS', 'Non-Maximum Suppression']],
      });
    },
  });

  DECK.slide({
    id: 'ch04-code',
    part: 'p2',
    chap: 'Ch.04 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.04 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.04의 L1_intro 3쌍, L2_practice 2개, L3_advanced 1개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 2 · CH.04 CODE HUB',
        heading: 'Ch.04 <span class="hl">YOLO 커스텀 &amp; 분할</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: 'YOLO 기본 추론', sub: '이미지 박스 검출', tone: 'blue' },
          { badge: 'L1-02', title: 'dataset YAML', sub: '폴더·라벨 구조', tone: 'teal' },
          { badge: 'L1-03', title: '최소 학습 실행', sub: '스모크 검증', tone: 'amber' },
          { badge: 'L2 / L3', title: '점검·MLflow·비교', sub: 'Seg / RT-DETR', tone: 'green' },
        ],
        docPath: 'docs/ch04_yolo_custom_seg.md',
        readmePath: 'chapters/ch04_yolo_custom_seg/README.md',
        vizHref: 'viz/ch04_yolo_custom_seg.html',
        files: [
          { level: 'L1_intro', title: '01_yolo_inference_basic', desc: '단일 이미지에 YOLO 추론 및 박스 시각화', output: '탐지 이미지·로그', links: [['ipynb', '.ipynb', 'chapters/ch04_yolo_custom_seg/L1_intro/01_yolo_inference_basic.ipynb'], ['py', '.py', 'chapters/ch04_yolo_custom_seg/L1_intro/01_yolo_inference_basic.py']] },
          { level: 'L1_intro', title: '02_yolo_dataset_yaml', desc: 'images/labels 폴더와 data.yaml 구성 검증', output: 'YAML 파싱 요약', links: [['ipynb', '.ipynb', 'chapters/ch04_yolo_custom_seg/L1_intro/02_yolo_dataset_yaml.ipynb'], ['py', '.py', 'chapters/ch04_yolo_custom_seg/L1_intro/02_yolo_dataset_yaml.py']] },
          { level: 'L1_intro', title: '03_yolo_train_minimal', desc: '소형 미니셋으로 최소 학습 루프 스모크 검증', output: '학습 요약 로그', links: [['ipynb', '.ipynb', 'chapters/ch04_yolo_custom_seg/L1_intro/03_yolo_train_minimal.ipynb'], ['py', '.py', 'chapters/ch04_yolo_custom_seg/L1_intro/03_yolo_train_minimal.py']] },
          { level: 'L2_practice', title: 'yolo_dataset_sanity_checker.py', desc: '라벨 좌표(0~1)·클래스·결측 파일 자동 검사', output: '무결성 리포트', links: [['l2', '.py', 'chapters/ch04_yolo_custom_seg/L2_practice/yolo_dataset_sanity_checker.py']] },
          { level: 'L2_practice', title: 'yolo_mlflow_trainer.py', desc: 'MLflow 연동 실험 파라미터·지표·아티팩트 기록', output: '실험 런 로그', links: [['l2', '.py', 'chapters/ch04_yolo_custom_seg/L2_practice/yolo_mlflow_trainer.py']] },
          { level: 'L3_advanced', title: 'yolo_seg_and_rtdetr_compare.py', desc: 'YOLO Detect vs YOLO-Seg vs RT-DETR 출력 비교', output: '모델 비교표', links: [['l3', '.py', 'chapters/ch04_yolo_custom_seg/L3_advanced/yolo_seg_and_rtdetr_compare.py']] },
        ],
        abbr: [['YAML', 'YAML Ain’t Markup Language'], ['RT-DETR', 'Real-Time DEtection TRansformer']],
      });
    },
  });
})();
