(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 3 Divider
  DECK.slide({
    id: 'p3-intro',
    part: 'p3',
    chap: 'Part 3 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 3 · 비디오 MOT · 칼만/ByteTrack · 공간 관제 (Ch.05~07)',
    notes: 'Part 3에서는 동영상 프레임 탐지에서 출발해 칼만 필터·헝가리안 매칭 기반 SORT/ByteTrack/BoT-SORT 추적기, 그리고 ROI 침입·라인 카운팅·멀티스트림 관제까지 완성합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 3 · CH.05 ~ CH.07',
        heading: '비디오 MOT · <span class="hl">칼만/ByteTrack · 공간 관제</span>',
        badge: '3 Chapters · 12 Slides',
        badgeBg: 'rgba(124,92,255,.24)',
        badgeFg: '#C7B8FF',
        diagramTitle: 'Part 3 처리 흐름',
        steps: [
          { badge: '01', title: 'Ch.05 비디오 탐지', sub: '프레임별 박스 추출', tone: 'slate' },
          { badge: '02', title: 'Conf/IoU 튜닝', sub: '속도 vs 정확도 균형', tone: 'blue' },
          { badge: '03', title: 'Ch.06 칼만 예측', sub: '다음 위치·속도 추정', tone: 'amber' },
          { badge: '04', title: '헝가리안 매칭', sub: 'SORT / ByteTrack', tone: 'violet' },
          { badge: '05', title: 'Ch.07 궤적 · ROI', sub: '다각형 침입 · 라인', tone: 'teal' },
          { badge: '06', title: '실시간 관제 앱', sub: 'Supervision 멀티스트림', tone: 'green' },
        ],
        tableTitle: 'Part 3 포함 챕터',
        rows: [
          ['Ch.05', '동영상 탐지와 MOT 기초', '비디오 프레임 루프, Conf/IoU 프로파일, 탐지 vs 추적', 'chapters/ch05_video_detection_mot'],
          ['Ch.06', '칼만·SORT·ByteTrack·BoT-SORT', '2D 칼만 예측, 헝가리안 할당, 저신뢰 2차 매칭, ReID', 'chapters/ch06_kalman_sort_bytetrack'],
          ['Ch.07', '공간 분석·카운팅·관제', '궤적 그리기, ROI 침입, 라인 교차, 멀티스트림 관제', 'chapters/ch07_spatial_counting_app'],
        ],
        highlights: [
          ['트래킹 핵심 원리', '예측(Kalman) → 매칭(Hungarian) → 상태 갱신(Update) 무한 반복'],
          ['현업 관제 가치', '고유 ID가 있어야 중복 없는 물량 카운팅과 위험구역 침입 경보가 가능'],
        ],
        callout: '사람이 잠깐 기둥 뒤에 가려졌다가 다시 나와도 어떻게 "같은 사람(ID)"임을 알아볼까?',
        abbr: [['MOT', 'Multi-Object Tracking'], ['ROI', 'Region of Interest'], ['ReID', 'Re-Identification']],
      });
    },
  });

  // =========================================================================
  // Ch.05: 동영상 탐지와 MOT 기초 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch05-concept',
    part: 'p3',
    chap: 'Ch.05 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.05 · 단순 탐지(Detection) vs 다중 객체 추적(MOT)',
    notes: '동영상에서 탐지(Detection)는 각 프레임을 독립적으로 볼 뿐이지만, MOT는 시간 축을 연결해 동일 객체에 고유 ID를 부여합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.05 VIDEO DETECTION & MOT', '왜 동영상에서는 <span class="hb">탐지만으로 부족할까요?</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">시간 축(t, t+1, t+2)에서 본 탐지 vs 추적 차이</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 430" role="img" aria-label="프레임별 단순 객체탐지와 고유 ID 다중 객체 추적 비교 도식">
            <!-- Top: Detect only -->
            <rect x="24" y="24" width="812" height="178" rx="16" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="2"/>
            <text x="52" y="56" dy="0.35em" font-size="19" font-weight="800" fill="#991B1B">단순 탐지 (Detection Only) — 프레임마다 기억 리셋</text>
            <rect x="52" y="84" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#EF4444" stroke-width="2"/>
            <text x="162" y="108" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t</text>
            <rect x="92" y="124" width="60" height="44" rx="6" fill="#FEE2E2" stroke="#DC2626" stroke-width="2"/>
            <text x="122" y="146" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#991B1B">box?</text>
            <rect x="320" y="84" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#EF4444" stroke-width="2"/>
            <text x="430" y="108" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t+1</text>
            <rect x="392" y="124" width="60" height="44" rx="6" fill="#FEE2E2" stroke="#DC2626" stroke-width="2"/>
            <text x="422" y="146" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#991B1B">box?</text>
            <rect x="588" y="84" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#EF4444" stroke-width="2"/>
            <text x="698" y="108" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t+2</text>
            <rect x="702" y="124" width="60" height="44" rx="6" fill="#FEE2E2" stroke="#DC2626" stroke-width="2"/>
            <text x="732" y="146" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#991B1B">box?</text>

            <!-- Bottom: MOT -->
            <rect x="24" y="226" width="812" height="178" rx="16" fill="#ECFDF5" stroke="#34D399" stroke-width="2"/>
            <text x="52" y="258" dy="0.35em" font-size="19" font-weight="800" fill="#065F46">다중 객체 추적 (MOT) — 동일 객체에 고유 ID 유지</text>
            <rect x="52" y="286" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#059669" stroke-width="2"/>
            <text x="162" y="310" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t</text>
            <rect x="92" y="326" width="64" height="44" rx="6" fill="#D1FAE5" stroke="#059669" stroke-width="2.4"/>
            <text x="124" y="348" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#065F46">ID #7</text>
            <rect x="320" y="286" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#059669" stroke-width="2"/>
            <text x="430" y="310" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t+1</text>
            <rect x="392" y="326" width="64" height="44" rx="6" fill="#D1FAE5" stroke="#059669" stroke-width="2.4"/>
            <text x="424" y="348" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#065F46">ID #7</text>
            <rect x="588" y="286" width="220" height="96" rx="10" fill="#FFFFFF" stroke="#059669" stroke-width="2"/>
            <text x="698" y="310" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">Frame t+2</text>
            <rect x="702" y="326" width="64" height="44" rx="6" fill="#D1FAE5" stroke="#059669" stroke-width="2.4"/>
            <text x="734" y="348" dy="0.35em" text-anchor="middle" font-size="13" font-weight="800" fill="#065F46">ID #7</text>
            <line x1="158" y1="348" x2="390" y2="348" stroke="#059669" stroke-width="3" stroke-dasharray="6,5"/>
            <line x1="458" y1="348" x2="700" y2="348" stroke="#059669" stroke-width="3" stroke-dasharray="6,5"/>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">비디오 탐지 파이프라인 3대 핵심 지표</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. FPS (초당 처리 프레임)</strong><span>카메라가 30fps라면 프레임당 <b>33.3ms 이내</b>에 추론+추적을 끝내야 밀리지 않습니다.</span></div>
          <div class="mini-card"><strong>2. conf (신뢰도 임계값)</strong><span>너무 높으면 가려진 객체가 끊기고(FN↑), 너무 낮으면 유령 박스(FP↑)가 늘어납니다.</span></div>
          <div class="mini-card"><strong>3. NMS iou (중복 억제 임계값)</strong><span>사람이 나란히 걸어가는 혼잡 장면에서는 0.50~0.70 사이에서 세밀하게 조정합니다.</span></div>
          <div class="mini-card"><strong>4. ID Switch (ID 바뀜)</strong><span>서로 교차할 때 ID #7이 #12로 바뀌는 현상 — Ch.06 트래커가 줄이는 핵심 오류입니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">핵심 구조</span><span>현대 실시간 트래킹의 표준은 <b>Tracking-by-Detection</b> (매 프레임 탐지 → 트래커가 ID 연결) 입니다.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['FPS', 'Frames Per Second'], ['MOT', 'Multi-Object Tracking'], ['IDSW', 'ID Switch']]);
    },
  });

  DECK.slide({
    id: 'ch05-table',
    part: 'p3',
    chap: 'Ch.05 임계값 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.05 · Conf · IoU 임계값 조절과 FPS 트레이드오프 표',
    notes: 'conf와 iou 값을 낮추거나 높였을 때 오탐(FP), 미탐(FN), 트래킹 안정성, FPS가 어떻게 변하는지 한 표로 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.05 THRESHOLD TRADEOFFS', '임계값 하나로 달라지는 <span class="hl">FPS · 오탐 · ID 안정성</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="Conf 및 IoU 임계값 트레이드오프 표">
        <table class="tbl">
          <thead>
            <tr>
              <th scope="col" style="width:200px">파라미터 설정</th>
              <th scope="col" style="width:180px">오탐(FP)</th>
              <th scope="col" style="width:180px">미탐(FN)</th>
              <th scope="col" style="width:180px">ID 안정성</th>
              <th scope="col">추천 활용 상황</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">conf 낮음 (0.15~0.25)</th><td>증가 ↑</td><td>감소 ↓</td><td>좋음 (ByteTrack용)</td><td>가려짐·원거리 객체가 많은 CCTV</td></tr>
            <tr><th scope="row">conf 중간 (0.35~0.50)</th><td>균형</td><td>균형</td><td>보통 (표준 기본값)</td><td>일반적인 매장·공장 출입 카운팅</td></tr>
            <tr><th scope="row">conf 높음 (0.65+)</th><td>매우 낮음 ↓</td><td>증가 ↑</td><td>끊김 위험 ↑</td><td>고정밀 무인 알람 (거짓 경보 최소화)</td></tr>
            <tr><th scope="row">NMS iou 낮음 (0.30)</th><td>중복 제거 강함</td><td>겹친 객체 손실</td><td>교차 시 흔들림</td><td>객체가 떨어져 있는 컨베이어 라인</td></tr>
            <tr><th scope="row">NMS iou 높음 (0.65)</th><td>중복 잔존 가능</td><td>겹친 객체 유지</td><td>밀집 구간 유리</td><td>작업자가 모여 있는 혼잡 현장</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(2,1fr);margin-top:24px">
        <div class="mini-card"><strong>실측 프로파일링</strong><span><code>threshold_fps_profiler.py</code>로 여러 (conf, iou) 조합의 박스 수와 처리 시간을 자동 비교하세요.</span></div>
        <div class="mini-card"><strong>ByteTrack 연동 팁</strong><span>탐지기가 낮은 점수 박스도 버리지 않고 넘겨주어야 ByteTrack 2차 매칭이 위력을 발휘합니다.</span></div>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['NMS', 'Non-Maximum Suppression'], ['FPS', 'Frames Per Second']]);
    },
  });

  DECK.slide({
    id: 'ch05-viz',
    part: 'p3',
    chap: 'Ch.05 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.05 · 시각화 대시보드: 동영상 탐지와 MOT 기초',
    notes: '동영상 프레임 루프, 임계값 트레이드오프, 탐지 vs 추적 차이를 다크 테마 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 3 · CH.05 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">동영상 탐지 &amp; MOT 기초</span>',
        href: 'viz/ch05_video_detection_mot.html',
        iframeTitle: 'Ch.05 동영상 탐지와 MOT 기초 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>비디오 루프</b>: <code>cv2.VideoCapture</code>로 프레임을 읽어 탐지 후 MP4/이미지로 저장합니다.',
          '<b>임계값 균형</b>: <code>conf</code>와 <code>iou</code>는 현장 혼잡도에 따라 실험으로 결정합니다.',
          '<b>탐지 vs 추적</b>: 단순 박스 수를 세면 수십 배 중복 집계되는 이유를 직접 확인합니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: '실시간 영상에서는 프레임 스킵(예: stride=2)보다 먼저 입력 해상도와 모델 크기(nano/small)를 조절하세요.',
        links: [
          ['doc', 'Ch.05 교안', 'docs/ch05_video_detection_mot.md'],
          ['l2', '임계값·FPS 프로파일러', 'chapters/ch05_video_detection_mot/L2_practice/threshold_fps_profiler.py'],
        ],
        abbr: [['MOT', 'Multi-Object Tracking'], ['FPS', 'Frames Per Second']],
      });
    },
  });

  DECK.slide({
    id: 'ch05-code',
    part: 'p3',
    chap: 'Ch.05 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.05 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.05의 L1_intro 3쌍과 L2_practice 1개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 3 · CH.05 CODE HUB',
        heading: 'Ch.05 <span class="hl">동영상 탐지 &amp; MOT 기초</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: '비디오 YOLO 탐지', sub: '프레임별 박스 추출', tone: 'blue' },
          { badge: 'L1-02', title: 'Conf/IoU 임계값', sub: '민감도 비교', tone: 'teal' },
          { badge: 'L1-03', title: '탐지 vs 추적', sub: '중복 카운팅 비교', tone: 'amber' },
          { badge: 'L2', title: 'FPS 프로파일러', sub: '속도·박스 수 측정', tone: 'green' },
        ],
        docPath: 'docs/ch05_video_detection_mot.md',
        readmePath: 'chapters/ch05_video_detection_mot/README.md',
        vizHref: 'viz/ch05_video_detection_mot.html',
        files: [
          { level: 'L1_intro', title: '01_video_yolo_detect', desc: '더미 MP4 영상에 프레임별 객체탐지 적용 및 저장', output: '프레임 탐지 JSON', links: [['ipynb', '.ipynb', 'chapters/ch05_video_detection_mot/L1_intro/01_video_yolo_detect.ipynb'], ['py', '.py', 'chapters/ch05_video_detection_mot/L1_intro/01_video_yolo_detect.py']] },
          { level: 'L1_intro', title: '02_conf_iou_threshold', desc: 'conf·iou 변화에 따른 검출 박스 수 차이 확인', output: '임계값 비교표', links: [['ipynb', '.ipynb', 'chapters/ch05_video_detection_mot/L1_intro/02_conf_iou_threshold.ipynb'], ['py', '.py', 'chapters/ch05_video_detection_mot/L1_intro/02_conf_iou_threshold.py']] },
          { level: 'L1_intro', title: '03_detect_vs_track', desc: '단순 탐지 누적 수와 고유 ID 추적 수 차이 검증', output: '중복 집계 비교 로그', links: [['ipynb', '.ipynb', 'chapters/ch05_video_detection_mot/L1_intro/03_detect_vs_track.ipynb'], ['py', '.py', 'chapters/ch05_video_detection_mot/L1_intro/03_detect_vs_track.py']] },
          { level: 'L2_practice', title: 'threshold_fps_profiler.py', desc: '다중 임계값 조합별 지연 시간(ms)·FPS·검출량 계측', output: '프로파일 리포트', links: [['l2', '.py', 'chapters/ch05_video_detection_mot/L2_practice/threshold_fps_profiler.py']] },
        ],
        abbr: [['MOT', 'Multi-Object Tracking'], ['FPS', 'Frames Per Second']],
      });
    },
  });

  // =========================================================================
  // Ch.06: 칼만 필터 · SORT · ByteTrack · BoT-SORT (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch06-concept',
    part: 'p3',
    chap: 'Ch.06 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.06 · 칼만 필터 예측 + 헝가리안 매칭 + ByteTrack 2차 복구',
    notes: '트래커가 다음 위치를 예측하고(칼만 필터), 탐지 박스와 가장 알맞게 짝짓고(헝가리안 매칭), 저신뢰 박스까지 활용해 가려짐을 버티는(ByteTrack) 원리를 설명합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.06 KALMAN, SORT & BYTETRACK', '트래커의 심장: <span class="hb">예측 · 매칭 · 2차 복구</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 204, w: 1720, h: 256, pad: 20,
        title: 'Tracking-by-Detection 매 프레임 내부 루프',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: '칼만 필터 Predict', sub: '등속도로 다음 위치 예측', tone: 'blue' },
          { badge: 'STEP 2', title: 'IoU 비용 행렬', sub: '예측 vs 탐지 박스 거리', tone: 'slate' },
          { badge: 'STEP 3', title: '헝가리안 1차 매칭', sub: '고신뢰 박스 최적 짝짓기', tone: 'amber' },
          { badge: 'STEP 4', title: 'ByteTrack 2차 매칭', sub: '저신뢰 박스로 ID 복구', tone: 'violet' },
          { badge: 'STEP 5', title: '칼만 Update', sub: '위치·속도 보정 · 궤적 갱신', tone: 'green' },
        ], { boxH: 112, gap: 48 }),
        boxH: 176,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const left = card(el, { x: 100, y: 482, w: 840, h: 416, pad: 24 });
      left.innerHTML = `<div class="h4" style="margin-bottom:12px">SORT vs ByteTrack 결정적 차이</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>SORT (단일 임계값)</strong><span>점수가 낮은 박스를 모두 버립니다. 사람이 잠깐 가려져 점수가 0.6 → 0.25로 떨어지면 <b>트랙이 끊기고 새 ID가 발급</b>됩니다.</span></div>
          <div class="mini-card"><strong>ByteTrack (고신뢰 + 저신뢰 2단계)</strong><span>1차에서 고신뢰 박스를 연결한 뒤, <b>남은 트랙을 저신뢰(0.1~0.5) 박스와 다시 연결</b>해 ID 유지력이 극적으로 좋아집니다.</span></div>
        </div>`;
      A(left, 'up', 0.16, { dur: 0.42 });

      const right = card(el, { x: 966, y: 482, w: 854, h: 416, pad: 24 });
      right.innerHTML = `<div class="h4" style="margin-bottom:12px">2D 칼만 필터 상태 벡터 (직관 이해)</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="2D 칼만 필터 상태 변수 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">상태</th><th scope="col">의미</th><th scope="col">역할</th></tr></thead>
            <tbody>
              <tr><th scope="row">cx, cy</th><td>현재 중심 좌표</td><td>물체가 지금 어디에 있는가</td></tr>
              <tr><th scope="row">s, r</th><td>면적, 가로/세로 비율</td><td>물체 크기가 어떻게 변하는가</td></tr>
              <tr><th scope="row">vx, vy, vs</th><td>x·y·면적 변화 속도</td><td>다음 프레임에 어디로 갈 것인가</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.22, { dur: 0.42 });

      abbr(el, [['SORT', 'Simple Online and Realtime Tracking'], ['ReID', 'Re-Identification'], ['CMC', 'Camera Motion Compensation']]);
    },
  });

  DECK.slide({
    id: 'ch06-table',
    part: 'p3',
    chap: 'Ch.06 트래커 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.06 · SORT vs ByteTrack vs BoT-SORT 완벽 비교표',
    notes: '위치 기반(SORT), 저신뢰 2차 매칭(ByteTrack), 카메라 보정+외형 ReID(BoT-SORT)의 장단점을 비교합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.06 TRACKER COMPARISON', '상황에 맞게 고르는 <span class="hl">SORT · ByteTrack · BoT-SORT</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="SORT, ByteTrack, BoT-SORT 비교표">
        <table class="tbl">
          <thead>
            <tr>
              <th scope="col" style="width:180px">트래커</th>
              <th scope="col" style="width:210px">핵심 기법</th>
              <th scope="col" style="width:160px">연산 속도</th>
              <th scope="col" style="width:170px">가려짐 대응</th>
              <th scope="col">추천 현장 환경</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">SORT</th><td>칼만 + 헝가리안 (고신뢰만)</td><td>매우 빠름</td><td>약함</td><td>가려짐이 적은 컨베이어·교차 없는 도로</td></tr>
            <tr><th scope="row">ByteTrack</th><td>고신뢰 1차 + 저신뢰 2차 매칭</td><td>매우 빠름</td><td>강함</td><td>고정 CCTV 다중 작업자·물류 표준</td></tr>
            <tr><th scope="row">BoT-SORT</th><td>ByteTrack + 카메라 보정 + ReID</td><td>보통 (GPU 권장)</td><td>매우 강함</td><td>움직이는 카메라(드론·차량)·잦은 교차</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:24px">
        <div class="mini-card"><strong>실무 기본 선택</strong><span>대부분의 고정 CCTV는 <b>ByteTrack</b>이 속도와 ID 유지력 균형이 가장 뛰어납니다.</span></div>
        <div class="mini-card"><strong>ReID는 언제?</strong><span>작업자가 기둥 뒤로 2초 이상 완전히 사라졌다가 다시 나타날 때 외형 특징(옷 색 등)으로 재연결합니다.</span></div>
        <div class="mini-card"><strong>직접 구현 검증</strong><span><code>shared/metrics_core.py</code>의 <code>MinimalSORT</code>와 <code>MinimalByteTrack</code>으로 원리를 직접 확인합니다.</span></div>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['ReID', 'Re-Identification'], ['CCTV', 'Closed-Circuit Television']]);
    },
  });

  DECK.slide({
    id: 'ch06-viz',
    part: 'p3',
    chap: 'Ch.06 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.06 · 시각화 대시보드: 칼만·SORT·ByteTrack·BoT-SORT',
    notes: '칼만 예측, 헝가리안 할당, ByteTrack 2차 매칭, BoT-SORT ReID 비교를 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 3 · CH.06 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">칼만 · SORT · ByteTrack</span>',
        href: 'viz/ch06_kalman_sort_bytetrack.html',
        iframeTitle: 'Ch.06 칼만 필터 SORT ByteTrack BoT-SORT 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>칼만 필터</b>: 측정 노이즈를 부드럽게 다듬고 가려진 동안 위치를 예측합니다.',
          '<b>헝가리안 매칭</b>: 전체 IoU 합이 최대가 되도록 1:1 최적 짝을 찾습니다.',
          '<b>ByteTrack</b>: 저신뢰 박스를 버리지 않는 것만으로 ID Switch가 크게 줄어듭니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: 'max_age(실종 허용 프레임)를 너무 길게 잡으면 이미 나간 사람의 예측 박스가 새 사람에게 잘못 붙을 수 있습니다.',
        links: [
          ['doc', 'Ch.06 교안', 'docs/ch06_kalman_sort_bytetrack.md'],
          ['l2', 'SORT vs ByteTrack', 'chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py'],
          ['l3', 'BoT-SORT ReID', 'chapters/ch06_kalman_sort_bytetrack/L3_advanced/botsort_reid_tracker.py'],
        ],
        abbr: [['ReID', 'Re-Identification'], ['IDSW', 'ID Switch']],
      });
    },
  });

  DECK.slide({
    id: 'ch06-code',
    part: 'p3',
    chap: 'Ch.06 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.06 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.06의 L1_intro 3쌍, L2_practice 1개, L3_advanced 1개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 3 · CH.06 CODE HUB',
        heading: 'Ch.06 <span class="hl">칼만 · SORT · ByteTrack</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: '2D 칼만 필터', sub: '예측·보정 궤적', tone: 'blue' },
          { badge: 'L1-02', title: '헝가리안 매칭', sub: '1:1 최적 할당', tone: 'teal' },
          { badge: 'L1-03', title: '최소 SORT 구현', sub: '직접 만든 트래커', tone: 'amber' },
          { badge: 'L2 / L3', title: 'ByteTrack · BoT-SORT', sub: '2차 매칭·ReID', tone: 'green' },
        ],
        docPath: 'docs/ch06_kalman_sort_bytetrack.md',
        readmePath: 'chapters/ch06_kalman_sort_bytetrack/README.md',
        vizHref: 'viz/ch06_kalman_sort_bytetrack.html',
        files: [
          { level: 'L1_intro', title: '01_kalman_filter_2d', desc: '노이즈 있는 2D 좌표에서 등속도 예측·보정 실험', output: '예측 vs 실측 오차', links: [['ipynb', '.ipynb', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/01_kalman_filter_2d.ipynb'], ['py', '.py', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/01_kalman_filter_2d.py']] },
          { level: 'L1_intro', title: '02_hungarian_matching', desc: 'scipy linear_sum_assignment 기반 최적 1:1 매칭', output: '할당 쌍·비용 합', links: [['ipynb', '.ipynb', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/02_hungarian_matching.ipynb'], ['py', '.py', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/02_hungarian_matching.py']] },
          { level: 'L1_intro', title: '03_minimal_sort_tracker', desc: '칼만+헝가리안으로 완성하는 미니 SORT 트래커', output: '프레임별 ID 로그', links: [['ipynb', '.ipynb', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/03_minimal_sort_tracker.ipynb'], ['py', '.py', 'chapters/ch06_kalman_sort_bytetrack/L1_intro/03_minimal_sort_tracker.py']] },
          { level: 'L2_practice', title: 'sort_vs_bytetrack_compare.py', desc: '가려짐 시나리오에서 SORT vs ByteTrack ID 유지력 비교', output: 'ID Switch 비교표', links: [['l2', '.py', 'chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py']] },
          { level: 'L3_advanced', title: 'botsort_reid_tracker.py', desc: '외형 임베딩(ReID) 결합 BoT-SORT 스타일 추적 데모', output: '재식별 추적 리포트', links: [['l3', '.py', 'chapters/ch06_kalman_sort_bytetrack/L3_advanced/botsort_reid_tracker.py']] },
        ],
        abbr: [['SORT', 'Simple Online and Realtime Tracking'], ['ReID', 'Re-Identification']],
      });
    },
  });

  // =========================================================================
  // Ch.07: 공간 분석 · 카운팅 · 실시간 관제 (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch07-concept',
    part: 'p3',
    chap: 'Ch.07 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.07 · 고유 ID 궤적에서 ROI 침입 & 라인 카운팅 관제까지',
    notes: '트래킹으로 얻은 고유 ID의 중심(또는 발바닥) 좌표를 시간 순으로 모아 궤적 시각화, 다각형 ROI 침입 경보, 방향성 라인 카운팅으로 비즈니스 가치를 만듭니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.07 SPATIAL ANALYTICS & APP', '고유 ID 좌표를 <span class="hb">비즈니스 관제 이벤트</span>로 바꾸는 법', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">공간 관제 3대 패턴: 궤적 · 다각형 ROI · 카운팅 라인</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 430" role="img" aria-label="객체 궤적 추적, 다각형 ROI 침입 감지, 방향성 라인 카운팅 도식">
            <rect x="20" y="20" width="820" height="390" rx="18" fill="#0F172A" stroke="#334155" stroke-width="2.5"/>
            <!-- ROI Polygon -->
            <polygon points="90,90 340,76 380,270 110,300" fill="#EF4444" fill-opacity="0.22" stroke="#F87171" stroke-width="3" stroke-dasharray="10,6"/>
            <text x="235" y="130" dy="0.35em" text-anchor="middle" font-size="18" font-weight="800" fill="#FECACA">위험구역 ROI</text>
            <text x="235" y="160" dy="0.35em" text-anchor="middle" font-size="14" font-weight="600" fill="#FCA5A5">체류·침입 즉시 경보</text>
            <!-- Counting Line -->
            <line x1="530" y1="68" x2="530" y2="352" stroke="#34D399" stroke-width="5"/>
            <rect x="458" y="42" width="144" height="32" rx="16" fill="#065F46" stroke="#34D399" stroke-width="2"/>
            <text x="530" y="58" dy="0.35em" text-anchor="middle" font-size="14" font-weight="800" fill="#ECFDF5">IN / OUT 라인</text>
            <!-- Trajectory crossing line -->
            <path d="M 410 210 Q 470 190 530 206 T 730 228" fill="none" stroke="#60A5FA" stroke-width="4" stroke-dasharray="8,6"/>
            <circle cx="410" cy="210" r="6" fill="#93C5FD"/>
            <circle cx="530" cy="206" r="9" fill="#34D399" stroke="#FFFFFF" stroke-width="2.5"/>
            <rect x="698" y="182" width="66" height="86" rx="8" fill="#3B82F6" fill-opacity="0.35" stroke="#60A5FA" stroke-width="3"/>
            <text x="731" y="168" dy="0.35em" text-anchor="middle" font-size="15" font-weight="800" fill="#BFDBFE">ID #7</text>
            <circle cx="731" cy="268" r="7" fill="#FBBF24"/>
            <text x="731" y="290" dy="0.35em" text-anchor="middle" font-size="13" font-weight="700" fill="#FDE68A">기준점(발밑)</text>
            <!-- Object inside ROI -->
            <rect x="195" y="190" width="66" height="86" rx="8" fill="#EF4444" fill-opacity="0.35" stroke="#F87171" stroke-width="3"/>
            <text x="228" y="176" dy="0.35em" text-anchor="middle" font-size="15" font-weight="800" fill="#FECACA">ID #3 침입!</text>
            <!-- Footer labels -->
            <text x="235" y="346" dy="0.35em" text-anchor="middle" font-size="15" font-weight="700" fill="#CBD5E1">Point-in-Polygon 판정</text>
            <text x="660" y="346" dy="0.35em" text-anchor="middle" font-size="15" font-weight="700" fill="#CBD5E1">외적(부호 변화)으로 방향 판정</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">공간 관제 핵심 구현 포인트 4가지</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 기준점 선택 (발밑 중앙)</strong><span>사람은 박스 중심보다 <b>하단 중앙(bottom-center)</b>을 써야 원근 왜곡에도 구역 판정이 정확합니다.</span></div>
          <div class="mini-card"><strong>2. 궤적 버퍼 (deque maxlen=N)</strong><span>ID별 최근 N개 좌표만 저장해 메모리 누수 없이 이동 경로 꼬리를 그립니다.</span></div>
          <div class="mini-card"><strong>3. 방향성 라인 카운팅</strong><span>선분의 어느 쪽(좌/우)에 있었는지 부호가 바뀔 때 <b>ID당 1회만</b> IN/OUT 카운트합니다.</span></div>
          <div class="mini-card"><strong>4. Supervision &amp; 멀티스트림</strong><span>PolygonZone·LineZone을 추상화하고 다중 카메라 스트림을 안전하게 병렬 집계합니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">핵심 팁</span><span>ROI 침입·카운팅 오탐을 줄이려면 <b>연속 K프레임 이상 진입 확인(디바운싱)</b>과 <b>ID별 중복 카운트 방지 세트</b>를 함께 쓰세요.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['ROI', 'Region of Interest'], ['RTSP', 'Real Time Streaming Protocol']]);
    },
  });

  DECK.slide({
    id: 'ch07-table',
    part: 'p3',
    chap: 'Ch.07 패턴 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.07 · 공간 분석·관제 기능 4종 & 현업 활용표',
    notes: '궤적 시각화, ROI 다각형 침입, 라인 교차 카운팅, 멀티스트림 관제 모니터링의 입력·판정 방식·현업 KPI를 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 3 · CH.07 ANALYTICS PATTERNS', '트래킹 ID로 구현하는 <span class="hl">실전 공간 관제 4대 패턴</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 690, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="공간 관제 4대 패턴 비교표">
        <table class="tbl">
          <thead>
            <tr>
              <th scope="col" style="width:210px">관제 기능</th>
              <th scope="col" style="width:240px">핵심 알고리즘</th>
              <th scope="col">산출 이벤트</th>
              <th scope="col" style="width:280px">현업 KPI / 활용</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">궤적 시각화 (Trajectory)</th><td>ID별 최근 N좌표 deque</td><td>이동 경로선 · 속도 추정</td><td>동선 병목 분석 · 히트맵</td></tr>
            <tr><th scope="row">ROI 다각형 침입</th><td><code>cv2.pointPolygonTest</code></td><td>구역 진입/이탈/체류 시간</td><td>위험구역 안전 경보</td></tr>
            <tr><th scope="row">라인 교차 카운팅</th><td>벡터 외적 부호 전환</td><td>IN / OUT 방향별 고유 집계</td><td>물류량 · 출입 인원 통계</td></tr>
            <tr><th scope="row">멀티스트림 관제</th><td>카메라별 독립 트래커 큐</td><td>통합 대시보드·JSON 이벤트</td><td>다채널 CCTV 공장/매장 관제</td></tr>
          </tbody>
        </table>
      </div>
      <div class="mini-card-grid" style="grid-template-columns:repeat(2,1fr);margin-top:24px">
        <div class="mini-card"><strong>Supervision 활용</strong><span><code>supervision_zone_monitor.py</code>로 다각형 존과 라인 존 집계를 선언적으로 깔끔하게 구성합니다.</span></div>
        <div class="mini-card"><strong>다음 단계 연결</strong><span>학습한 YOLO·트래커를 ONNX로 내보내고 FastAPI/Triton으로 서빙하면 프로덕션 배포가 완성됩니다.</span></div>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['KPI', 'Key Performance Indicator'], ['ONNX', 'Open Neural Network Exchange']]);
    },
  });

  DECK.slide({
    id: 'ch07-viz',
    part: 'p3',
    chap: 'Ch.07 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.07 · 시각화 대시보드: 공간 분석·카운팅·실시간 관제',
    notes: '궤적, 다각형 ROI 침입, 방향성 라인 카운팅, 멀티스트림 관제 구조를 시각화 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 3 · CH.07 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">공간 분석 &amp; 실시간 관제</span>',
        href: 'viz/ch07_spatial_counting_app.html',
        iframeTitle: 'Ch.07 공간 분석 카운팅 실시간 관제 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>발밑 기준점</b>: 사람/장비 위치 판정에는 하단 중앙 좌표가 가장 안정적입니다.',
          '<b>중복 방지</b>: 이미 카운트한 ID를 기록해 경계선 떨림으로 인한 중복을 막습니다.',
          '<b>이벤트 출력</b>: 영상 오버레이뿐 아니라 JSON 로그로 저장해야 알림·대시보드와 연동됩니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: '여러 카메라를 동시에 처리할 때는 트래커 상태를 카메라별로 분리해야 서로 다른 화면의 ID가 섞이지 않습니다.',
        links: [
          ['doc', 'Ch.07 교안', 'docs/ch07_spatial_counting_app.md'],
          ['l2', 'Supervision 관제', 'chapters/ch07_spatial_counting_app/L2_practice/supervision_zone_monitor.py'],
          ['l3', '멀티스트림 모니터', 'chapters/ch07_spatial_counting_app/L3_advanced/multi_stream_monitor.py'],
        ],
        abbr: [['ROI', 'Region of Interest'], ['JSON', 'JavaScript Object Notation']],
      });
    },
  });

  DECK.slide({
    id: 'ch07-code',
    part: 'p3',
    chap: 'Ch.07 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.07 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.07의 L1_intro 3쌍, L2_practice 1개, L3_advanced 1개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 3 · CH.07 CODE HUB',
        heading: 'Ch.07 <span class="hl">공간 분석 &amp; 실시간 관제</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: '궤적 그리기', sub: 'deque 경로 누적', tone: 'blue' },
          { badge: 'L1-02', title: 'ROI 다각형 침입', sub: '위험구역 경보', tone: 'teal' },
          { badge: 'L1-03', title: '라인 카운팅', sub: 'IN/OUT 방향 집계', tone: 'amber' },
          { badge: 'L2 / L3', title: 'Supervision · 멀티', sub: '다채널 관제 앱', tone: 'green' },
        ],
        docPath: 'docs/ch07_spatial_counting_app.md',
        readmePath: 'chapters/ch07_spatial_counting_app/README.md',
        vizHref: 'viz/ch07_spatial_counting_app.html',
        files: [
          { level: 'L1_intro', title: '01_trajectory_drawing', desc: '고유 ID별 최근 중심 좌표를 누적해 이동 궤적 시각화', output: '궤적 오버레이 PNG', links: [['ipynb', '.ipynb', 'chapters/ch07_spatial_counting_app/L1_intro/01_trajectory_drawing.ipynb'], ['py', '.py', 'chapters/ch07_spatial_counting_app/L1_intro/01_trajectory_drawing.py']] },
          { level: 'L1_intro', title: '02_roi_polygon_intrusion', desc: '다각형 ROI 내부 진입 여부 판정 및 침입 이벤트 기록', output: '침입 이벤트 로그', links: [['ipynb', '.ipynb', 'chapters/ch07_spatial_counting_app/L1_intro/02_roi_polygon_intrusion.ipynb'], ['py', '.py', 'chapters/ch07_spatial_counting_app/L1_intro/02_roi_polygon_intrusion.py']] },
          { level: 'L1_intro', title: '03_line_crossing_counter', desc: '가상 통과선 교차 방향(IN/OUT) 기반 중복 없는 카운팅', output: 'IN/OUT 집계표', links: [['ipynb', '.ipynb', 'chapters/ch07_spatial_counting_app/L1_intro/03_line_crossing_counter.ipynb'], ['py', '.py', 'chapters/ch07_spatial_counting_app/L1_intro/03_line_crossing_counter.py']] },
          { level: 'L2_practice', title: 'supervision_zone_monitor.py', desc: 'Supervision 기반 PolygonZone/LineZone 통합 모니터', output: '관제 요약 리포트', links: [['l2', '.py', 'chapters/ch07_spatial_counting_app/L2_practice/supervision_zone_monitor.py']] },
          { level: 'L3_advanced', title: 'multi_stream_monitor.py', desc: '다채널 비디오 스트림 병렬 처리 및 통합 이벤트 집계', output: '멀티스트림 리포트', links: [['l3', '.py', 'chapters/ch07_spatial_counting_app/L3_advanced/multi_stream_monitor.py']] },
        ],
        abbr: [['ROI', 'Region of Interest'], ['RTSP', 'Real Time Streaming Protocol']],
      });
    },
  });
})();
