(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  const REPO_URL = 'https://github.com/yojulab/learn_detection_tracking';

  DECK.part('prologue', 'Prologue · 입문 오리엔테이션 (4장)', '#2F6BFF');

  DECK.slide({
    id: 'prologue-profile',
    part: 'prologue',
    chap: '강사 소개 & 과정 안내',
    theme: 'paper',
    title: "Let's AX. — 오상훈 대표 프로필 & 초급자 수강 가이드",
    notes: '강사 소개와 함께 PyTorch 기초만 알고 있어도 전이학습·YOLO·ByteTrack·Supervision을 차근차근 따라올 수 있도록 설계된 과정 구성을 안내합니다.',
    build(el, A) {
      const T = title(el, "LET'S AX. · ORIENTATION", '오상훈 대표 <span class="hb">프로필 &amp; 초급자 수강 가이드</span>', { y: 44 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = card(el, { x: 100, y: 185, w: 500, h: 735, pad: 18 });
      left.innerHTML = `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#F6EFE4;border-radius:18px;overflow:hidden;border:1.5px solid var(--ln)">
        <img src="assets/profile_ohsanghun.jpg" alt="오상훈 대표 프로필 이미지" style="width:100%;height:100%;object-fit:contain;display:block">
      </div>`;
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 630, y: 185, w: 1190, h: 735, pad: 26 });
      right.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:18px;padding-bottom:16px;border-bottom:1.5px solid var(--ln);flex-wrap:wrap">
          <div>
            <div class="link-group">
              <span class="chip" style="background:var(--blue-l);color:var(--blue-d)">Tech-driven Business Architect</span>
              ${codeLinkPill('doc', 'GitHub 저장소', REPO_URL)}
              ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            </div>
            <div class="h3" style="margin-top:10px">오상훈 대표 <span class="b2" style="font-weight:600">· 22년 차 SI 아키텍트 &amp; AI 실전 강사</span></div>
          </div>
          <div style="display:flex;gap:12px;flex:none">
            <a href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">LinkedIn</div>
            </a>
            <a href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_facebook.svg" alt="Facebook QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">Facebook</div>
            </a>
          </div>
        </div>
        <div class="h4" style="margin:14px 0 10px">주요 경력 &amp; 이 웹 PPT의 3가지 특징</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="강사 경력 및 강의 특징 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col" style="width:220px">구분</th><th scope="col">핵심 내용</th></tr></thead>
            <tbody>
              <tr><th scope="row">엔터프라이즈 SI</th><td>22년 차 대형 SI 프로젝트 리드 (Samsung, SK, LG 등) 및 아키텍처 설계</td></tr>
              <tr><th scope="row">실전 교육 PM</th><td>AI 전문 교육 PM · 누적 <b>7,000시간+</b> 강의 및 기업 AX 컨설팅</td></tr>
              <tr><th scope="row">선수 지식</th><td><b>Python 기초</b> · <b>PyTorch 텐서 기초</b> (복잡한 수식 유도 없이 직관 중심 설명)</td></tr>
              <tr><th scope="row">PPT 구성 원칙</th><td><b>다이어그램과 비교표</b> 중심 · 긴 코드 대신 <b>GitHub 링크</b>로 바로 열기</td></tr>
              <tr><th scope="row">실행 환경</th><td>Docker / Colab / 로컬 어디서나 <code>generate_dummy_video.py</code>로 오프라인 검증</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['AX', 'AI Transformation'], ['SI', 'System Integration'], ['PM', 'Project Manager']]);
    },
  });

  DECK.slide({
    id: 'prologue-why-track',
    part: 'prologue',
    chap: '왜 트래킹이 필요한가?',
    theme: 'night',
    dots: true,
    title: '단순 객체탐지의 한계 = 매 프레임 ID 깜빡임 (단축키 A로 공개)',
    notes: '동영상에서 매 프레임마다 YOLO로 객체탐지만 수행하면 같은 작업자·부품도 프레임마다 서로 다른 객체로 취급됩니다. A 키 또는 버튼 클릭으로 핵심 문구를 공개합니다.',
    build(el, A) {
      const box = h('div', 'abs', el);
      box.style.cssText = 'left:80px;top:210px;width:1760px;text-align:center';
      chip(box, 'PRESS [A] TO REVEAL', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });

      const eq = h('div', 'prob-eq', box,
        '<span>프레임별 객체탐지</span>' +
        '<span class="prob-op-wrap"><span class="prob-op-top">ID 연결 없이 반복</span><span class="prob-op">=</span></span>' +
        '<button type="button" class="prob-reveal" data-revealed="false" aria-pressed="false" aria-label="핵심 결과 공개 토글"><span class="prob-word">카운팅 30배 중복 폭발</span><span class="prob-mask">? (Press A)</span></button>');
      const btn = eq.querySelector('.prob-reveal');
      btn.addEventListener('click', () => {
        const nextState = btn.getAttribute('data-revealed') !== 'true';
        btn.setAttribute('data-revealed', String(nextState));
        btn.setAttribute('aria-pressed', String(nextState));
      });

      h('div', 'b1', box, '1초짜리 30fps 영상에서 작업자 1명이 걸어가면 탐지 결과는 30개의 박스일 뿐입니다.<br><b>전이학습(Ch.01~02) → 정확한 탐지(Ch.03~04) → 고유 ID 추적 &amp; 공간 관제(Ch.05~07)</b>로 연결해야 진짜 현업 시스템이 됩니다.').style.cssText = 'margin-top:46px;color:#AEB8D3;line-height:1.6';
      A(box, 'up', 0.08, { dur: 0.42 });

      abbr(el, [['MOT', 'Multi-Object Tracking (다중 객체 추적)'], ['ID', 'Identity (객체 고유 식별자)'], ['FPS', 'Frames Per Second']]);
    },
  });

  DECK.slide({
    id: 'prologue-principles',
    part: 'prologue',
    chap: '4대 실전 원칙',
    theme: 'paper',
    title: '초급자가 꼭 지키는 탐지·트래킹 4대 실전 원칙',
    notes: '전이학습부터 실시간 MOT까지 초급자가 가장 자주 겪는 4가지 실수를 막기 위한 원칙입니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · 4 ENGINEERING RULES', '초급자가 꼭 지키는 <span class="hl">탐지·트래킹 4대 실전 원칙</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 230, pad: 18,
        svg: UI.chainSvg([
          { badge: '원칙 1', title: '사전학습 백본 재사용', sub: '데이터 적을수록 Freeze 우선', tone: 'blue' },
          { badge: '원칙 2', title: '정확도·중복 지표 검증', sub: 'IoU · NMS · mAP@50 확인', tone: 'green' },
          { badge: '원칙 3', title: '데이터셋·임계값 점검', sub: 'YAML · Conf/IoU 프로파일', tone: 'amber' },
          { badge: '원칙 4', title: 'ID 연속성 · 공간 규칙', sub: 'Kalman · ByteTrack · ROI', tone: 'violet' },
        ], { boxH: 112, gap: 60 }),
        boxH: 192,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 452, w: 1720, h: 448, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="탐지·트래킹 4대 실전 원칙 비교표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:240px">원칙</th><th scope="col" style="width:360px">자주 하는 실수</th><th scope="col">안전한 해결 습관</th><th scope="col" style="width:210px">관련 챕터</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">1. 백본 재사용</th><td>수백 장 불량 데이터로 처음부터 학습해 심각한 과적합</td><td>Feature Extraction으로 시작해 점진적 Unfreeze·차등 LR</td><td>Ch.01 · Ch.02</td></tr>
            <tr><th scope="row">2. 지표 기반 평가</th><td>Accuracy만 봐서 박스 위치 오차·중복 검출을 놓침</td><td>IoU·NMS·PR·mAP@50으로 정량 검증(단, mAP@50은 정밀도에 관대)</td><td>Ch.03 · Ch.04</td></tr>
            <tr><th scope="row">3. 사전 무결성 검사</th><td>깨진 라벨·잘못된 YAML 경로로 수 시간 학습 실패</td><td><code>yolo_dataset_sanity_checker.py</code>로 사전 차단(오라벨은 사람 검수)</td><td>Ch.04 · Ch.05</td></tr>
            <tr><th scope="row">4. ID 유지·관제</th><td>단일 프레임·SORT로 가려진 객체 ID가 끊기고 중복 계수</td><td>ByteTrack 저신뢰 2차 매칭 + ROI/라인(장기 가림은 Re-ID)</td><td>Ch.06 · Ch.07</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['IoU', 'Intersection over Union'], ['NMS', 'Non-Maximum Suppression'], ['mAP', 'Mean Average Precision']]);
    },
  });

  DECK.slide({
    id: 'prologue-samples',
    part: 'prologue',
    chap: '더미 영상 & 공통 모듈',
    theme: 'white',
    title: '외부 다운로드 없이 즉시 실행하는 더미 영상 & 공통 모듈',
    notes: 'data/generate_dummy_video.py와 shared/ 공통 모듈 덕분에 인터넷이나 GPU가 없어도 모든 챕터의 탐지·트래킹 흐름을 즉시 실행할 수 있습니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · SELF-CONTAINED ENVIRONMENT', '외부 파일 없이 즉시 실행되는 <span class="hb">더미 영상 &amp; 공통 모듈</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = diagramCard(el, {
        x: 100, y: 206, w: 760, h: 618, pad: 22,
        title: '오프라인 검증 데이터·모듈 구조',
        badge: 'CPU 즉시 실행',
        badgeBg: '#D5F2E6',
        badgeFg: '#0B8A5F',
        svg: UI.branchSvg({
          source: { title: 'generate_dummy_video.py', sub: '외부 다운로드 0건', tone: 'slate' },
          rowH: 98,
          rowGap: 24,
          curveW: 54,
          branches: [
            { title: '더미 물류·제조 영상', sub: '이동 객체 MP4 (궤적·교차)', tone: 'blue' },
            { title: '탐지 결과 JSON', sub: '프레임별 BBox · 점수 목록', tone: 'amber' },
            { title: 'YOLO 미니 데이터셋', sub: 'images / labels / data.yaml', tone: 'teal' },
            { title: 'shared/ 핵심 코어', sub: 'IoU · NMS · mAP · SORT', tone: 'violet' },
          ],
          ariaLabel: '더미 영상 생성기 및 공통 모듈 4분기 다이어그램',
        }),
        boxH: 520,
      });
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 886, y: 206, w: 934, h: 618, pad: 24 });
      right.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px">
          <div class="h4">핵심 스크립트 &amp; 공통 모듈</div>
          <div class="link-group">
            ${codeLinkPill('py', 'generate_dummy_video.py', 'data/generate_dummy_video.py')}
            ${codeLinkPill('doc', 'shared/README.md', 'shared/README.md')}
          </div>
        </div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="더미 영상 및 shared 공통 모듈 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col">파일 경로</th><th scope="col">역할</th><th scope="col">사용 챕터</th></tr></thead>
            <tbody>
              <tr><th scope="row">data/generate_dummy_video.py</th><td>이동 객체 MP4, 탐지 JSON, YOLO 미니셋 생성</td><td>Ch.04 ~ Ch.07</td></tr>
              <tr><th scope="row">shared/config.py</th><td>공통 경로, 시드, 하이퍼파라미터 관리</td><td>전 챕터 공통</td></tr>
              <tr><th scope="row">shared/metrics_core.py</th><td>IoU, NMS, PR/AP, mAP@50, SORT/ByteTrack</td><td>Ch.03 · Ch.06</td></tr>
              <tr><th scope="row">shared/draw_utils.py</th><td>박스·궤적·ROI 폴리곤 헤드리스 시각화</td><td>Ch.03 ~ Ch.07</td></tr>
              <tr><th scope="row">shared/model_hub.py</th><td>오프라인 폴백 모델 및 백본 로더</td><td>Ch.01 ~ Ch.05</td></tr>
              <tr><th scope="row">dockers/docker-compose.yml</th><td>재현 가능한 컨테이너 실행 환경</td><td>전 챕터 공통</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">다음 단계</span><span>우측 상단 <b>Home</b> 또는 <code>lecture.html</code>로 이동해 Part 1부터 36장 본편 강의를 시작하세요.</span>`);
      A(kc, 'up', 0.28, { dur: 0.4 });

      abbr(el, [['YAML', 'YAML Ain’t Markup Language'], ['SORT', 'Simple Online and Realtime Tracking'], ['ROI', 'Region of Interest']]);
    },
  });
})();
