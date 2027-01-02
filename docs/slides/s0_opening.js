(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'cover',
    part: 'opening',
    chap: '과정 표지',
    theme: 'night',
    dots: true,
    noChrome: true,
    title: '전이학습·객체탐지 & 실시간 트래킹 (3 Parts · 7 Chapters)',
    notes: '메인 강의 웹 PPT 표지입니다. 좌우 방향키/Space로 이동하며 O키로 전체 목차를 열 수 있습니다. 모든 코드는 GitHub 링크로 연결됩니다.',
    build(el, A) {
      const tag = h('div', 'row abs', el);
      tag.style.cssText = 'left:110px;top:92px;gap:12px;flex-wrap:wrap';
      chip(tag, '3 Parts · 7 Chapters (36 Slides)', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });
      chip(tag, 'PyTorch · HF · timm · YOLO · ByteTrack', { bg: 'rgba(47,107,255,.22)', fg: '#9DBBFF' });
      chip(tag, '초급자 맞춤 · 다이어그램 & 표 중심', { bg: 'rgba(124,92,255,.22)', fg: '#C7B8FF' });
      A(tag, 'fade', 0, { dur: 0.4 });

      const qrBox = h('div', 'row abs', el);
      qrBox.style.cssText = 'right:110px;top:170px;gap:18px';
      qrBox.innerHTML = `<a class="qr-slide-card" href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드"><span>LinkedIn</span>
        </a>
        <a class="qr-slide-card" href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_facebook.svg" alt="Facebook QR 코드"><span>Facebook</span>
        </a>`;
      A(qrBox, 'fade', 0.2, { dur: 0.42 });

      const hero = h('div', 'abs', el);
      hero.style.cssText = 'left:110px;top:215px;width:1280px';
      h('h1', 'h1', hero, '전이학습·객체탐지 &amp; 실시간 트래킹:<br><span class="hl">백본 선택에서 공간 관제까지</span>').style.cssText = 'font-size:56px;line-height:1.2';
      h('div', 'b1', hero, '제조 공정 작업자·부품 탐지와 물류 CCTV 다중 객체 추적으로 배우는 <b>Part 1(아키텍처·전이학습)</b> · <b>Part 2(지표·YOLO·분할)</b> · <b>Part 3(비디오 MOT·ByteTrack·관제)</b>').style.cssText = 'margin-top:26px;color:#AEB8D3;font-size:24.5px;line-height:1.58';
      A(hero, 'up', 0.12, { dur: 0.48 });

      const infoCard = card(el, { x: 110, y: 635, w: 1700, h: 270, pad: 28 });
      infoCard.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap">
          <div class="h4">빠른 시작 가이드 &amp; 저장소 핵심 링크</div>
          <div class="link-group">
            ${codeLinkPill('doc', '저장소 README', 'README.md')}
            ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            ${codeLinkPill('py', '더미 영상 생성기', 'data/generate_dummy_video.py')}
            ${codeLinkPill('doc', '전체 교안 허브', 'docs/README.md')}
          </div>
        </div>
        <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:20px">
          <div class="mini-card"><strong>1. 왜 쓰는가 · 한계 극복</strong><span>다이어그램·비교표로 적용 업무와 이전 기법의 한계·해결을 먼저 익힙니다.</span></div>
          <div class="mini-card"><strong>2. GitHub 코드 바로가기</strong><span>각 챕터 마지막 장에서 <code>.ipynb</code> / <code>.py</code> 파일을 새 탭으로 바로 엽니다.</span></div>
          <div class="mini-card"><strong>3. 키보드 단축키</strong><span><code>→/Space</code> 다음 · <code>←</code> 이전 · <code>O</code> 전체 목차 · <code>P</code> 발표자 창</span></div>
        </div>`;
      A(infoCard, 'up', 0.25, { dur: 0.45 });

      abbr(el, [['HF', 'Hugging Face'], ['MOT', 'Multi-Object Tracking'], ['ROI', 'Region of Interest']], { noChrome: true });
    },
  });

  DECK.slide({
    id: 'e2e-architecture',
    part: 'opening',
    chap: '전체 파이프라인 지도',
    theme: 'white',
    title: '전체 아키텍처: 사전학습 백본이 실시간 관제 대시보드가 되기까지',
    notes: '사전학습 백본에서 출발해 전이학습, 탐지 평가, 커스텀 YOLO, 다중 객체 추적, 공간 관제로 이어지는 5단계 엔드투엔드 파이프라인입니다.',
    build(el, A) {
      const T = title(el, 'SYSTEM OVERVIEW · END-TO-END PIPELINE', '사전학습 백본이 <span class="hb">실시간 공간 관제</span>가 되기까지', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 276, pad: 20,
        title: '5단계 End-to-End 탐지 · 트래킹 파이프라인',
        svg: UI.chainSvg([
          { badge: 'STAGE 1', title: '백본·HF 파이프', sub: 'Ch.01 CNN / ViT', tone: 'slate' },
          { badge: 'STAGE 2', title: '전이학습·튜닝', sub: 'Ch.02 Freeze / LR', tone: 'blue' },
          { badge: 'STAGE 3', title: '탐지 지표·YOLO', sub: 'Ch.03~04 mAP·Seg', tone: 'amber' },
          { badge: 'STAGE 4', title: 'MOT·칼만·매칭', sub: 'Ch.05~06 ByteTrack', tone: 'violet' },
          { badge: 'STAGE 5', title: '공간 분석·관제', sub: 'Ch.07 ROI·카운팅', tone: 'green' },
        ], { boxH: 118, gap: 50 }),
        boxH: 196,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 498, w: 1720, h: 402, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="파트별 입출력 데이터 변화 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:170px">파트</th><th scope="col" style="width:220px">챕터</th><th scope="col">입력 상태</th><th scope="col">핵심 처리</th><th scope="col">출력 결과</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td>Ch.01 · Ch.02</td><td>소량 제조 부품 이미지</td><td>백본 선택 · Freeze/차등 LR (과적합 해소)</td><td>도메인 특화 분류 모델 (위치 미파악→Part 2)</td></tr>
            <tr><th scope="row">Part 2</th><td>Ch.03 · Ch.04</td><td>라벨링된 현장 이미지셋</td><td>IoU/NMS/mAP@50 · YOLO/Seg/RT-DETR (실시간 탐지)</td><td>검증된 탐지·분할 모델 (ID 부재→Part 3)</td></tr>
            <tr><th scope="row">Part 3</th><td>Ch.05 ~ Ch.07</td><td>연속 CCTV 동영상 프레임</td><td>임계값 스윕 · ByteTrack · ROI/라인 (가림·중복 해소)</td><td>고유 ID 궤적 &amp; 실시간 관제 이벤트</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['LR', 'Learning Rate (학습률)'], ['RT-DETR', 'Real-Time DEtection TRansformer'], ['MOT', 'Multi-Object Tracking']]);
    },
  });

  DECK.slide({
    id: 'master-curriculum',
    part: 'opening',
    chap: '3 Parts · 7 Chapters 편성표',
    theme: 'paper',
    title: '3 Parts · 7 Chapters 마스터 편성표 & GitHub 바로가기',
    notes: '전체 7개 챕터의 핵심 개념, 현장 적용 사례, GitHub 교안/코드 폴더를 한눈에 볼 수 있습니다.',
    build(el, A) {
      const T = title(el, 'CURRICULUM MAP · 3 PARTS · 7 CHAPTERS', '한눈에 보는 <span class="hl">7개 챕터</span> 마스터 편성표', { y: 44 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 188, w: 1720, h: 724, pad: 20 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="7개 챕터 마스터 편성표">
        <table class="tbl tbl-xs">
          <thead>
            <tr>
              <th scope="col" style="width:110px">Part</th>
              <th scope="col" style="width:240px">챕터</th>
              <th scope="col">초급자 핵심 개념</th>
              <th scope="col" style="width:250px">현장 적용 사례</th>
              <th scope="col" style="width:280px">바로가기</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td><b>Ch.01</b> 비전 백본·HF</td><td>CNN vs ViT, HF Pipeline, timm 벤치마크</td><td>빠른 프로토타입 분류·탐지</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch01_vision_arch_hf.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch01_vision_arch_hf', true)}</div></td></tr>
            <tr><th scope="row">Part 1</th><td><b>Ch.02</b> 전이학습·튜닝</td><td>Freeze, Unfreeze, 차등 LR, 불균형 Trainer</td><td>소량 불량 부품 파인튜닝</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch02_transfer_finetuning.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch02_transfer_finetuning', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.03</b> 탐지 평가지표</td><td>IoU, NMS, Precision-Recall, AP, mAP@50</td><td>오탐(FP)·미탐(FN) 진단</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch03_detection_metrics.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch03_detection_metrics', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.04</b> YOLO·분할</td><td>YAML 점검, MLflow, YOLO-Seg, RT-DETR</td><td>작업자·부품 커스텀 탐지</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch04_yolo_custom_seg.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch04_yolo_custom_seg', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.05</b> 비디오 MOT</td><td>프레임 탐지, Conf/IoU 프로파일, 탐지 vs 추적</td><td>CCTV FPS·정밀도 균형</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch05_video_detection_mot.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch05_video_detection_mot', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.06</b> 칼만·트래커</td><td>2D 칼만, 헝가리안, SORT/ByteTrack/BoT-SORT</td><td>가려짐에도 ID 유지</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch06_kalman_sort_bytetrack.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch06_kalman_sort_bytetrack', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.07</b> 공간 관제</td><td>궤적, ROI 침입, 라인 카운팅, Supervision</td><td>위험구역 경보·물량 집계</td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch07_spatial_counting_app.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch07_spatial_counting_app', true)}</div></td></tr>
          </tbody>
        </table>
      </div>
      <div class="key-callout" style="position:relative;left:auto;right:auto;top:auto;margin-top:14px">
        <span class="kc-badge">파일 구성</span>
        <span>모든 챕터는 <b>L1_intro</b>(기초 <code>.ipynb</code> + <code>.py</code> 1:1 쌍 20개)와 <b>L2_practice / L3_advanced</b>(실무 통합 <code>.py</code>)로 구성되어 있습니다.</span>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['FP', 'False Positive (오탐)'], ['FN', 'False Negative (미탐)'], ['ReID', 'Re-Identification (재식별)']]);
    },
  });
})();
