(function () {
  const { title, card, abbr, diagramCard, partDividerSlide, vizLayout, codeNavSlide } = UI;

  // Part 1 Divider
  DECK.slide({
    id: 'p1-intro',
    part: 'p1',
    chap: 'Part 1 인트로',
    theme: 'ink',
    dots: true,
    title: 'Part 1 · 비전 아키텍처 & 전이학습 (Ch.01~02)',
    notes: 'Part 1에서는 CNN과 ViT의 직관적 차이, Hugging Face/timm 사전학습 모델 활용법, 그리고 적은 데이터로 높은 성능을 내는 전이학습 전략을 배웁니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 1 · CH.01 ~ CH.02',
        heading: '비전 아키텍처 &amp; <span class="hl">전이학습</span>',
        badge: '2 Chapters · 8 Slides',
        badgeBg: 'rgba(47,107,255,.22)',
        badgeFg: '#9DBBFF',
        diagramTitle: 'Part 1 처리 흐름',
        steps: [
          { badge: '01', title: '도메인 이미지', sub: '부품 · 작업자 소량셋', tone: 'slate' },
          { badge: '02', title: 'Ch.01 백본 선택', sub: 'CNN vs ViT / timm', tone: 'blue' },
          { badge: '03', title: 'HF Pipeline 추론', sub: '3줄로 분류·탐지 확인', tone: 'teal' },
          { badge: '04', title: 'Ch.02 백본 동결', sub: 'Feature Extraction', tone: 'amber' },
          { badge: '05', title: '단계적 Unfreeze', sub: '차등 학습률 미세조정', tone: 'violet' },
          { badge: '06', title: '불균형 대응 모델', sub: 'HF Trainer + 가중치', tone: 'green' },
        ],
        tableTitle: 'Part 1 포함 챕터',
        rows: [
          ['Ch.01', '비전 백본과 HF Pipeline', 'CNN vs ViT, Hugging Face 분류·탐지, timm 벤치마크', 'chapters/ch01_vision_arch_hf'],
          ['Ch.02', '전이학습과 Fine-tuning', 'Feature Extraction, Layer Unfreeze, 차등 LR, 불균형 학습', 'chapters/ch02_transfer_finetuning'],
        ],
        highlights: [
          ['초급자 핵심 직관', '이미 수백만 장을 학습한 "거인의 어깨(사전학습 가중치)" 위에 내 업무만 덧씌우기'],
          ['현업 핵심 기술', '소량 데이터 처음부터 학습 과적합 → Freeze·차등 LR로 해소(위치 탐지는 Part 2)'],
        ],
        callout: '수백 장뿐인 현장 사진으로 어떻게 딥러닝 모델을 안정적으로 학습시킬 수 있을까?',
        abbr: [['CNN', 'Convolutional Neural Network'], ['ViT', 'Vision Transformer'], ['LR', 'Learning Rate']],
      });
    },
  });

  // =========================================================================
  // Ch.01: 대표 비전 아키텍처와 HF Pipeline (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch01-concept',
    part: 'p1',
    chap: 'Ch.01 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.01 · CNN(지역 패턴) vs ViT(전역 관계) 직관 비교',
    notes: 'CNN은 작은 돋보기로 가장자리·질감을 쌓아 올리고, ViT는 이미지를 패치로 잘라 전체 패치 간 관계를 어텐션으로 계산합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.01 VISION BACKBONES & HF', 'CNN과 ViT는 이미지를 <span class="hb">어떻게 다르게 볼까요?</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">지역 필터(CNN) vs 패치 어텐션(ViT) 구조 도식</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 430" role="img" aria-label="CNN 지역 합성곱 필터와 ViT 패치 어텐션 비교 도식">
            <rect x="20" y="20" width="390" height="390" rx="18" fill="#EFF6FF" stroke="#60A5FA" stroke-width="2.2"/>
            <text x="215" y="56" dy="0.35em" text-anchor="middle" font-size="22" font-weight="800" fill="#1E3A8A">CNN (ResNet · ConvNeXt)</text>
            <rect x="64" y="96" width="120" height="120" rx="10" fill="#DBEAFE" stroke="#2563EB" stroke-width="2"/>
            <rect x="96" y="128" width="44" height="44" rx="4" fill="#2563EB" fill-opacity="0.35" stroke="#1D4ED8" stroke-width="2.5"/>
            <text x="124" y="242" dy="0.35em" text-anchor="middle" font-size="15" font-weight="700" fill="#1E40AF">3×3 작은 돋보기</text>
            <line x1="196" y1="156" x2="246" y2="156" stroke="#2563EB" stroke-width="3"/>
            <polygon points="246,148 262,156 246,164" fill="#2563EB"/>
            <rect x="272" y="106" width="96" height="96" rx="10" fill="#FFFFFF" stroke="#2563EB" stroke-width="2"/>
            <text x="320" y="146" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#1E3A8A">특징 맵</text>
            <text x="320" y="172" dy="0.35em" text-anchor="middle" font-size="14" font-weight="600" fill="#3B82F6">계층 누적</text>
            <rect x="46" y="280" width="338" height="106" rx="12" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.6"/>
            <text x="215" y="314" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#1E3A8A">1층: 선/엣지 → 중간층: 질감/모양</text>
            <text x="215" y="346" dy="0.35em" text-anchor="middle" font-size="15" font-weight="600" fill="#334155">적은 데이터에서도 안정적 학습</text>

            <rect x="450" y="20" width="390" height="390" rx="18" fill="#F5F3FF" stroke="#A78BFA" stroke-width="2.2"/>
            <text x="645" y="56" dy="0.35em" text-anchor="middle" font-size="22" font-weight="800" fill="#4C1D95">ViT (Vision Transformer)</text>
            <g stroke="#7C3AED" stroke-width="2" fill="#EDE9FE">
              <rect x="494" y="96" width="40" height="40" rx="4"/><rect x="536" y="96" width="40" height="40" rx="4"/><rect x="578" y="96" width="40" height="40" rx="4"/>
              <rect x="494" y="138" width="40" height="40" rx="4"/><rect x="536" y="138" width="40" height="40" rx="4" fill="#C4B5FD"/><rect x="578" y="138" width="40" height="40" rx="4"/>
              <rect x="494" y="180" width="40" height="40" rx="4"/><rect x="536" y="180" width="40" height="40" rx="4"/><rect x="578" y="180" width="40" height="40" rx="4"/>
            </g>
            <text x="556" y="242" dy="0.35em" text-anchor="middle" font-size="15" font-weight="700" fill="#5B21B6">16×16 패치 분할</text>
            <line x1="630" y1="156" x2="680" y2="156" stroke="#7C3AED" stroke-width="3"/>
            <polygon points="680,148 696,156 680,164" fill="#7C3AED"/>
            <rect x="706" y="106" width="96" height="96" rx="10" fill="#FFFFFF" stroke="#7C3AED" stroke-width="2"/>
            <text x="754" y="146" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#4C1D95">전역 연결</text>
            <text x="754" y="172" dy="0.35em" text-anchor="middle" font-size="14" font-weight="600" fill="#7C3AED">Attention</text>
            <rect x="476" y="280" width="338" height="106" rx="12" fill="#FFFFFF" stroke="#C4B5FD" stroke-width="1.6"/>
            <text x="645" y="314" dy="0.35em" text-anchor="middle" font-size="16" font-weight="800" fill="#4C1D95">멀리 떨어진 패치 관계를 한 번에</text>
            <text x="645" y="346" dy="0.35em" text-anchor="middle" font-size="15" font-weight="600" fill="#334155">대규모 사전학습 시 최고 정확도</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자가 기억할 4가지 핵심</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>1. 백본 (Backbone) = 눈 역할</strong><span>이미지를 의미 있는 숫자 벡터(특징)로 압축하는 앞단 신경망입니다.</span></div>
          <div class="mini-card"><strong>2. 헤드 (Head) = 판단 역할</strong><span>백본이 뽑은 특징을 보고 "불량/정상" 분류나 박스 좌표를 예측합니다.</span></div>
          <div class="mini-card"><strong>3. Hugging Face Pipeline</strong><span>전처리·추론·후처리를 하나로 묶어 이미지 분류/탐지를 빠르게 검증합니다.</span></div>
          <div class="mini-card"><strong>4. timm (PyTorch Image Models)</strong><span>수백 개 최신 백본을 동일한 인터페이스로 교체·벤치마크할 수 있습니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">선택 팁</span><span>처음에는 <b>ResNet18/MobileNetV3</b>로 빠르게 기준선을 잡고, 정확도가 부족할 때 <b>ConvNeXt·ViT</b>로 확장하세요.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['CNN', 'Convolutional Neural Network'], ['ViT', 'Vision Transformer'], ['HF', 'Hugging Face']]);
    },
  });

  DECK.slide({
    id: 'ch01-table',
    part: 'p1',
    chap: 'Ch.01 백본 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.01 · 대표 비전 백본 4종 선택 분기 & 비교표',
    notes: '추론 속도, 파라미터 수, 정확도, 배포 환경에 따라 resnet18, mobilenet_v3, convnext, vit 중 어떤 백본을 고를지 정리합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.01 BACKBONE COMPARISON', '목적과 자원에 맞는 <span class="hl">대표 백본 4종 선택 가이드</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 196, w: 780, h: 690, pad: 22,
        title: '목적별 백본 선택 분기',
        badge: '1 → 4 분기',
        badgeBg: '#DCE6FF',
        badgeFg: '#1E4FD0',
        svg: UI.branchSvg({
          source: { title: '내 프로젝트 조건은?', sub: '속도 · 메모리 · 정확도', tone: 'slate' },
          rowH: 102,
          rowGap: 24,
          curveW: 52,
          branches: [
            { edge: '가장 쉬운 기준선', title: 'resnet18', sub: '안정적 학습 · 실습 표준', tone: 'blue' },
            { edge: '엣지 · 실시간 CPU', title: 'mobilenet_v3', sub: '초경량 · 모바일/임베디드', tone: 'green' },
            { edge: '고정밀 현대 CNN', title: 'convnext', sub: 'ViT 철학 반영 · 강한 질감', tone: 'amber' },
            { edge: '전역 문맥 · 대형셋', title: 'vit', sub: '패치 어텐션 · GPU 권장', tone: 'violet' },
          ],
          ariaLabel: '목적별 백본 4분기 선택 다이어그램',
        }),
        boxH: 595,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 906, y: 196, w: 914, h: 690, pad: 24 });
      tblCard.innerHTML = `<div class="h4" style="margin-bottom:14px">대표 백본 4종 특성 비교표</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="대표 백본 4종 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr>
                <th scope="col" style="width:180px">백본</th>
                <th scope="col" style="width:130px">계열</th>
                <th scope="col" style="width:130px">연산량</th>
                <th scope="col">강점</th>
                <th scope="col">추천 상황</th>
              </tr>
            </thead>
            <tbody>
              <tr><th scope="row">resnet18</th><td>CNN</td><td>낮음</td><td>잔차 연결·기울기 소실 해소(소량 안정)</td><td>첫 베이스라인 · CPU 실습</td></tr>
              <tr><th scope="row">mobilenet_v3</th><td>경량 CNN</td><td>매우 낮음</td><td>Depthwise 합성곱·초고속(정확도 다소 양보)</td><td>엣지 장비 · 실시간 전처리</td></tr>
              <tr><th scope="row">convnext</th><td>현대 CNN</td><td>중간~높음</td><td>대형 커널·높은 질감 표현(연산 증가)</td><td>미세 결함 · 산업 검사</td></tr>
              <tr><th scope="row">vit</th><td>Transformer</td><td>높음</td><td>전역 문맥 파악(소량 데이터 과적합 주의)</td><td>대규모 사전학습 · 복잡 장면</td></tr>
            </tbody>
          </table>
        </div>
        <div class="mini-card-grid" style="margin-top:20px">
          <div class="mini-card"><strong>실측 검증 (추정 한계 극복)</strong><span>파라미터만 보지 말고 <code>timm_backbone_benchmark.py</code>로 실제 latency를 비교합니다.</span></div>
          <div class="mini-card"><strong>남은 한계 → Ch.2 연결</strong><span>범용 가중치·소량 ViT 과적합 한계는 Ch.2 전이학습으로 해결합니다.</span></div>
        </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['HF', 'Hugging Face'], ['timm', 'PyTorch Image Models'], ['FPS', 'Frames Per Second']]);
    },
  });

  DECK.slide({
    id: 'ch01-viz',
    part: 'p1',
    chap: 'Ch.01 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.01 · 시각화 대시보드: 비전 아키텍처 & HF Pipeline',
    notes: '다크 테마 대시보드에서 CNN/ViT/HF/timm 핵심 지표와 비교표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 1 · CH.01 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">비전 백본 &amp; HF 파이프라인</span>',
        href: 'viz/ch01_vision_arch_hf.html',
        iframeTitle: 'Ch.01 대표 비전 아키텍처와 HF Pipeline 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>CNN vs ViT</b>: 지역 질감은 CNN, 화면 전체 관계는 ViT가 강합니다.',
          '<b>HF Pipeline</b>: <code>image-classification</code>과 <code>object-detection</code>을 동일 패턴으로 호출합니다.',
          '<b>timm 벤치마크</b>: 파라미터 수만 보지 말고 실제 추론 지연(ms)을 함께 비교하세요.',
        ],
        noteTitle: '초급자 주의사항',
        note: '오프라인/제한 환경에서는 shared/model_hub.py가 자동으로 로컬 폴백을 지원합니다.',
        links: [
          ['doc', 'Ch.01 교안', 'docs/ch01_vision_arch_hf.md'],
          ['l2', 'timm 벤치마크', 'chapters/ch01_vision_arch_hf/L2_practice/timm_backbone_benchmark.py'],
        ],
        abbr: [['MS', 'Milliseconds (추론 지연 단위)'], ['HF', 'Hugging Face']],
      });
    },
  });

  DECK.slide({
    id: 'ch01-code',
    part: 'p1',
    chap: 'Ch.01 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.01 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.01의 L1_intro 3쌍(.ipynb/.py)과 L2_practice 2개 스크립트를 GitHub 새 탭으로 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 1 · CH.01 CODE HUB',
        heading: 'Ch.01 <span class="hl">비전 아키텍처 &amp; HF</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: 'CNN/ViT 개요', sub: '구조·파라미터 비교', tone: 'blue' },
          { badge: 'L1-02', title: 'HF 이미지 분류', sub: 'Pipeline 추론', tone: 'teal' },
          { badge: 'L1-03', title: 'HF 객체탐지', sub: '박스·라벨 출력', tone: 'amber' },
          { badge: 'L2', title: '분류 워크플로·벤치', sub: 'timm 성능 비교', tone: 'green' },
        ],
        docPath: 'docs/ch01_vision_arch_hf.md',
        readmePath: 'chapters/ch01_vision_arch_hf/README.md',
        vizHref: 'viz/ch01_vision_arch_hf.html',
        files: [
          { level: 'L1_intro', title: '01_cnn_vit_overview', desc: 'CNN과 ViT의 입력·특징 추출·파라미터 구조 비교', output: '구조 요약 로그', links: [['ipynb', '.ipynb', 'chapters/ch01_vision_arch_hf/L1_intro/01_cnn_vit_overview.ipynb'], ['py', '.py', 'chapters/ch01_vision_arch_hf/L1_intro/01_cnn_vit_overview.py']] },
          { level: 'L1_intro', title: '02_hf_image_classification', desc: 'Hugging Face image-classification 파이프라인 기초', output: 'top-k 클래스·확률', links: [['ipynb', '.ipynb', 'chapters/ch01_vision_arch_hf/L1_intro/02_hf_image_classification.ipynb'], ['py', '.py', 'chapters/ch01_vision_arch_hf/L1_intro/02_hf_image_classification.py']] },
          { level: 'L1_intro', title: '03_hf_object_detection', desc: 'Hugging Face object-detection으로 박스·점수 검출', output: '탐지 JSON·그림', links: [['ipynb', '.ipynb', 'chapters/ch01_vision_arch_hf/L1_intro/03_hf_object_detection.ipynb'], ['py', '.py', 'chapters/ch01_vision_arch_hf/L1_intro/03_hf_object_detection.py']] },
          { level: 'L2_practice', title: 'classification_workflow.py', desc: '데이터 로더부터 예측 저장까지 분류 전 과정 통합', output: '분류 리포트', links: [['l2', '.py', 'chapters/ch01_vision_arch_hf/L2_practice/classification_workflow.py']] },
          { level: 'L2_practice', title: 'timm_backbone_benchmark.py', desc: 'resnet18·mobilenet_v3·convnext·vit 속도·크기 벤치마크', output: '벤치마크 표', links: [['l2', '.py', 'chapters/ch01_vision_arch_hf/L2_practice/timm_backbone_benchmark.py']] },
        ],
        abbr: [['HF', 'Hugging Face'], ['CLI', 'Command-Line Interface']],
      });
    },
  });

  // =========================================================================
  // Ch.02: 전이학습과 Fine-tuning (4 Slides)
  // =========================================================================
  DECK.slide({
    id: 'ch02-concept',
    part: 'p1',
    chap: 'Ch.02 개념 & 도식 (1/4)',
    theme: 'white',
    title: 'Ch.02 · 전이학습 핵심: Freeze(고정) vs Unfreeze(미세조정)',
    notes: '사전학습 가중치를 버리지 않고 앞쪽 층은 고정(Freeze)해 일반 시각 특징을 유지하며, 헤드와 뒤쪽 층만 내 데이터에 맞게 학습하는 원리를 설명합니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.02 TRANSFER LEARNING', '전이학습의 핵심: <span class="hb">Freeze vs Unfreeze</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const svgCard = card(el, { x: 100, y: 205, w: 940, h: 615, pad: 24 });
      svgCard.innerHTML = `<div class="h4" style="margin-bottom:10px">단계별 가중치 동결/해제와 차등 학습률(Discriminative LR)</div>
        <div class="svg-diagram-wrap" style="height:520px">
          <svg viewBox="0 0 860 430" role="img" aria-label="Feature Extraction과 Layer Unfreezing 차등 학습률 구조 도식">
            <!-- Row 1: Feature Extraction -->
            <rect x="24" y="26" width="812" height="176" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
            <text x="54" y="60" dy="0.35em" font-size="19" font-weight="800" fill="#0F1B3D">1단계 · Feature Extraction (백본 Freeze)</text>
            <rect x="54" y="88" width="210" height="84" rx="12" fill="#E2E8F0" stroke="#64748B" stroke-width="2"/>
            <text x="159" y="120" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#334155">초기 층 (선·엣지)</text>
            <text x="159" y="148" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">🔒 Freeze (lr = 0)</text>
            <rect x="288" y="88" width="210" height="84" rx="12" fill="#E2E8F0" stroke="#64748B" stroke-width="2"/>
            <text x="393" y="120" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#334155">중간 층 (질감·형태)</text>
            <text x="393" y="148" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#475569">🔒 Freeze (lr = 0)</text>
            <rect x="522" y="88" width="276" height="84" rx="12" fill="#DCFCE7" stroke="#16A34A" stroke-width="2.4"/>
            <text x="660" y="120" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#166534">새 분류 헤드 (내 클래스)</text>
            <text x="660" y="148" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#15803D">🔥 학습 (lr = 1e-3)</text>

            <!-- Row 2: Unfreeze + Discriminative LR -->
            <rect x="24" y="228" width="812" height="176" rx="16" fill="#EFF6FF" stroke="#60A5FA" stroke-width="2"/>
            <text x="54" y="262" dy="0.35em" font-size="19" font-weight="800" fill="#1E3A8A">2단계 · Layer Unfreezing + 차등 학습률</text>
            <rect x="54" y="290" width="210" height="84" rx="12" fill="#DBEAFE" stroke="#3B82F6" stroke-width="2"/>
            <text x="159" y="322" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#1E3A8A">초기 층 (보존 중심)</text>
            <text x="159" y="350" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#1D4ED8">아주 작게 (lr = 1e-5)</text>
            <rect x="288" y="290" width="210" height="84" rx="12" fill="#FEF3C7" stroke="#D97706" stroke-width="2"/>
            <text x="393" y="322" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#78350F">상위 층 (도메인 적응)</text>
            <text x="393" y="350" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#B45309">중간 학습 (lr = 1e-4)</text>
            <rect x="522" y="290" width="276" height="84" rx="12" fill="#DCFCE7" stroke="#16A34A" stroke-width="2.4"/>
            <text x="660" y="322" dy="0.35em" text-anchor="middle" font-size="17" font-weight="800" fill="#166534">새 분류 헤드</text>
            <text x="660" y="350" dy="0.35em" text-anchor="middle" font-size="14" font-weight="700" fill="#15803D">적극 학습 (lr = 1e-3)</text>
          </svg>
        </div>`;
      A(svgCard, 'up', 0.1, { dur: 0.42 });

      const rightCard = card(el, { x: 1070, y: 205, w: 750, h: 615, pad: 26 });
      rightCard.innerHTML = `<div class="h4" style="margin-bottom:14px">초급자가 자주 묻는 4가지 질문</div>
        <div class="mini-card-grid" style="grid-template-columns:1fr;gap:14px">
          <div class="mini-card"><strong>왜 처음부터 전체 학습을 안 하나요?</strong><span>새 헤드의 큰 오차가 초기 층의 좋은 필터까지 망가뜨리기(Catastrophic Forgetting) 때문입니다.</span></div>
          <div class="mini-card"><strong>차등 학습률(Discriminative LR)이란?</strong><span>앞쪽 층은 작게, 뒤쪽 층과 헤드는 크게 학습률을 다르게 주는 기법입니다.</span></div>
          <div class="mini-card"><strong>정상 95% · 불량 5%일 때는?</strong><span>Weighted Loss / Oversampling으로 소수 클래스의 중요도를 높여 줍니다.</span></div>
          <div class="mini-card"><strong>언제 학습을 멈추나요?</strong><span>검증 손실(val loss)이나 Macro-F1이 더 이상 좋아지지 않을 때 Early Stopping합니다.</span></div>
        </div>`;
      A(rightCard, 'up', 0.18, { dur: 0.42 });

      const call = document.createElement('div');
      call.className = 'key-callout';
      call.innerHTML = `<span class="kc-badge">황금 규칙</span><span><b>헤드만 먼저 학습 → 상위 블록 Unfreeze → 차등 학습률 미세조정</b> 순서를 지키면 실패 확률이 크게 줄어듭니다.</span>`;
      el.appendChild(call);
      A(call, 'up', 0.26, { dur: 0.4 });

      abbr(el, [['LR', 'Learning Rate'], ['F1', 'Harmonic Mean of Precision & Recall'], ['HF', 'Hugging Face']]);
    },
  });

  DECK.slide({
    id: 'ch02-table',
    part: 'p1',
    chap: 'Ch.02 전략 비교표 (2/4)',
    theme: 'paper',
    title: 'Ch.02 · 데이터 규모별 전이학습 전략 선택 분기 & 비교표',
    notes: '내 데이터의 장 수와 도메인 유사도에 따라 Feature Extraction, Partial Unfreeze, Full Fine-tuning 중 최적 전략을 고릅니다.',
    build(el, A) {
      const T = title(el, 'PART 1 · CH.02 STRATEGY MATRIX', '데이터 규모별 <span class="hl">전이학습 3단계 전략 비교</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 196, w: 780, h: 690, pad: 22,
        title: '데이터 규모별 전략 선택 분기',
        badge: '1 → 3 분기',
        badgeBg: '#D5F2E6',
        badgeFg: '#0B8A5F',
        svg: UI.branchSvg({
          source: { title: '학습 데이터 규모는?', sub: '라벨링 이미지 수 기준', tone: 'slate' },
          rowH: 120,
          rowGap: 32,
          curveW: 54,
          branches: [
            { edge: '소량 (< 1,000장)', title: 'Feature Extraction', sub: '백본 전체 Freeze · 헤드만 학습', tone: 'blue' },
            { edge: '중간 (1천~1만장)', title: 'Partial Unfreeze', sub: '상위 블록 해제 + 차등 LR', tone: 'amber' },
            { edge: '대규모 (1만장+)', title: 'Full Fine-tuning', sub: '전체 해제 · Warmup + Cosine', tone: 'green' },
          ],
          ariaLabel: '데이터 규모별 전이학습 전략 3분기 다이어그램',
        }),
        boxH: 595,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 906, y: 196, w: 914, h: 690, pad: 24 });
      tblCard.innerHTML = `<div class="h4" style="margin-bottom:14px">전이학습 3가지 전략 정밀 비교표</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="전이학습 3가지 전략 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr>
                <th scope="col" style="width:190px">전략</th>
                <th scope="col" style="width:150px">학습 대상</th>
                <th scope="col" style="width:140px">과적합 위험</th>
                <th scope="col" style="width:140px">학습 속도</th>
                <th scope="col">핵심 팁</th>
              </tr>
            </thead>
            <tbody>
              <tr><th scope="row">Feature Extraction</th><td>Head만</td><td>매우 낮음</td><td>매우 빠름</td><td>소량 과적합 해소(도메인 차 크면 표현 부족)</td></tr>
              <tr><th scope="row">Partial Unfreeze</th><td>상위 블록 + Head</td><td>보통</td><td>빠름</td><td>특징 파괴 방지(차등 LR 1e-5/1e-4/1e-3)</td></tr>
              <tr><th scope="row">Full Fine-tuning</th><td>전체 레이어</td><td>높음</td><td>느림</td><td>대규모 전용(증강·Warmup 필수, 위치→Ch.3)</td></tr>
            </tbody>
          </table>
        </div>
        <div class="mini-card-grid" style="margin-top:20px">
          <div class="mini-card"><strong>불균형 극복 (정상 99% vs 불량 1%)</strong><span>일반 CE 착시를 <code>hf_trainer_imbalanced.py</code> 가중 손실·Macro-F1로 보완합니다.</span></div>
          <div class="mini-card"><strong>남은 한계 → Ch.3 연결</strong><span>이미지 분류는 결함 위치·개수를 못 주므로 Ch.3 탐지 지표·모델로 확장합니다.</span></div>
        </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['LR', 'Learning Rate'], ['PCB', 'Printed Circuit Board']]);
    },
  });

  DECK.slide({
    id: 'ch02-viz',
    part: 'p1',
    chap: 'Ch.02 시각화 (3/4)',
    theme: 'white',
    title: 'Ch.02 · 시각화 대시보드: 전이학습 & Fine-tuning',
    notes: 'Freeze/Unfreeze 전략별 성능·속도 트레이드오프와 차등 학습률 구성을 시각화 대시보드에서 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'PART 1 · CH.02 VISUAL DASHBOARD',
        heading: '한눈에 보는 <span class="hb">전이학습 &amp; Fine-tuning</span>',
        href: 'viz/ch02_transfer_finetuning.html',
        iframeTitle: 'Ch.02 전이학습과 Fine-tuning 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>Feature Extraction</b>: 가장 빠르고 안전하게 첫 성능을 확보하는 방법입니다.',
          '<b>Layer Unfreezing</b>: 점진적으로 상위 층을 열어 도메인 특화 특징을 학습합니다.',
          '<b>불균형 대응</b>: Accuracy가 아닌 <b>Macro-F1 / Recall</b> 기준으로 최적 체크포인트를 선택합니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: 'BatchNorm 층이 많은 CNN은 소배치 학습 시 통계가 흔들릴 수 있어 eval 모드 유지를 점검합니다.',
        links: [
          ['doc', 'Ch.02 교안', 'docs/ch02_transfer_finetuning.md'],
          ['l2', '차등 LR 트레이너', 'chapters/ch02_transfer_finetuning/L2_practice/discriminative_lr_trainer.py'],
          ['l3', '불균형 Trainer', 'chapters/ch02_transfer_finetuning/L3_advanced/hf_trainer_imbalanced.py'],
        ],
        abbr: [['BN', 'Batch Normalization'], ['F1', 'F1-Score']],
      });
    },
  });

  DECK.slide({
    id: 'ch02-code',
    part: 'p1',
    chap: 'Ch.02 코드 허브 (4/4)',
    theme: 'paper',
    title: 'Ch.02 · GitHub 코드·노트북·교안 바로가기',
    notes: 'Ch.02의 L1_intro 2쌍(.ipynb/.py), L2_practice 2개, L3_advanced 1개 스크립트를 GitHub에서 바로 엽니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'PART 1 · CH.02 CODE HUB',
        heading: 'Ch.02 <span class="hl">전이학습 &amp; Fine-tuning</span> 코드 바로가기',
        flowSteps: [
          { badge: 'L1-01', title: 'Feature Extraction', sub: '백본 Freeze 실습', tone: 'blue' },
          { badge: 'L1-02', title: 'Layer Unfreezing', sub: '상위 층 해제', tone: 'teal' },
          { badge: 'L2', title: '차등 LR · 스케줄', sub: '성능 벤치마크', tone: 'amber' },
          { badge: 'L3', title: 'HF 불균형 Trainer', sub: '가중 손실·Macro-F1', tone: 'green' },
        ],
        docPath: 'docs/ch02_transfer_finetuning.md',
        readmePath: 'chapters/ch02_transfer_finetuning/README.md',
        vizHref: 'viz/ch02_transfer_finetuning.html',
        files: [
          { level: 'L1_intro', title: '01_feature_extraction', desc: '사전학습 백본을 고정하고 새 분류 헤드만 학습', output: '학습 파라미터 비율', links: [['ipynb', '.ipynb', 'chapters/ch02_transfer_finetuning/L1_intro/01_feature_extraction.ipynb'], ['py', '.py', 'chapters/ch02_transfer_finetuning/L1_intro/01_feature_extraction.py']] },
          { level: 'L1_intro', title: '02_layer_unfreezing', desc: '상위 블록의 requires_grad를 단계적으로 해제', output: '층별 학습 상태 로그', links: [['ipynb', '.ipynb', 'chapters/ch02_transfer_finetuning/L1_intro/02_layer_unfreezing.ipynb'], ['py', '.py', 'chapters/ch02_transfer_finetuning/L1_intro/02_layer_unfreezing.py']] },
          { level: 'L2_practice', title: 'discriminative_lr_trainer.py', desc: '층 그룹별 차등 학습률 적용 학습 루프', output: '손실·정확도 기록', links: [['l2', '.py', 'chapters/ch02_transfer_finetuning/L2_practice/discriminative_lr_trainer.py']] },
          { level: 'L2_practice', title: 'freeze_schedule_benchmark.py', desc: 'Freeze/Partial/Full 전략별 속도·성능 비교', output: '전략 비교표', links: [['l2', '.py', 'chapters/ch02_transfer_finetuning/L2_practice/freeze_schedule_benchmark.py']] },
          { level: 'L3_advanced', title: 'hf_trainer_imbalanced.py', desc: '클래스 불균형 대응 가중 손실 HF Trainer', output: 'Macro-F1 리포트', links: [['l3', '.py', 'chapters/ch02_transfer_finetuning/L3_advanced/hf_trainer_imbalanced.py']] },
        ],
        abbr: [['LR', 'Learning Rate'], ['HF', 'Hugging Face']],
      });
    },
  });
})();
