(function () {
  const { title, card, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'closing-decision-matrix',
    part: 'closing',
    chap: '실전 치트시트',
    theme: 'paper',
    title: '초급자 실전 문제 해결 치트시트 (상황별 추천 기법 & 코드 링크)',
    notes: '현업에서 자주 부딪히는 7가지 문제를 "증상 → 추천 해결 기법 → 이유 → 바로 열기 코드" 순서로 찾아보는 치트시트입니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · QUICK CHEATSHEET', '현장 문제 만났을 때 바로 찾는 <span class="hl">탐지·트래킹 치트시트</span>', { y: 44 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 188, w: 1720, h: 724, pad: 20 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="상황별 탐지·트래킹 기법 치트시트 표">
        <table class="tbl tbl-xs">
          <thead>
            <tr>
              <th scope="col" style="width:290px">내가 겪은 현장 문제</th>
              <th scope="col" style="width:250px">추천 해결 기법</th>
              <th scope="col">왜 이걸 써야 할까요?</th>
              <th scope="col" style="width:280px">참고 코드 링크</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">어떤 백본이 빠를지 모름</th><td><b>timm 벤치마크</b></td><td>파라미터 추측 한계 극복·실측 latency 비교(정확도는 Ch.2)</td><td>${codeLinkPill('l2', 'timm_benchmark', 'chapters/ch01_vision_arch_hf/L2_practice/timm_backbone_benchmark.py')}</td></tr>
            <tr><th scope="row">소량 데이터 과적합됨</th><td><b>Freeze + 차등 LR</b></td><td>처음부터 학습 한계 극복·일반 특징 보존(위치 불가→Ch.3)</td><td>${codeLinkPill('l2', 'discriminative_lr', 'chapters/ch02_transfer_finetuning/L2_practice/discriminative_lr_trainer.py')}</td></tr>
            <tr><th scope="row">중복 박스가 3~4개씩 뜸</th><td><b>NMS + IoU 조정</b></td><td>중복 제거·품질 채점(밀집 객체 오삭제 시 Soft-NMS/RT-DETR)</td><td>${codeLinkPill('l2', 'map50_evaluator', 'chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py')}</td></tr>
            <tr><th scope="row">YOLO 학습이 초반에 멈춤</th><td><b>데이터셋 사전 점검</b></td><td>YAML·라벨 범위 오류 차단(의미적 오라벨은 사람 검수)</td><td>${codeLinkPill('l2', 'sanity_checker', 'chapters/ch04_yolo_custom_seg/L2_practice/yolo_dataset_sanity_checker.py')}</td></tr>
            <tr><th scope="row">FPS가 너무 낮아 끊김</th><td><b>Conf/IoU 프로파일링</b></td><td>기본값 고정 한계 극복·FPS/재현율 균형(ID는 Ch.6)</td><td>${codeLinkPill('l2', 'threshold_profiler', 'chapters/ch05_video_detection_mot/L2_practice/threshold_fps_profiler.py')}</td></tr>
            <tr><th scope="row">가려지면 ID가 바뀜</th><td><b>ByteTrack 2차 매칭</b></td><td>SORT 저신뢰 탈락 해결(장기 가림·흔들림은 BoT-SORT)</td><td>${codeLinkPill('l2', 'sort_vs_bytetrack', 'chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py')}</td></tr>
            <tr><th scope="row">출입·침입 카운팅 필요</th><td><b>Supervision Zone/Line</b></td><td>중복 계수 방지·위험 구역 관제(경계 떨림은 Cooldown 보완)</td><td>${codeLinkPill('l2', 'zone_monitor', 'chapters/ch07_spatial_counting_app/L2_practice/supervision_zone_monitor.py')}</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.12, { dur: 0.42 });

      abbr(el, [['IoU', 'Intersection over Union'], ['NMS', 'Non-Maximum Suppression'], ['ROI', 'Region of Interest']]);
    },
  });

  DECK.slide({
    id: 'closing-next-steps',
    part: 'closing',
    chap: '다음 학습 로드맵',
    theme: 'night',
    dots: true,
    title: '과정 완주 요약 & AI 비전 시리즈 4단계 학습 로드맵',
    notes: '이미지 전처리와 딥러닝 기초에서 시작해 탐지·트래킹을 거쳐 모델 경량화·MLOps 서빙까지 이어지는 4개 저장소 로드맵을 안내합니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · NEXT LEARNING ROADMAP', '탐지·트래킹을 완성했으니, 이제 <span class="hl">경량화·ONNX·실전 서빙</span>으로', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 268, pad: 20,
        title: 'AI 비전 엔지니어링 4단계 시리즈 로드맵',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: '딥러닝·CNN 기초', sub: 'learn_dl_cnn_core', tone: 'blue' },
          { badge: 'STEP 2', title: '이미지 전처리', sub: 'learn_cv_preprocessing', tone: 'teal' },
          { badge: '현재 완주', title: '탐지 · 실시간 트래킹', sub: 'learn_detection_tracking', tone: 'green' },
          { badge: 'NEXT', title: '최적화 · MLOps 서빙', sub: 'learn_optimization_mlops', tone: 'amber' },
        ], { dark: true, boxH: 118, gap: 62 }),
        boxH: 188,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 492, w: 1720, h: 408, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="4단계 학습 저장소 로드맵 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:140px">단계</th><th scope="col" style="width:320px">저장소명</th><th scope="col">핵심 학습 내용</th><th scope="col" style="width:240px">GitHub 링크</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">STEP 1</th><td><b>learn_dl_cnn_core</b></td><td>퍼셉트론·역전파·PyTorch MNIST·CNN·Grad-CAM</td><td><a class="code-link-pill py" href="https://github.com/yojulab/learn_dl_cnn_core" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
            <tr><th scope="row">STEP 2</th><td><b>learn_cv_preprocessing</b></td><td>OpenCV 색공간·기하·필터·컨투어·포맷 EDA·증강</td><td><a class="code-link-pill py" href="https://github.com/yojulab/learn_cv_preprocessing" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
            <tr><th scope="row">STEP 3</th><td><b>learn_detection_tracking</b></td><td>전이학습·IoU/NMS/mAP·YOLO·Kalman/ByteTrack·관제 (현재)</td><td><a class="code-link-pill l2" href="https://github.com/yojulab/learn_detection_tracking" target="_blank" rel="noopener noreferrer">📂 현재 저장소 ↗</a></td></tr>
            <tr><th scope="row">STEP 4</th><td><b>learn_optimization_mlops</b></td><td>Optimizer·AMP·프루닝·양자화·ONNX·FastAPI 서빙</td><td><a class="code-link-pill ipynb" href="https://github.com/yojulab/learn_optimization_mlops" target="_blank" rel="noopener noreferrer">📂 저장소 이동 ↗</a></td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['CNN', 'Convolutional Neural Network'], ['ONNX', 'Open Neural Network Exchange'], ['MLOps', 'Machine Learning Operations']]);
    },
  });
})();
