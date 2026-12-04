# Canny와 LSD 선분 비교 실험

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:51:46+09:00
- **Type** · experiment
- **Status** · archived
- **Related commit** · `1f8d65d4abe5f528d4320c46fdf8aa24a52e1357`
- **first_committed_at** · 2026-11-26T12:52:58+09:00

프로젝트 최상위 폴더에서 실행:
  .\.venv\Scripts\python.exe perception/edges\check_segments.py --video "영상 경로.mp4" --camera-id camera_1 --output outputs\perception/edges\camera_1

대상을 보는 영역을 수동 지정할 경우 --roi x0 y0 x1 y1 추가.
각 값은 영상 가로/세로에 대한 0~1 비율입니다. 생략하면 전체 화면을 사용합니다.
ROI는 자동 상자 검출이 아닙니다. 해당 영역 안에 손/그림자/배경 선이 들어오면 함께 남을 수 있습니다.

현재 비교 결과:
- outputs/edges/lsd_baseline: WIN_20261124_20_05_34_Pro.mp4, 수동 ROI 0.40 0.20 0.85 0.92
- outputs/edges/lsd_short_clip: WIN_20261124_20_04_41_Pro.mp4, 수동 ROI 0.40 0.45 0.65 0.98
- 두 파일은 동시 촬영 쌍으로 확인되지 않았으므로 각각의 선분 추출만 수행합니다.

출력:
- segment_preview.mp4: 원본 / Canny / 전체 LSD / 선별 후보의 4분할 영상
- frame_*_comparison.jpg: 대표 프레임 비교
- frame_*_candidates.png: 원본 해상도 후보 표시
- segments.jsonl: 프레임별 전체 선분의 끝점, 길이, 방향, 에지 지지율, NFA, 후보 여부, 제외 이유
- summary.json: 입력/설정/처리 프레임 수/제약

구현:
- OpenCV LSD_REFINE_ADV를 원본 해상도 그레이스케일 영상에 적용.
- 기본 후보 조건: 수동 ROI 내 선분, 길이 25픽셀 이상, Canny 에지에서 2.5픽셀 이내인 샘플 비율 35% 이상.
- Canny는 5x5 GaussianBlur sigma=1.2 후 15/45 임계값, L2gradient 적용.
- 이 조건들은 프로젝트 비교 실험용이며 조명/배경 전반에서 최적임을 검증하지 않았습니다.
- 초록색 선은 후보이며 확정된 상자 모서리가 아닙니다. 빨간 숫자는 프레임 내부 번호입니다.
- local_id는 매 프레임 새로 정해집니다. 시간 추적 ID나 카메라 간 공통 ID가 아닙니다.
- 선분 끝점은 가림/분할에 의해 생길 수 있으므로 실제 3D 꼭짓점으로 확정하지 않습니다.
- physical_edge_id는 아직 null입니다. 두 카메라 사이 대응 및 3D 자세 추정은 미구현입니다.
- 같은 모서리를 따라 중복/분할 선분이 생길 수 있어 후속 단계에 병합과 형상 검증이 필요합니다.
- nominal_video_seconds는 파일 FPS 기반의 표시 시간이며 다중 카메라 동기 시각이 아닙니다.

출처 및 기여:
Grompone von Gioi et al., LSD: a Line Segment Detector, IPOL 2012.
https://doi.org/10.5201/ipol.2012.gjmr-lsd
https://docs.opencv.org/4.x/db/d73/classcv_1_1LineSegmentDetector.html
LSD 알고리즘은 OpenCV 구현을 호출합니다. ROI/길이/에지 지지율 선별과 비교/기록 코드는 Codex가 작성했습니다.
