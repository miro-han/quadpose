# 영상 분할과 기하 관측

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:34:08+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `1f8d65d4abe5f528d4320c46fdf8aa24a52e1357`
- **first_committed_at** · 2026-11-26T12:52:58+09:00

촬영 UI는 카메라별 AVI와 CSV를 남긴다. 수신 속도가 달라질 수 있으므로 인코더 FPS와 측정 시각을 분리한다. 분할 UI에서는 시작 프레임에 박스를 그리고 필요하면 양·음 클릭을 추가한다. 공식 SAM 2.1 Tiny가 같은 영상 안에서 대상 마스크를 전파한다. 상자의 윗면과 앞면이 같은 마스크에 들어가므로 두 면 사이의 물리 모서리는 마스크만으로 분리되지 않는다. [녹화 코드](../../capture/camera_core.py) · [SAM 연결과 Canny](../../perception/segmentation/sam_session.py)

어댑터는 원본 영상 좌표에서 마스크 주변을 넓히고 LSD 선분 위 표본이 그 영역에 얼마나 들어가는지, Canny 엣지가 선을 얼마나 지지하는지 검사한다. 끝이 조금 끊긴 선도 받아들이되 방향이 거의 평행하거나 유한 길이를 지나치게 연장해야 만나는 선쌍의 교점은 거부한다. 한 선이 여러 조각으로 끊기고 여러 교점이 같은 픽셀에서 파생될 수 있다. 이 관측들을 모두 독립 증거로 계산하면 한 면의 정보량을 과대평가한다. [선분 기준 실험](../../perception/edges/check_segments.py) · [실제 어댑터](../../perception/observations/adapter.py)

**실제 영상 사례.** 11번 프레임에서 LSD 선분 97개 중 37개와 교점 7개가 남았다. 여섯 수동 클릭과 가정한 초점거리·치수로 만든 대응 예시에서는 5개 점, 8개 선에 ID가 부여됐지만 한 코너 잔차는 약 36.9 px였다. 이 표본으로 3D 정확도를 평가하려면 실측 보정과 독립 정답이 필요하다. 저장소에 포함된 JSON에서 원본 관측과 대응 결과를 각각 확인할 수 있다. [원본 관측](../../perception/observations/sample11/observations.json) · [진단에 사용한 가정](../../perception/observations/illustrative11/prior.json) · [모델 대응과 잔차](../../perception/observations/illustrative11/frame/observations.json)

### 초기 녹화와 두 카메라 추적 기록

아래는 초기 독립 녹화기와 두 카메라 추적기의 동작이다. 현재 촬영 절차는 [Studio 사용 가이드](13_IMPLEMENTATION_GUIDE.md)를 따른다. 초기 GUI 코드는 커밋 `1c2e25f`에서 확인할 수 있다.

4분할 녹화기에서는 카메라별로 원본, Canny 경계, Canny와 LSD 선분, SAM 2로 선택한 물체의 경계를 볼 수 있다. 미리보기 필터를 바꿔도 AVI에는 원본 프레임을 쓴다. 두 고정 카메라를 보정하면 1번에서 드래그한 녹색 상자 영역을 2번 영상의 에피폴라 선 주변에서 찾고, 색 후보와 SAM 마스크의 겹침을 검사해 선택 영역을 전달할 수 있다. [카메라별 미리보기](../../capture/edge_preview.py) · [녹색 상자 선택 영역 전달](../../rig/box_pair.py)

두 카메라 통합 UI에서는 1번 영상에 보이는 100×100×50 mm 상자의 **100×100 mm 면** 네 꼭짓점을 지정한다. 기본 모드는 예측한 상자 주변에서 LSD 선분을 찾는다. **SAM2 + 두 영상 보기** 모드는 두 영상에서 마스크 윤곽과 선분을 함께 쓴다. 두 모드 모두 기존 직육면체 모델을 투영하고 기존 자세 최적화 함수로 한 자세를 구한 뒤, 두 영상 각각에서 모서리가 충분히 대응하는지 검사한다. [두 영상의 관측과 판정](../../rig/live_cuboid.py) · [기존 자세 최적화](../../pose/refinement.py)

3D 화면의 녹색 실선은 한 곳 이상의 영상에서 대응을 확인한 모서리다. 점선은 모델 형상이고 파란 선은 측정한 중심의 경로다. 한쪽 영상의 근거가 부족하면 마지막 유효 자세를 표시하고 경로를 끊는다. 녹화 결과에서도 해당 프레임의 자세가 비어 있다. [Studio 3D 자세 표시](../../studio/frontend/src/views/PoseScene.tsx) · [녹화 프레임과 측정값 연결](../../capture/motion_take.py)

## Canny 기준 실험 재현

실행 (프로젝트 최상위 폴더에서 PowerShell):
    .\.venv\Scripts\python.exe perception/edges\check_edges.py

다른 임계값으로 실행:
    .\.venv\Scripts\python.exe perception/edges\check_edges.py --low 15 --high 45 --output outputs_sensitive

다른 영상으로 실행:
    .\.venv\Scripts\python.exe perception/edges\check_edges.py --video "영상의 전체 경로.mp4"

필요 패키지: numpy, opencv-python (현재 Python 환경에 설치되어 있음)

outputs/edges/edge_preview.mp4: 원본 / Canny 에지 / 초록색 에지 중첩 영상.
outputs/edges/threshold_comparison.jpg: 6개 시점에서 3가지 임계값 비교.
outputs/edges/frame_*: 선택한 시점의 원본 해상도 이미지.
outputs/edges/run_info.json: 입력 영상, 설정, 처리 프레임 수.

에지는 원본 해상도에서 계산하며, 미리보기만 축소합니다.
비교 이미지의 확대 영역은 이 영상에 맞춰 수동으로 지정한 표시 영역입니다.
판 자동 검출 결과가 아니며, 손·바닥·그림자의 경계도 검출됩니다.
카메라 보정 없이 원본 영상에 적용한 첫 기준 실험입니다.
출력 영상에는 오디오가 없고 재생 시간은 명목 FPS 기준입니다.
같은 출력 폴더로 재실행하면 생성 결과 파일을 덮어씁니다.
원본 영상은 수정하지 않습니다.
