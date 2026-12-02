# Computer Vision Term Project - Team 7: RGB 카메라로 상자의 자세 추적하기

움직이는 물체의 자세를 추적하는 솔루션 중 Optitrack이 있다. Optitrack은 매우 정확하지만 비용이 비싸다는 단점이 있다. 일반적인 RGB카메라를 여러 대 이용하여 움직이는 물체의 자세를 얼마나 정확하게 측정할 수 있을까? 본 프로젝트에서는 알려진 치수의 직육면체를 영상에 투영해 코너와 모서리에 물리 ID를 붙이고, 여러 시점에서 관측에 맞는 하나의 6DoF 자세를 추정한다.

---

## 빠른 시작 (Quick Start)

### 체커보드 영상 한 번으로 보정하고 상자 이동 측정하기

**촬영 영상과 그래프를 함께 재생하려면** [05_Motion_Replay.cmd](05_Motion_Replay.cmd)를 열고 촬영 폴더의 `motion_pose.csv`를 선택한다. 두 원본 영상과 프레임별 측정값을 수신 시각에 맞춰 `motion_replay.mp4`로 저장하고 재생한다. 다음부터는 MP4를 더블클릭하면 된다. 재분석한 회전 데이터는 해당 재분석 폴더의 CSV를 선택한다. 자세를 측정하지 못한 시점은 그래프에 빈 구간으로 남는다. 새 PC에서 재생 파일을 생성할 때는 프로젝트의 `replay` 추가 의존성을 설치한다.

**책상 위 90° 회전 측정.** 100×100 mm 앞면을 수직으로 세우고, 1번 화면에서 왼쪽 위 → 오른쪽 위 → 오른쪽 아래 → 왼쪽 아래 순으로 지정한다. 첫 자세에서 1→4의 반대 방향을 책상의 위쪽으로 가정하고, 1→2 모서리의 수평 투영 방향이 얼마나 바뀌었는지 표시한다. 위에서 보아 반시계방향이 양수이고 범위는 ±180°다. UI의 **책상 요**와 결과 그래프의 마지막 패널, CSV의 `table_yaw_deg`가 같은 값이다. 독립적인 수평면 측정은 수행하지 않으므로 처음 상자를 기울여 놓으면 기준축도 기울어진다. 기존 롤·피치·요 세 값은 처음 상자 축 기준이다.

**이동 실험을 저장할 때** [통합 UI](01_Camera_Recorder.cmd)에서 면을 지정하고 녹색 모서리가 뜨면 상단의 **이동 녹화 시작**을 누른다. 두 카메라의 원본 영상과 그동안 계산한 자세를 함께 기록한다. 실험이 끝나면 **녹화 중단 · 그래프 보기**를 누른다. 전체 녹화 시간의 그래프가 자동으로 열리며, **최근 결과 그래프**로 다시 볼 수 있다. 영상, 프레임 시각, 자세 CSV, 결과 PNG는 `outputs/motion_takes/촬영시각_식별자`에 있다. 과거 촬영은 [결과 열기](04_Motion_Results.cmd)에서 해당 폴더의 `motion_result.png` 또는 `session.json`을 선택한다.

1. [QuadPose 단일 화면](01_Camera_Recorder.cmd)을 열고 **영상 보정 시작**을 누른다. 포트를 바꾸면 **현재 연결로 영상 보정 시작**이 표시된다. 누르면 이전 세션을 보관한다. 카메라는 고정하고 한 칸 25 mm, 내부 교점 8×6의 체커보드 전체가 보이도록 한다.
2. 판을 화면 중앙과 가장자리로 천천히 옮기고 거리와 좌우·앞뒤 기울기를 바꾼다. 두 영상의 수신 시각 차가 35 ms 이하인 관측에서 선명하고 서로 다른 자세를 자동 선택한다. 동시 수신이 끊기면 화면의 고정 안내에 따라 한 자세로 멈춘다. 이때 1번→2번→1번 순서로 판 위치를 다시 확인한 뒤 다음 자세로 넘어간다.
3. 12쌍부터 저장한 카메라별 영상을 다시 읽어 교점을 추출한다. 일반 체커보드의 교점 순서는 여러 자세에서 일관된 카메라 간 변환으로 정한다. 6번째마다 학습에서 제외하고 독립 투영 오차를 검사한다. 검증을 통과하면 같은 창에서 상자 측정을 시작한다. 자세가 부족하면 화면 안내에 맞춰 추가 촬영한다.
4. 1번 화면에서 100×100×50 mm 상자의 **100×100 mm 면** 네 꼭짓점을 둘레 순서로 클릭한다. 기본 모드에서는 두 카메라의 수신 시각이 40 ms 이내인 쌍을 골라, 예측한 상자 주변에서 OpenCV LSD로 찾은 선분에 직육면체 모델을 맞춘다. 오른쪽에는 두 영상이 지지하는 3D 자세가 뜬다. 녹색은 한 곳 이상의 영상에서 확인한 모서리, 점선은 모델 형상, 파란 경로는 상자 중심의 이동이다. 어느 한 영상의 지지가 부족하면 마지막 자세를 표시하고 경로를 끊는다. **SAM2 + 두 영상 보기**를 누르면 두 영상에 SAM 2 윤곽과 선분을 함께 사용한다.

카메라별 AVI와 프레임 시각 CSV는 `outputs/pair_calibration/videos`에, 선택 사진과 결과는 `outputs/pair_calibration`에 저장된다. 영상에서 해당 프레임을 복원할 수 없으면 같은 시각의 무손실 사진을 사용하며 결과의 `calibration_sources`에 수를 기록한다. [팀 영상 선택·복원](capture/calibration_video.py) · [팀 스테레오 보정](rig/box_pair.py) · [OpenCV 교점 검출·스테레오 보정](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

실시간 추적의 모서리 대응, 자세 검증과 3D 표시는 팀 코드에서 담당한다. 선분 검출과 평면 초기 자세는 OpenCV를 사용하고, 마스크를 쓰는 모드에서는 Meta의 SAM 2를 사용한다. [팀의 두 영상 관측](rig/live_cuboid.py) · [자세 최적화](pose/refinement.py) · [3D 표시](capture/wireframe.py) · [OpenCV LSD](https://docs.opencv.org/4.x/db/d73/classcv_1_1LineSegmentDetector.html) · [OpenCV PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · [SAM 2 사용 버전](models/sam2_source.json). 기존 4분할 녹화와 수동 엣지 미리보기는 [녹화기](capture/Start_Camera_UI.cmd)에서 실행한다.

**좌표 읽기.** 처음 검증된 상자 중심이 화면상 이동 원점이다. ΔXYZ는 그 중심에서 현재 중심까지의 벡터를 1번 카메라 축으로 표시한 mm 값이다. +X는 영상 오른쪽, +Y는 아래, +Z는 렌즈에서 멀어지는 방향이다. 롤·피치·요의 기준은 처음 상자 자세다. 선택한 면에서 첫 점→둘째 점이 물체 +X, 첫 점→넷째 점이 +Y이고 +Z는 오른손 법칙으로 정한다. 상대 회전은 `R₀ᵀ R = Rz(요) Ry(피치) Rx(롤)`이다. 바닥에 놓고 돌릴 때 변하는 각도는 처음에 어느 면을 골랐는지에 따라 달라진다. 대칭인 상자는 추적이 끊긴 사이 90° 돌아가도 다시 같은 모양이 될 수 있다.

**검증 실험.** 프로젝트 폴더에서 `.\.venv\Scripts\python.exe -m tools.validate_edge_motion`을 실행하면 저장된 카메라 보정값으로 정답 궤적을 두 영상에 투영하고 화면과 동일한 선분 추적기를 실행한다. 처음에만 투영한 네 꼭짓점을 제공하며, 선분 끝점에는 표준편차 0.55 px의 난수를 더한다. 49프레임 중 한쪽을 비운 1프레임은 측정 보류 여부를 검사한다. 위치 오차는 첫 자세 대비 중심 변위의 거리이고 회전 오차는 정답과 추정 상대 회전 사이의 각도이다. 두 RMSE는 측정에 성공한 프레임을 대상으로 한다. 실제 정확도는 자로 표시한 거리나 눈금 회전판처럼 별도로 측정한 값과 비교한다. [팀의 검증 스크립트](tools/validate_edge_motion.py) · [최근 실험 그래프](outputs/edge_virtual_check/motion.png)

이 로컬 브랜치에서 세 카메라 이상으로 상자의 이동과 회전을 재생하려면 [3D 재생 예제와 실촬영 입력 안내](docs/MULTIVIEW_TRACKING_KO.md)를 참고한다.

다음 촬영의 배치, 동일 세션에서의 1·3·4대 비교 명령, GPU 실시간화와 L자 강체 확장 순서는 [다중 카메라 실험 계획](docs/NEXT_MULTICAMERA_KO.md)에 있다.

### 1. 환경 설치 (Windows, Python 3.10+)
처음 받은 PC에서는 루트의 [Setup_Project.cmd](Setup_Project.cmd)를 실행하거나, 기존 `.venv`에 패키지를 editable 모드로 설치한다:
```powershell
.\.venv\Scripts\python.exe -m pip install -e . -r capture\requirements.txt -r perception\segmentation\requirements.txt
.\.venv\Scripts\python.exe -m perception.segmentation.setup_sam2
```

### 2. 전체 단위 테스트 실행
```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v
```

### 3. GUI 실행기 (더블클릭 또는 터미널)
- **보정과 상자 이동 측정** [01_Camera_Recorder.cmd](01_Camera_Recorder.cmd)
- **SAM 2.1 물체 추적기**: [02_Object_Tracking.cmd](02_Object_Tracking.cmd)

### 4. 주요 CLI 모듈 실행 예시
```powershell
# 실영상 단일 프레임 관측 추출 및 자세 적합 데모
.\.venv\Scripts\python.exe -m perception.observations.demo_single

# 보정·동기화 CLI 도움말 (인계 영역)
.\.venv\Scripts\python.exe -m rig.calibrate --help
.\.venv\Scripts\python.exe -m rig.synchronize --help

# 자세 추정 벤치마크 (smoke 실행)
.\.venv\Scripts\python.exe -m evaluation.pose_benchmark.benchmark --suite selection --smoke --output outputs/smoke_selection
```

---

## 디렉터리 구조

| 폴더 | 역할 | 담당 / 비고 |
| :--- | :--- | :--- |
| [capture/](capture/) | 다중 카메라 녹화 UI, 수신 스레드, AVI/CSV 기록 | **인계 영역** (촬영·장치 검증) |
| [rig/](rig/) | 카메라 내부/외부 보정, 점멸 시간 동기화, 프레임 추출, 마운트 검증 | **인계 영역** (캘리브레이션·동기화) |
| [perception/](perception/) | Canny/LSD 에지(`edges/`), SAM 2.1 분할(`segmentation/`), 관측 어댑터(`observations/`) | 영상 관측 파이프라인 |
| [pose/](pose/) | 6DoF 다중 시점 융합(`fusion.py`), 3-뷰 가설(`hypotheses.py`), 재추정(`refinement.py`), 복구(`recovery.py`) | 핵심 자세 추정 코어 |
| [evaluation/](evaluation/) | 배치 가시성/자세 평가, 동일 모서리 검증, 독립 벤치마크(`pose_benchmark/`), 자원 제한 실행기 | 실험·재현·감사 |
| [experiments/](experiments/) | 초기 PoC(`fusion/`, `mount_occlusion/`) 및 중단된 AMD 실험(`amd/`) | 참고/보관 |
| [tools/](tools/) | 회귀 테스트(`run_handoff_regression.py`), SAM 벤치마크, 패키징 스크립트 | 유틸리티 |
| [docs/](docs/) | [기술 가이드](docs/guide/INDEX.md), [환경 보고서](docs/ENVIRONMENT_REPORT.md), [과거 단계별 기록](docs/archive/) | 문서 일체 |

---

## 문서 안내

- **처음 프로젝트를 이해하려면**: [팀 요약과 요구사항](docs/guide/01_PROJECT_OVERVIEW.md) → [기술 가이드 목차](docs/guide/INDEX.md) → [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md)
- **카메라 녹화·보정·실물 검증을 맡았다면**: [실물 검증 순서](docs/guide/15_PHYSICAL_VALIDATION.md) · [카메라 녹화 안내](capture/README.txt) · [보정·동기화 도구](rig/README.md) · [마운트 검증 절차](rig/MOUNT_VALIDATION.md)
- **자세 추정 알고리즘·결과를 보려면**: [관측 어댑터](perception/observations/README.md) · [6DoF 융합](pose/README.md) · [알고리즘 설계](evaluation/pose_benchmark/ALGORITHM_DESIGN.md) · [단계별 효과](evaluation/pose_benchmark/ABLATION_STUDY.md) · [실패 사례](evaluation/pose_benchmark/FAILURE_ANALYSIS.md)
- **과거 단계별 문서·원자료를 찾으려면**: [자료 목록](docs/guide/SOURCE_MAP.md) · [아카이브](docs/archive/)
