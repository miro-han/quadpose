# Computer Vision Term Project - Team 7: RGB 카메라로 상자의 자세 추적하기

움직이는 물체의 자세를 추적하는 솔루션 중 Optitrack이 있다. Optitrack은 매우 정확하지만 비용이 비싸다는 단점이 있다. 일반적인 RGB카메라를 여러 대 이용하여 움직이는 물체의 자세를 얼마나 정확하게 측정할 수 있을까? 본 프로젝트에서는 알려진 치수의 직육면체를 영상에 투영해 코너와 모서리에 물리 ID를 붙이고, 여러 시점에서 관측에 맞는 하나의 6DoF 자세를 추정한다.

---

## 빠른 시작 (Quick Start)

### 두 카메라를 보정하고 1번에서 고른 상자를 2번에 표시하기

1. [A4 ChArUco 보정판](rig/charuco_pair_A4.pdf)을 실제 크기 100%로 인쇄한다. 한 칸 25 mm, 하단 기준선 100 mm를 자로 확인하고 평평한 판에 붙인다. 부드러운 종이가 휘면 보정이 부정확해진다.
2. 녹화 UI의 1·2번 슬롯과 해상도를 정하고 두 카메라를 고정한다. 두 화면에 인쇄면이 함께 보이도록 보정판을 놓고 **보정 1쌍 촬영**을 누른다. 두 장을 순차 촬영하므로 쌍이 저장됐다는 메시지가 나올 때까지 판을 고정한다. 중앙·상하좌우, 가까운 곳·먼 곳, 좌우·상하 기울기로 자세를 바꿔 최소 12쌍을 모은다. 검출에 성공한 사진과 교점 기록은 `outputs/pair_calibration`에 저장한다.
3. **보정 계산**을 누른다. 6번째마다 한 쌍을 검증용으로 남긴다. 내부 보정 RMS 1.5 px, 스테레오 RMS 2 px, 독립 사진 쌍의 1번→2번 투영 RMS 3 px를 초과하면 결과를 채택하지 않는다. 1번 카메라 좌표계에서 2번으로 가는 R, t(m)를 장치 경로·해상도와 함께 저장한다. 작업대 세계 좌표는 이 기능에 필요하지 않다. 카메라를 옮겼으면 **새 보정**을 누른다. 이전 세션은 보관한다.
4. 판을 치우고 초록 상자를 놓는다. **순차 스냅샷**을 눌러 두 장을 찍고 **SAM 2 · 물체 엣지** 모드에서 **정지 화면 1 → 2 자동 선택**을 켠다. **1번에서만** 상자를 드래그한다. 촬영 중 물체가 움직였다면 다시 찍는다.

이 기능은 100 × 100 × 50 mm 크기를 가정한다. 1번 SAM 마스크의 녹색 색상과 보정된 에피폴라 기하로 2번의 후보를 찾고, 삼각측량한 근사 깊이와 상자 대각 길이로 영상 크기의 타당성을 확인한다. 2번 SAM 마스크가 해당 녹색 영역을 지지해야 엣지를 표시한다. 마스크 중심은 물리적으로 동일한 꼭짓점이 아닐 수 있으므로 깊이는 후보 판별용이다. 작은 가림은 허용하지만 녹색이 거의 없거나 비슷한 후보가 겹치면 보류한다. 이 기능만으로 상자의 절대 6DoF 자세가 정해지지는 않는다. 기존 라이브·수동 드래그 기능도 사용할 수 있다. [보정·후보 검증 구현](rig/box_pair.py) · [OpenCV ChArUco](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html) · [OpenCV 스테레오 보정과 삼각측량](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

[01_Camera_Recorder.cmd](01_Camera_Recorder.cmd)의 4분할 화면에서 원본, Canny, Canny + LSD, SAM 2 물체 엣지를 선택할 수 있다. 청록색은 Canny 픽셀, 주황색은 지지를 받은 LSD 선분이다. **SAM 2 · 물체 엣지**에서 각 화면의 물체를 드래그하면 해당 카메라의 사각형을 프롬프트로 매 처리 프레임에서 마스크를 다시 계산한다. 물체가 선택 영역을 벗어나면 새 위치를 드래그한다. 표시는 최대 긴 변 640 px에서 계산하며 AVI에는 원본을 기록한다. GPU 설치와 체크포인트는 아래 환경 설치 항목을 참조한다. [팀 Canny/LSD 구현](perception/edges/check_segments.py) · [Meta SAM 2 사용 버전](models/sam2_source.json) · [미리보기 구현](capture/edge_preview.py)

한 USB 허브에서 동시 수신이 어려우면 **순차 스냅샷**을 누른다. 선택한 카메라를 한 대씩 열어 찍은 사진에 별도로 영역을 지정할 수 있다. 사진은 메모리에 보관하며 슬롯마다 마지막 촬영 시각을 표시한다. 다시 누르면 사진을 갱신한다. 동기화된 움직임을 측정할 때는 실시간 모드에서 각 슬롯의 수신 상태를 확인한다.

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
- **카메라 녹화기**: [01_Camera_Recorder.cmd](01_Camera_Recorder.cmd)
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
