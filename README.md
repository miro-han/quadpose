# Computer Vision Term Project - Team 7: RGB 카메라로 상자의 자세 추적하기

QuadPose는 여러 RGB 카메라로 손에 든 상자의 3차원 위치와 회전(6DoF)을 추정한다. 치수를 아는 상자의 꼭짓점 8개와 모서리 12개를 각 영상에 투영하고, 실제로 보이는 선분에 가장 잘 맞는 자세를 구한다. 한 카메라에서 손이 모서리를 가릴 때 다른 시점이 얼마나 도움이 되는지가 프로젝트의 연구 질문이다. [프로젝트 개요](docs/guide/01_PROJECT_OVERVIEW.md) · [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md)

## 구현 현황

- **기존 기반 (`0c514ee`)** — 카메라 보정·점멸 동기화, Canny 경계·LSD 선분·SAM 2.1 마스크 추출, 여러 시점의 관측을 하나의 자세에 맞추는 코드를 갖췄다. 합성 벤치마크에서 시점 간 교차 검증은 전체 시점을 한꺼번에 사용한 방법보다 잘못 채택한 자세가 적었고, 측정을 보류한 프레임은 많았다. [영상 처리](docs/guide/05_IMAGE_PROCESSING.md) · [실험 결과와 판정 기준](docs/guide/10_EXPERIMENTAL_RESULTS.md)
- **이번 작업 (`0c514ee` → `79d2942`)** — 기존 자세 추정기를 두 카메라 통합 UI에 연결했다. 체커보드 보정부터 상자의 실시간 이동·회전 측정, 원본 영상과 그래프의 MP4 재생까지 이어진다. 점멸로 정렬한 4대 녹화 세션은 별도 도구로 3D 궤적을 재생하고 카메라 조합별 결과를 비교할 수 있다. [커밋별 변경 내역](docs/guide/14_DEVELOPMENT_HISTORY.md) · [오프라인 3D 재생](docs/MULTIVIEW_TRACKING_KO.md)

## 프로젝트 로드맵

- [x] **자세 추정 기반** — 상자 모델과 영상 모서리를 대응시키고 합성 데이터로 다중 시점 자세 추정·복구를 평가한다.
- [x] **두 카메라 실험 도구** — 보정, 이동·회전 추적, 자세 CSV·그래프 저장, 동기화 MP4 재생을 연결한다.
- [x] **카메라 조합 비교 도구** — 같은 녹화 관측으로 고정 1대, 고정 3대 네 조합, 가용 시점 전체와 교차 검증 결과를 비교한다.
- [ ] **실물 정확도 검증** — 보드와 상자의 치수를 재고 허용 오차를 정한다. 자로 표시한 거리와 눈금 회전판을 기준으로 변위, ±90° 회전의 부호, 한 바퀴 판정을 확인한다.
- [ ] **가림과 시간 검증** — 손 가림 뒤 잘못된 자세와 복구 시간을 기록한다. 공통 점멸로 노출 시차를 측정하고, 결측 프레임이 CSV·영상·그래프에서 일치하는지 대조한다. [현장 검토 목록](docs/guide/15_PHYSICAL_VALIDATION.md)
- [ ] **실촬영 1·3·4대 비교** — 동일 세션과 독립 지그 정답으로 조합별 위치·회전 오차, 유효 측정률과 오답률을 비교한다.
- [ ] **네 카메라 실시간 추적** — GPU 분할을 통합하고 실제 입력에서 측정 빈도와 표시 지연(p95)을 확인한다.
- [ ] **L자 강체 확장** — 예제 메시의 오목한 모서리까지 가시성을 계산하고, 실물의 투영·자세·복구 결과를 검증한다. [다중 카메라와 강체 확장 계획](docs/NEXT_MULTICAMERA_KO.md)

## 빠른 시작 (Windows, Python 3.10+)

**Studio에서 새로 촬영할 때**는 **실시간 촬영 → 선택 카메라 켜기**에서 CAM 01·02의 수신 FPS를 확인한다. **두 카메라 상자 추적**에서 보정을 마치고 1번 영상의 상자 앞면 네 꼭짓점을 지정한다. 추적 영상에서 모서리와 실시간 변위를 확인하고 **영상·자세 녹화 시작**을 누른다. 녹화를 마치면 **이 촬영의 좌표 분석**으로 이동한다. [Studio 실행](03_Team7_Studio.cmd)

**저장된 위치값을 읽을 때**는 첫 화면인 **모션 분석**에서 촬영을 선택한다. 변위 그래프를 누르거나 한 프레임씩 이동하면 해당 시점의 원본 영상, 프레임 번호, X·Y·Z를 볼 수 있다. **선택 좌표 복사**는 표에 붙여넣을 수 있는 탭 구분 값과 열 이름을 복사한다. **전체 좌표 CSV**는 결측을 포함한 전체 기록을 저장한다. 새 측정에는 추적 시작점 대비 변위와 카메라 1 기준 상자 중심 위치가 모두 mm로 들어간다. 기존 촬영에서는 기록된 변위를 읽을 수 있다. **분석 MP4 만들기**로 두 영상과 그래프를 합성하고, **분석 영상**에서 재생한다.

처음 사용하는 PC에서는 `Setup_Project.cmd`를 실행한다. 결과 그래프와 MP4를 만들려면 프로젝트 루트의 PowerShell에서 재생용 의존성도 설치한다. [환경 설치](Setup_Project.cmd)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[replay]"
```

1. **보정** — 두 카메라를 고정하고 통합 UI에서 **영상 보정 시작**을 누른다. 한 칸 25 mm, 내부 교점 8×6인 체커보드를 거리와 기울기를 바꿔 보여 준다. 서로 다른 자세 12쌍 이상을 모으면 보정과 검증을 진행한다. [통합 UI](01_Camera_Recorder.cmd) · [보정 기준](docs/guide/04_CAMERA_GEOMETRY.md)
2. **측정·녹화** — 100×100×50 mm 상자의 정사각형 앞면을 수직으로 세운다. 1번 영상에서 왼쪽 위부터 시계 방향으로 네 꼭짓점을 클릭한다. 녹색 모서리가 보이면 **이동 녹화 시작**, 마칠 때 **녹화 중단 · 그래프 보기**를 누른다. 변위는 첫 유효 자세의 중심을 원점으로 삼아 1번 카메라 축 기준 mm로 표시한다. [촬영 절차](docs/guide/13_IMPLEMENTATION_GUIDE.md)
3. **결과·재생** — `outputs/motion_takes/<촬영 폴더>/`에 두 원본 AVI, 프레임 시각, `motion_pose.csv`, `motion_result.png`가 저장된다. 결과 열기에서 그래프를 다시 보거나, 재생기에서 자세 CSV를 선택해 두 영상과 그래프를 담은 `motion_replay.mp4`를 만든다. 측정을 보류한 구간은 그래프에 비워 둔다. [그래프 열기](04_Motion_Results.cmd) · [MP4 재생](05_Motion_Replay.cmd)

기존 4분할 녹화기에서는 카메라별로 선분을 미리 볼 수 있다. 녹화 영상에서 물체를 지정해 SAM 2.1로 분할하려면 물체 추적기를 연다. [4분할 녹화기](capture/Start_Camera_UI.cmd) · [SAM 2.1 물체 추적기](02_Object_Tracking.cmd)

### 테스트와 CLI

```powershell
# 전체 단위 테스트
.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v

# 저장된 두 카메라 보정값으로 합성 궤적과 측정 보류 검증
.\.venv\Scripts\python.exe -m tools.validate_edge_motion

# 인계본의 원본 영상·SAM·LSD 결과로 단일 프레임 분석 (새 출력 폴더 지정)
.\.venv\Scripts\python.exe -m perception.observations.demo_single --output outputs/single_frame_demo

# 리그 보정·점멸 동기화 도움말과 자세 추정 벤치마크 예제
.\.venv\Scripts\python.exe -m rig.calibrate --help
.\.venv\Scripts\python.exe -m rig.synchronize --help
.\.venv\Scripts\python.exe -m evaluation.pose_benchmark.benchmark --suite selection --smoke --output outputs/smoke_selection
```

## 디렉터리 구조

| 폴더 | 역할 | 담당 / 비고 |
| :--- | :--- | :--- |
| [capture/](capture/) | 두 카메라 통합 UI, 4분할 녹화기, 프레임 수신과 AVI/CSV 기록 | 촬영·장치 검증 |
| [rig/](rig/) | 카메라 내부·외부 보정, 점멸 동기화, 두 영상의 상자 자세 추적 | 카메라 배치·기하 검증 |
| [perception/](perception/) | Canny/LSD 에지(`edges/`), SAM 2.1 분할(`segmentation/`), 관측 어댑터(`observations/`) | 영상 관측 파이프라인 |
| [pose/](pose/) | 6DoF 다중 시점 융합(`fusion.py`), 3-뷰 가설(`hypotheses.py`), 재추정(`refinement.py`), 복구(`recovery.py`) | 핵심 자세 추정 코어 |
| [evaluation/](evaluation/) | 배치 가시성/자세 평가, 동일 모서리 검증, 독립 벤치마크(`pose_benchmark/`), 자원 제한 실행기 | 실험·재현·감사 |
| [experiments/](experiments/) | 초기 PoC(`fusion/`, `mount_occlusion/`) 및 중단된 AMD 실험(`amd/`) | 참고/보관 |
| [tools/](tools/) | 결과 그래프·동기화 MP4, 오프라인 3D 재생, 카메라 조합 비교, 회귀 테스트 | 결과 분석·재현 |
| [docs/](docs/) | [기술 가이드](docs/guide/INDEX.md), [환경 보고서](docs/ENVIRONMENT_REPORT.md), [과거 단계별 기록](docs/archive/) | 문서 일체 |

---

## 문서 안내

- **두 카메라 측정값을 읽을 때** — XYZ 변위는 1번 카메라 축으로, 롤·피치·요는 첫 상자 자세를 기준으로 표시한다. 책상 위에서 돌린 각도는 `table_yaw_deg`로 확인한다. 현장 가이드에는 실제 촬영에서 자세가 비었던 세 프레임과 원본 영상 대조 방법이 있다. [좌표·각도 정의](docs/guide/04_CAMERA_GEOMETRY.md) · [촬영 예와 검토 항목](docs/guide/15_PHYSICAL_VALIDATION.md)
- **처음 프로젝트를 이해하려면**: [팀 요약과 요구사항](docs/guide/01_PROJECT_OVERVIEW.md) → [기술 가이드 목차](docs/guide/INDEX.md) → [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md)
- **카메라 녹화·보정·실물 검증을 맡았다면**: [실물 검증 순서](docs/guide/15_PHYSICAL_VALIDATION.md) · [카메라 녹화 안내](capture/README.txt) · [보정·동기화 도구](rig/README.md) · [마운트 검증 절차](rig/MOUNT_VALIDATION.md)
- **자세 추정 알고리즘·결과를 보려면**: [관측 어댑터](perception/observations/README.md) · [6DoF 융합](pose/README.md) · [알고리즘 설계](evaluation/pose_benchmark/ALGORITHM_DESIGN.md) · [단계별 효과](evaluation/pose_benchmark/ABLATION_STUDY.md) · [실패 사례](evaluation/pose_benchmark/FAILURE_ANALYSIS.md)
- **과거 단계별 문서·원자료를 찾으려면**: [자료 목록](docs/guide/SOURCE_MAP.md) · [아카이브](docs/archive/)
