# Computer Vision Term Project - Team 7: RGB 카메라로 상자의 자세 추적하기

QuadPose는 여러 RGB 카메라로 손에 든 상자의 3차원 위치와 회전(6DoF)을 추정한다. 치수를 아는 상자의 꼭짓점 8개와 모서리 12개를 각 영상에 투영하고, 실제로 보이는 선분에 가장 잘 맞는 자세를 구한다. 한 카메라에서 손이 모서리를 가릴 때 다른 시점이 얼마나 도움이 되는지가 프로젝트의 연구 질문이다. [프로젝트 개요](docs/guide/01_PROJECT_OVERVIEW.md) · [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md)

## 구현 현황

- **기존 기반 (`0c514ee`)** — 카메라 보정·점멸 동기화, Canny 경계·LSD 선분·SAM 2.1 마스크 추출, 여러 시점의 관측을 하나의 자세에 맞추는 코드를 갖췄다. 합성 벤치마크에서 시점 간 교차 검증은 전체 시점을 한꺼번에 사용한 방법보다 잘못 채택한 자세가 적었고, 측정을 보류한 프레임은 많았다. [영상 처리](docs/guide/05_IMAGE_PROCESSING.md) · [실험 결과와 판정 기준](docs/guide/10_EXPERIMENTAL_RESULTS.md)
- **이번 작업 (`0c514ee` → `79d2942`)** — 기존 자세 추정기를 두 카메라 통합 UI에 연결했다. 체커보드 보정부터 상자의 실시간 이동·회전 측정, 원본 영상과 그래프의 MP4 재생까지 이어진다. 점멸로 정렬한 4대 녹화 세션은 별도 도구로 3D 궤적을 재생하고 카메라 조합별 결과를 비교할 수 있다. [커밋별 변경 내역](docs/guide/14_DEVELOPMENT_HISTORY.md) · [오프라인 3D 재생](docs/MULTIVIEW_TRACKING_KO.md)

## 프로젝트 로드맵

Studio 자동 추적은 기본 다중 시점 추정과 짧은 회전 공백용 보조 융합을 함께 지원한다. 녹화에서는 두 경로의 자세와 경과시간을 구분해 확인할 수 있다. [보조 융합 실측과 시연 절차](docs/STUDIO_LIVE_POSE_ASSIST_KO.md)

- [x] **자세 추정 기반** — 상자 모델과 영상 모서리를 대응시키고 합성 데이터로 다중 시점 자세 추정·복구를 평가한다.
- [x] **두 카메라 실험 도구** — 보정, 이동·회전 추적, 자세 CSV·그래프 저장, 동기화 MP4 재생을 연결한다.
- [x] **카메라 조합 비교 도구** — 같은 녹화 관측으로 고정 1대, 고정 3대 네 조합, 가용 시점 전체와 교차 검증 결과를 비교한다.
- [ ] **실물 정확도 검증** — 보드와 상자의 치수를 재고 허용 오차를 정한다. 자로 표시한 거리와 눈금 회전판을 기준으로 변위, ±90° 회전의 부호, 한 바퀴 판정을 확인한다.
- [ ] **가림과 시간 검증** — 손 가림 뒤 잘못된 자세와 복구 시간을 기록한다. 공통 점멸로 노출 시차를 측정하고, 결측 프레임이 CSV·영상·그래프에서 일치하는지 대조한다. [현장 검토 목록](docs/guide/15_PHYSICAL_VALIDATION.md)
- [ ] **실촬영 1·3·4대 비교** — 동일 세션과 독립 지그 정답으로 조합별 위치·회전 오차, 유효 측정률과 오답률을 비교한다.
- [ ] **네 카메라 실시간 추적** — GPU 분할을 통합하고 실제 입력에서 측정 빈도와 표시 지연(p95)을 확인한다.
- [ ] **L자 강체 확장** — 예제 메시의 오목한 모서리까지 가시성을 계산하고, 실물의 투영·자세·복구 결과를 검증한다. [다중 카메라와 강체 확장 계획](docs/NEXT_MULTICAMERA_KO.md)

## 빠른 시작 (Windows, Python 3.10+)

**Studio 시연은 실시간 영상 확인 → 물체 인식 → 자세 추적 순서로 진행한다.** 첫 화면에서 CAM 01·02·03의 원본과 수신 속도를 확인한다. 최초 설치하거나 카메라를 옮겼다면 **카메라 및 녹화 설정 → 세 카메라 보정 시작**에서 25 mm 체커보드로 보정한다. 보정 후 **물체 인식 · 추적 시작**을 누르면 세 시점의 외곽과 모서리로 상자를 찾는다. 한 시점이 끊기거나 가려지면 검증된 두 카메라로 계속 측정하며, 화면의 **측정 CAM**에서 사용한 슬롯을 확인할 수 있다. 중심 위치는 어떤 쌍에서도 CAM 01 기준 mm로 표시한다. 회전은 영상에서 같은 모서리의 움직임을 구분할 수 있을 때 표시한다. 가림 후 회전 기준을 잃으면 위치는 계속 측정하며, **현재 회전을 0°로 설정**으로 각도의 기준을 다시 잡을 수 있다. **영상·좌표 녹화 → 녹화 종료 → 이 촬영의 결과 보기**에서 결과를 확인한다. [Studio 실행](03_Team7_Studio.cmd) · [두 카메라 전환 조건과 검증 결과](docs/STUDIO_TWO_VIEW_FALLBACK_KO.md)

**실시간 추적**의 네 번째 칸은 보정 후 3D 자세를 표시한다. 오른쪽에서 중심 위치와 회전을 읽고 **3D 크게** 또는 **추적 영상**으로 전환할 수 있다. 녹화용 카메라를 추가하려면 연결 전에 **카메라 및 녹화 설정 → 추가 원본 · CAM 04**에서 선택한다. 실시간 추적에는 CAM 01·02·03을 사용한다.

Studio의 카메라 기본 설정은 **MSMF · 1280×720 · 요청 30fps**다. 각 영상의 **수신 fps**는 PC가 해당 카메라에서 받은 프레임 수로 계산한다. 미리보기는 최대 약 20fps로 전송하고, 보정판은 초당 최대 5회 검사해 원본 영상 수신과 측정 주기를 분리한다.

**체커보드 보정**은 세 카메라를 고정하고 판만 옮겨 진행한다. 각 자세에서 판을 약 1초 멈추고, 표본 수가 늘면 판의 위치나 기울기를 바꾼다. 12세트부터 새 표본마다 자동으로 계산한다. 계산 중에는 판을 내려놓아도 된다. **검증 보류**에는 문제가 발생한 카메라 쌍과 원인이 표시된다. 독립 검증에서 같은 표본이 반복해 3 px를 초과하면 해당 촬영 때 판이나 카메라가 움직였는지 확인한다. 양쪽 카메라 쌍이 모두 통과하면 보정값이 저장되고 **검증된 보정값 적용 완료**가 표시된다. 취소하면 이번에 모은 표본은 지워진다.

**촬영 결과**는 왼쪽에 영상과 선택 시점 좌표, 오른쪽에 책상 위 회전·고정축 회전·변위·구간 회전 그래프를 표시한다. 가운데 경계선을 드래그하거나 방향키로 두 패널의 폭을 조절한다. 그래프를 누르면 네 커서와 영상이 같은 시점으로 이동한다. 구간 회전은 쿼터니언(w, x, y, z)과 회전벡터(X, Y, Z 성분, °) 중에서 선택할 수 있다. **표시 좌표 복사**는 표에 붙여넣을 수 있는 열 이름과 위치값을 복사한다. **전체 좌표 CSV**에는 시각, 카메라별 프레임 번호, 변위, 회전, 중심 위치가 들어가며 미측정 구간은 비워 둔다. **분석 MP4 만들기**로 카메라 영상과 그래프를 합성한다. 예전 2대 촬영은 기록된 두 시점으로 재생된다.

상단 **고급 도구(⋯) → 녹화 영상 분할**에서는 저장한 영상에 SAM 2.1 마스크를 만들 수 있다. **오프라인 분석·검증**에서는 저장된 세션의 보정·동기화·자세 추정과 벤치마크를 실행한다.

처음 사용하는 PC에서는 `Setup_Project.cmd`를 실행한다. 결과 그래프와 MP4를 만들려면 프로젝트 루트의 PowerShell에서 재생용 의존성도 설치한다. [환경 설치](Setup_Project.cmd)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[replay]"
```

1. **보정** — 두 카메라를 고정하고 통합 UI에서 **영상 보정 시작**을 누른다. 한 칸 25 mm, 내부 교점 8×6인 체커보드를 거리와 기울기를 바꿔 보여 준다. 서로 다른 자세 12쌍 이상을 모으면 보정과 검증을 진행한다. [통합 UI](01_Camera_Recorder.cmd) · [보정 기준](docs/guide/04_CAMERA_GEOMETRY.md)
2. **측정·녹화** — 100×100×50 mm 상자의 정사각형 앞면을 수직으로 세운다. 1번 영상에서 왼쪽 위부터 시계 방향으로 네 꼭짓점을 클릭한다. 녹색 모서리가 보이면 **이동 녹화 시작**, 마칠 때 **녹화 중단 · 그래프 보기**를 누른다. 변위는 첫 유효 자세의 중심을 원점으로 삼아 1번 카메라 축 기준 mm로 표시한다. [촬영 절차](docs/guide/13_IMPLEMENTATION_GUIDE.md)
3. **결과·재생** — `outputs/motion_takes/<촬영 폴더>/`에 두 원본 AVI, 프레임 시각, `motion_pose.csv`가 저장된다. CSV 저장 후 `motion_result.png`를 생성한다. 그래프 생성에 실패하면 재생 의존성을 설치하고 **결과 열기**를 실행해 저장된 CSV에서 그래프를 다시 만들 수 있다. 재생기에서 자세 CSV를 선택하면 두 영상과 그래프를 담은 `motion_replay.mp4`를 만든다. 측정을 보류한 구간은 그래프에 비워 둔다. [그래프 열기](04_Motion_Results.cmd) · [MP4 재생](05_Motion_Replay.cmd)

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
