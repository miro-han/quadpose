# QuadPose

QuadPose는 보정된 범용 RGB 카메라로 강체의 3차원 위치와 자세(6DoF)를 추정하는 연구 프로젝트입니다. **QuadPose Studio**에서 카메라 연결, 체커보드 보정, 실시간 추적, 원본 녹화와 촬영 후 분석을 수행합니다.

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:52:05+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `6dd9155813fe82b4975e237c3b694c2686343f55`
- **first_committed_at** · 2026-11-26T12:52:58+09:00

현재 작업 버전은 **v0.9.3 Native Performance Optimization**입니다. [변경 이력](CHANGELOG.md) · [연구 및 개발 마일스톤](docs/INDEX.md)

## 지원 장비와 운용 범위

- 실시간 6DoF 운용은 최대 세 대의 USB RGB 카메라를 사용합니다. Windows에서 DirectShow와 MSMF를 선택할 수 있습니다. 연구 장비는 SILUNA Q-26-1080P 세 대이며, 대표 운용 해상도는 1280×720입니다.
- 알려진 치수의 직육면체, 프로젝트에 포함된 계단형 시편의 STEP 모델, 영상에서 복원한 형상을 사용할 수 있습니다. 세 대를 보정해 운용하며 가림 등으로 한 시점이 유효하지 않으면 검증된 두 시점으로 추정할 수 있습니다.
- 카메라는 하드웨어 동기화 없이 동작합니다. 자동초점, 자동노출, 롤링셔터, 모션 블러, 가림은 관측 품질과 추적 연속성에 영향을 줍니다.

## 설치 및 실행

1. ZIP으로 받았다면 쓰기 가능한 폴더에 압축을 풉니다. Python 3.10 이상이 설치된 Windows에서 [Setup_Project.cmd](Setup_Project.cmd)를 실행합니다. 기존 `.venv`를 재사용하고 이전 배포명 `team7-plate-tracking`을 `quadpose`로 교체합니다. 카메라 탐색, PNG와 MP4 생성에 필요한 패키지도 설치합니다. 최초 설치에는 인터넷이 필요합니다.
2. [QuadPose_Studio.cmd](QuadPose_Studio.cmd)를 엽니다. 터미널에서는 저장소 루트에서 `.\.venv\Scripts\python.exe -m studio.server`를 실행할 수 있습니다.
3. SAM 2.1 영상 분할이 필요하면 `Setup_Project.cmd --sam`을 실행합니다. 설치 후 **고급 도구 → 녹화 영상 분할**에서 영상 구간과 포함·제외 프롬프트를 지정하고 마스크를 확인합니다. CPU에서는 짧은 구간으로 시작합니다.

배포본에는 프론트엔드 빌드가 포함됩니다. 프론트엔드 소스를 변경했다면 `studio/frontend/`에서 `npm ci`와 `npm run build`를 실행합니다.

### Windows 네이티브 빌드

`Setup_Project.cmd`로 설치한 Python 경로는 컴파일러 없이 실행됩니다. 네이티브 wheel을 빌드하려면 Windows용 CPython 개발 헤더·라이브러리, Visual Studio 2022 Build Tools의 C++ 데스크톱 개발 워크로드, Windows SDK가 필요합니다. setuptools가 빌드 환경에 pybind11을 설치합니다.

```powershell
$env:QUADPOSE_BUILD_NATIVE = '1'
.\.venv\Scripts\python.exe -m pip wheel . --no-deps -w dist
Remove-Item Env:QUADPOSE_BUILD_NATIVE
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps (Get-ChildItem dist\quadpose-0.9.3-cp*-win_amd64.whl | Select-Object -First 1).FullName
```

`QUADPOSE_NATIVE=auto`가 기본값입니다. 확장을 찾으면 C++ 모서리 탐색과 자세 적합을 사용합니다. `QUADPOSE_NATIVE=0`은 Python 구현을 선택하고, `QUADPOSE_NATIVE=1`은 네이티브 모듈을 요구합니다. 실제 백엔드는 설치 환경에서 `python -c "from rig.native import backend; print(backend)"`로 확인할 수 있습니다. 저장소 루트에서 직접 실행하는 Studio에도 적용하거나 이전 로컬 확장을 교체하려면 빌드 환경에 pybind11을 설치한 뒤 `QUADPOSE_BUILD_NATIVE=1`로 `python setup.py build_ext --inplace`를 실행합니다. [빌드 및 재생 검증](docs/development/v0.9/2026-12-05_v0.9.3_native_performance_KO.md)

Studio의 주 프로세스는 기본적으로 OpenCV 2스레드를 사용합니다. `QuadPose_Studio.cmd --opencv-threads 1`로 시작하면 주 프로세스에서 1스레드를 사용합니다. [스레드별 실측](docs/development/v0.9/2026-12-05_v0.9.3_native_performance_KO.md#후속-검증--cpu-병렬성)

## 카메라 연결부터 녹화까지

1. **실시간 추적**에서 슬롯별 장치, 해상도, 요청 FPS를 선택하고 연결합니다.
2. 같은 장치와 배치를 사용하면 저장된 보정을 불러옵니다. 배치나 영상 모드를 바꿨으면 내부 교점 8×6 체커보드를 모든 카메라에서 함께 보여 주며 새로 보정합니다.
3. 시편에 맞는 추적 방식을 고릅니다. 시편을 공통 시야에서 잠시 정지시키고 **물체 인식 · 추적 시작**을 누릅니다.
4. 영상만 저장하거나 추적 중 영상과 자세를 함께 녹화합니다. 기본 저장 위치는 `recordings/`입니다. 세션에는 `session.json`, 카메라별 AVI와 타임스탬프 CSV가 저장됩니다. 자세를 기록하면 보정 정보와 `motion_pose.csv`도 저장됩니다.

## 촬영 결과 분석

**촬영 결과**에서 완료된 자세 세션을 엽니다. `recordings/`와 기존 `outputs/motion_takes/`를 읽고, 계산한 알고리즘 변형은 `outputs/studio/variants/`에 저장합니다. 그래프, 각도 판독과 3D 자세는 같은 재생 시점을 따릅니다. 같은 세션에서 알고리즘을 바꾸면 해당 시점을 유지합니다.

변위와 회전의 CAM 01 FRD 축은 X 전방, Y 오른쪽, Z 아래입니다. 기본 **누적 축별 회전량**은 현재 연속 구간에서 측정한 회전 증분의 합입니다. **연속 Euler 각**, 시작 자세와의 **최단 상대 회전각(0–180°)**, 고급 **Quaternion**을 선택할 수 있습니다. 그래프의 점선은 회전 이력 단절을 뜻합니다. 파생 FRD CSV는 네 표현을 담으며, PNG와 분석 MP4는 기본 누적 표시를 사용합니다. 자세와 구간 기준은 [회전 분석과 데이터 형식](docs/guide/13_IMPLEMENTATION_GUIDE.md#회전-분석과-데이터-형식)에서 확인합니다.

### 추정 알고리즘

| 선택지 | 용도 |
|---|---|
| Hardware-aware Online | 직육면체 온라인 추정 기본값 |
| Stock Online | 기존 직육면체 추정과 비교 |
| Partial Fusion · Proximity / Geometric / Photometric | 제외된 제3시점의 부분 모서리를 활용하는 실험 |
| Offline Mocap | 전체 촬영을 이용한 SE(3) 궤적 복원 |
| CAD / Vision | 계단형 STEP 모델 또는 영상으로 복원한 형상 기반 추적 |

**촬영 원본**은 녹화 당시의 실제 추정 경로로 저장한 결과입니다. 라이브 화면의 시편 선택과 결과 화면의 알고리즘 변형 선택은 별도입니다.

## 연구 성과와 한계

- 합성 실험에서 다중 시점 교차 검증으로 잘못된 유효 출력을 억제했습니다. 실물 녹화의 재처리에서는 하드웨어 인지 온라인 추정과 STEP 솔리드 추적이 가림과 복합 회전 구간의 자세 가용성을 개선했습니다.
- 제3시점 부분 관측은 일부 합성 조건에서 병진 오차를 줄였지만, 오대응과 시간·보정 편향 조건에서 회전과 깊이 분산이 커졌습니다. 부분 융합은 연구용으로 제공됩니다.
- 실제 카메라의 촬영·보정·라이브 검증 기록과 저장된 녹화의 재생·재계산 검증은 [문서 목차](docs/INDEX.md)에서 각각 확인할 수 있습니다. 외부 계측 장비 대비 절대 정확도와 센서의 정확한 행 판독 시간은 아직 검증되지 않았습니다.

## 시스템 구조와 재현

| 경로 | 역할 |
|---|---|
| [studio/](studio/) · [capture/](capture/) | Studio UI와 RPC, 장치 연결, 원본과 자세 기록 |
| [rig/](rig/) · [pose/](pose/) | 카메라 보정과 시각 정렬, 온라인·오프라인 자세 추정, 독립 기하 연구 |
| [perception/](perception/) · [learning/](learning/) | 영상 관측, SAM 2.1, 학습 기반 물리 꼭짓점 보조 |
| [tools/](tools/) · [evaluation/](evaluation/) | 분석 출력, 운영 알고리즘 검증, Studio 합성 기하 benchmark |

실시간과 저장 영상의 후보 측정은 `rig/tracking_core.py`를 공유합니다. 비동기 단안 추적과 보조 융합은 `rig/async_pose/`에 있습니다. **오프라인 분석·검증**의 자세 benchmark는 합성 관측으로 기하 기반 대응·자세 추정 정책을 평가합니다.

자세한 명령과 고정 설정은 [문서 목차](docs/INDEX.md)와 [연구 재현 가이드](docs/guide/13_IMPLEMENTATION_GUIDE.md)에 있습니다. 저장소 루트에서 전체 회귀를 실행합니다.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v
.\.venv\Scripts\python.exe -m tools.motion_replay <세션-폴더>
```

별도로 계산한 결과의 MP4를 만들 때는 `--take <원본-세션-폴더>`로 카메라 원본을 지정합니다.

## 라이선스와 제3자 자산

Pretendard v1.3.9의 공식 미수정 배포본을 사용합니다. Studio는 Pretendard Variable WOFF2를 `studio/frontend/public/fonts/`에서 빌드해 `dist/fonts/`에서 로컬로 제공합니다. Matplotlib과 Pillow는 `tools/assets/`의 Pretendard Regular TTF를 사용합니다. 각 배포 위치에 글꼴 저작권과 SIL Open Font License 1.1을 포함합니다. 이 고지는 Pretendard 자산에 적용됩니다. [공식 릴리스](https://github.com/orioncactus/pretendard/releases/tag/v1.3.9) · [Pretendard 라이선스](tools/assets/OFL-Pretendard.txt)

선택 설치하는 SAM 2.1은 해당 프로젝트의 고지와 배포 조건을 따릅니다. [SAM 2 공식 저장소](https://github.com/facebookresearch/sam2)
