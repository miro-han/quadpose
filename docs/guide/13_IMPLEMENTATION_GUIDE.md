# 어디서 시작해 무엇을 확인할까

PowerShell에서 프로젝트 루트로 이동한다. 기존 의존성이 있는 환경을 사용한다. Phase IV 실험에는 새 GPU 환경 구성이 필요하지 않다. 신규 연구 결과는 원래 저장된 실험을 덮어쓰지 않도록 새 경로로 재현한다. [설치 및 버전 기록](../ENVIRONMENT_REPORT.md)

## 두 카메라로 상자의 이동과 회전을 기록하기

1. 두 카메라를 고정하고 **01_Camera_Recorder.cmd**를 연다. 처음 연결했거나 카메라 배치를 바꿨다면 체커보드로 영상 보정을 진행한다. 이미 보정한 같은 배치에서는 상자 면 선택 단계로 이어갈 수 있다. [통합 UI 실행](../../01_Camera_Recorder.cmd) · [보드 규격과 보정 기준](04_CAMERA_GEOMETRY.md)
2. 책상 위 회전을 측정하려면 100×100 mm 앞면을 수직으로 세우고 1번 영상에서 왼쪽 위 → 오른쪽 위 → 오른쪽 아래 → 왼쪽 아래를 클릭한다. 양쪽 영상에서 자세가 확인되면 **이동 녹화 시작**, 실험을 마치면 **녹화 중단 · 그래프 보기**를 누른다. [모서리와 측정 보류 표시](05_IMAGE_PROCESSING.md)
3. `outputs/motion_takes/<촬영 폴더>/`에 두 원본 AVI, 카메라별 시각 CSV, `session.json`, 촬영 당시의 `calibration.json`, `motion_pose.csv`, `motion_result.png`가 저장된다. 자세 CSV의 한 행은 저장된 1번 카메라 프레임 하나다. 두 원본 프레임에 대응하는 측정이 있을 때만 이동·회전 값이 들어간다. [측정 결과 저장](../../capture/motion_take.py)
4. 지난 실험의 그래프는 **04_Motion_Results.cmd**에서 연다. 두 원본 영상과 측정 그래프를 함께 보려면 **05_Motion_Replay.cmd**에서 해당 `motion_pose.csv`를 선택한다. 같은 폴더에 `motion_replay.mp4`가 만들어진다. 재분석 결과는 그 결과 폴더의 CSV를 선택한다. 새 환경에서 내보내려면 프로젝트 루트에서 `.\.venv\Scripts\python.exe -m pip install -e ".[replay]"`를 실행한다. [그래프 열기](../../04_Motion_Results.cmd) · [동기화 MP4 만들기](../../05_Motion_Replay.cmd)

## 기존 4분할 녹화와 오프라인 분석

1. 슬롯과 장치 ID를 확인하고 카메라별 AVI·CSV와 session.json을 저장한다. 1~4대 녹화에는 4분할 녹화기를 사용한다. 라이브 하드웨어가 없으면 기존 측정과 합성 테스트를 사용한다. [4분할 녹화기 실행](../../capture/Start_Camera_UI.cmd)
2. [02_Object_Tracking.cmd](../../02_Object_Tracking.cmd)에서 짧은 구간을 선택해 첫 프레임의 상자를 지정한다. 실제 파일에서 결과를 다시 읽을 때는 session 상태, PNG 수와 원본 프레임 인덱스를 확인한다.
3. [실영상 어댑터의 예제 명령](../../perception/observations/README.md)을 따라 Canny/LSD·마스크에서 관측 JSON과 오버레이를 만든다. 보정된 동시 그룹은 별도의 rig.json, 정렬 근거, 실측 모델과 초기 자세가 필요하다.
4. [Phase IV 재현 절차](../../evaluation/pose_benchmark/README.md)에서 작은 테스트, 개발 분할 비교, 독립 시험, 결과 재생성 순서로 확인한다. [고정 설정](../../evaluation/pose_benchmark/benchmark_config.json)과 함께 시드·카메라 부호·물체 치수·초기화 범위를 확인한다.

점멸로 시각 정렬을 검증한 4슬롯 세션에서는 3개 이상 시점이 자세를 지지한 그룹을 측정으로 기록한다. `tools.replay_pose_3d`는 세계 좌표의 `trajectory.json`과 `replay.gif`를 만들고, `tools.compare_camera_views`는 같은 관측으로 고정 1대, 고정 3대 네 조합, 가용 시점 전체와 교차 검증을 비교한다. 독립 지그 자세를 제공하면 그 그룹의 위치·회전 오차도 계산한다. [재생 입력과 실행 예](../MULTIVIEW_TRACKING_KO.md) · [카메라 수 비교 명령](../NEXT_MULTICAMERA_KO.md)

**파일 해석 예.** 픽셀 공간이 raw distorted인데 후단이 왜곡 없는 K 픽셀로 읽으면 가장자리의 선이 체계적으로 빗나간다. 세션 이름이 달라도 `camera_1.avi`는 반복될 수 있으므로 경로·장치·프레임·보정 ID를 함께 비교한다. 원본 샘플은 독립 촬영 파일이므로 다중 시점 입력처럼 시간을 맞추지 않는다.

기존 실행 환경·촬영 UI·Phase I–III의 구현과 결과는 그대로 접근할 수 있다. 루트 README 개정 전 바이트 사본과 시작 시점 해시는 [보존 기록](../../evaluation/pose_benchmark/provenance/)에 있다.
