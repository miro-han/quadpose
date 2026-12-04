# QuadPose Studio 사용과 연구 재현

## 실시간 추적과 녹화

1. `Setup_Project.cmd`로 환경을 준비하고 `QuadPose_Studio.cmd`를 연다. 실시간 추적에서 카메라 슬롯과 장치, 해상도, FPS를 선택한 뒤 연결한다. [설치 안내](../../README.md#7-빠른-시작-및-studio-실행-안내)
2. 배치가 같으면 기존 보정을 불러온다. 장치나 배치가 달라졌으면 체커보드로 다시 보정한다. 직육면체, STEP 모델, Vision Shape 중 시편에 맞는 추적 모드를 사용한다. [보정 기준](04_CAMERA_GEOMETRY.md) · [STEP 모델 추적](../STUDIO_CAD_TRACKING_KO.md)
3. 원본만 녹화하거나 영상과 자세를 함께 녹화한다. 저장이 끝나면 촬영 결과에서 세션을 연다. 기본 저장 위치는 `recordings/`다. [녹화와 측정 결합](../../capture/motion_take.py)

## 촬영 결과

촬영 결과 화면은 새 `recordings/`와 기존 `outputs/motion_takes/`에서 자세 CSV가 있는 완료 세션을 읽는다. 카메라 영상과 3D 자세를 재생하거나 그래프 커서로 시점을 이동한다. 자세 CSV와 분석 MP4를 내려받을 수 있다. [촬영 결과 백엔드](../../studio/motion_library.py)

기본 추정 알고리즘은 Hardware-aware Online이다. Proximity, Geometric, Photometric은 연구용 비교 옵션이다. 같은 촬영에서 알고리즘을 바꾸면 현재 재생 시점을 유지한다. 재계산 결과의 현재 저장 위치는 `outputs/studio/variants/`다. [알고리즘 재계산](../../studio/algorithm_variants.py)

## 분할과 오프라인 분석

1. 필요하면 `Setup_Project.cmd --sam`으로 모델 실행 환경을 준비한다. 고급 도구의 **녹화 영상 분할**에서 영상과 구간을 선택하고 프롬프트를 지정한다. 마스크 미리보기 후 분할을 실행한다. [SAM 사용 안내](../../perception/segmentation/README.txt)
2. **오프라인 분석·검증**에서 분석 단계를 실행하고 결과를 확인한다. 연구 CLI로 마스크와 LSD 산출물을 처리할 때는 원본 프레임 번호, 카메라 ID, 픽셀 좌표계와 보정 정보를 확인한다. [실영상 어댑터 예제](../../perception/observations/README.md)
3. Phase IV는 작은 테스트, 개발 분할 비교, 독립 시험, 결과 재생성 순으로 확인한다. 원본 실험을 보존하려면 새 경로에 결과를 저장한다. [Phase IV 재현](../../evaluation/pose_benchmark/README.md) · [고정 설정](../../evaluation/pose_benchmark/benchmark_config.json)

기존 4슬롯 오프라인 데이터는 점멸 정렬과 실험 설정을 사용해 재현할 수 있다. `tools.replay_pose_3d`는 세계 좌표 궤적과 GIF를 생성하고 `tools.compare_camera_views`는 같은 관측을 카메라 구성별로 비교한다. 초기 4분할 독립 녹화기의 소스는 리팩토링 이전 커밋 `1c2e25f`에서 확인할 수 있다. [오프라인 3D 재생](../MULTIVIEW_TRACKING_KO.md) · [카메라 구성 비교](../NEXT_MULTICAMERA_KO.md)
