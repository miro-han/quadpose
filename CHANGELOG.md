# QuadPose 변경 이력

v0.1–v0.8은 기존 구현과 연구 기록에 소급해서 부여한 마일스톤이다. v0.9.x는 제품화 작업 단위이며, 아래 버전 표기는 릴리스 발행 이력과 별개다. 구현 스냅샷과 재현 보고서는 [문서 목차](docs/INDEX.md)에 연결했다.

## v0.9.3 · Native Performance Optimization

- 모서리 후보 픽셀 탐색, 서브픽셀 보간, 모서리별 이상치 제거를 C++17 커널로 결합했다. 네이티브 확장 설치 시 Studio에서 자동으로 사용하고 Python 구현을 명시적으로 선택할 수 있다.
- C++에서 모서리 적합의 가시성, 잔차·Jacobian 조립, 반복 갱신을 실행한다. OpenCV의 왜곡 투영과 NumPy의 rank·강건 최소제곱 계산을 재사용한다.
- 녹화 구간별 추정 지연과 실제 도착 간격 재생의 입력·처리·출력 수를 계측한다. [성능과 수치 비교](docs/development/v0.9/2026-12-05_v0.9.3_native_performance_KO.md)
- OpenCV 1·2·4·8스레드와 시드·카메라 병렬화를 비교했다. Studio 및 리허설 시작 옵션에서 주 프로세스의 OpenCV 스레드 수를 선택할 수 있다.

## v0.9.2 · Tracking Core Consolidation

- 비동기 자세 추정과 융합을 `rig/async_pose/`로 옮겼다. 실시간 추적과 녹화의 인과적 프레임 묶음 측정, 보조 인계 검증과 재생 입력을 공유한다.
- 온라인 예측과 오프라인 복원의 모서리 관측 검증을 공통화했다. 기존 비인과 복원, 3카메라 환경에서의 두 시점 fallback과 8개 선택 알고리즘을 유지한다.
- 초기 2카메라 전용 추정기와 4슬롯 연구 CLI, 종료된 실험 및 생성물을 정리했다. CAD 물리 특징점 추론과 Studio가 호출하는 합성 기하 검증을 유지한다.
- 테스트를 패키지별로 이동하고 wheel에서 제외했다. Python 배포명을 `quadpose`로 변경하고 Python과 프론트엔드를 0.9.2로 갱신했다. [구현과 검증 기록](docs/development/v0.9/2026-12-05_v0.9.2_tracking_core_KO.md)

## v0.9.1 · Studio Polish

- 실시간 및 촬영 결과에 축별 누적, 연속 Euler 각, 최단 상대 회전각, Quaternion을 추가했다. 추적 공백을 표시하고 같은 세션의 알고리즘을 바꿔도 재생 시점을 유지한다.
- Pretendard v1.3.9를 Studio와 PNG·MP4 출력에 내장하고 로컬 파일로 배포한다.
- 사용자 안내를 루트 README로 통합했다. 연구 보고서와 재현 절차를 `docs/research/v0.X/`로 옮기고 제품화 작업을 `docs/development/v0.9/`에 기록했다.
- Python 배포 및 프론트엔드 패키지 버전을 0.9.1로 설정했다. [구현과 검증 기록](docs/development/v0.9/2026-12-04_v0.9.1_studio_polish_KO.md)
- 구형 전달 ZIP 생성기와 검증용 중간 산출물, Git 원본과 일치한 중복 이미지를 정리했다. [정리 목록과 근거](docs/development/v0.9/2026-12-04_v0.9.1_studio_polish_KO.md#v091-마무리-정리)

## v0.9.0 · Studio Consolidation

- 실시간 추적, 촬영 결과, 녹화 영상 분할과 오프라인 분석을 QuadPose Studio에 모았다.
- Windows 실행기를 `QuadPose_Studio.cmd`로 통합하고 사용 경로에서 독립 GUI를 제거했다. 설치기는 기존 가상환경을 재사용하며 선택형 SAM 환경을 지원한다. [통합 구현과 검증 기록](docs/development/v0.9/2026-12-04_v0.9.0_studio_consolidation_KO.md)

## v0.8 · Partial Observation Fusion

- 제외된 제3시점의 부분 모서리 보정 세 방법을 합성 정답과 실물 녹화에 적용했다. 변형은 비교용으로 제공하고 Hardware-aware Online을 기본으로 유지했다. [보고서](docs/research/v0.8/2026-12-04_partial_observation_fusion_KO.md)

## v0.7 · Hardware-aware Motion Capture

- 비동기 시차, 서브픽셀 모서리와 자세 인계를 반영한 온라인 추정 및 오프라인 SE(3) 복원을 구현했다. 독립 녹화에서 관측 지지 복원과 보간을 구분해 검증했다. [보고서](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md)

## v0.6 · General Rigid-body & CAD Tracking

- 정지 실물의 3D 모서리와 실루엣 기반 형상을 복원하고, 계단형 시편에 STEP 솔리드 추적을 연결했다. 물리 특징점 검출 기반 재획득을 별도로 검증했다. [STEP 추적](docs/research/v0.6/2026-12-03_studio_cad_tracking_KO.md) · [Track B](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md)

## v0.5 · Temporal Robustness & Asynchronous Fusion

- 가림과 복합 회전의 자세 손실을 진단하고 카메라별 비동기 자세 융합을 제한된 단기 보조로 연결했다. [채택 판단](docs/research/v0.5/2026-12-03_studio_async_fusion_decision_KO.md) · [실카메라 통합](docs/research/v0.5/2026-12-03_studio_live_pose_assist_KO.md)

## v0.4 · Physical Multi-camera Motion Capture

- 4슬롯 오프라인 재생, 실물 체커보드 보정과 녹화 자세 재생을 구현했다. 실시간 추적을 세 시점과 검증된 두 시점 폴백으로 확장했다. [오프라인 재생](docs/research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md) · [세 카메라 추적](docs/research/v0.4/2026-12-02_studio_two_view_fallback_KO.md)

## v0.3 · Robust Geometric Estimation

- 대각 배치, 가림과 물리 모서리 ID 판정을 비교했다. 반복 할당, 제외 시점 검증과 재획득을 고정 벤치마크에서 평가했다. [배치 비교](docs/research/v0.3/2026-11-26_camera_layout_comparison_KO.md) · [벤치마크](docs/research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md)

## v0.2 · Model-based Multi-view Geometry

- 알려진 직육면체 모델의 코너와 선분을 다중 시점에 투영해 공동 SE(3) 자세를 계산했다. 네 시점과 3-of-4 가설, 보정·시간 정렬과 관측 어댑터를 검증했다. [융합 실험과 재현 절차](docs/research/v0.2/2026-11-26_phase2_results_KO.md)

## v0.1 · Initial Perception

- RGB 영상을 녹화하고 SAM 2.1 분할과 Canny·LSD 영상 관측 후보를 기록했다. [초기 인계](docs/research/v0.1/2026-11-24_project_context_KO.md) · [에지 실험](docs/research/v0.1/2026-11-26_canny_lsd_comparison_KO.md)
