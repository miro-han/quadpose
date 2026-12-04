# QuadPose 문서 목차

- **Created** · 2026-12-04T20:34:08+09:00
- **Updated** · 2026-12-04T20:51:46+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `6dd9155813fe82b4975e237c3b694c2686343f55`

설치, 연결, 보정과 녹화 절차는 [QuadPose README](../README.md)에서 시작한다. 기술 및 연구 문서의 시각은 Asia/Seoul(UTC+09:00) 기준이다.

v0.1–v0.8은 기존 연구를 소급 분류한 마일스톤이다. 기존 문서 안의 Phase 표기는 당시 기록으로 읽는다. 아래 커밋은 해당 구현과 재현 자료의 Git 스냅샷이다. 초기 여러 마일스톤을 같은 공개 스냅샷에서 확인할 수 있다. 버전 변경은 [CHANGELOG](../CHANGELOG.md)에 기록한다.

보고서 기준일은 문서에 기록된 날짜 또는 최초 Git 등록일이다. 최초 작성 시각을 확인한 경우에만 HHMM을 사용하고, 등록 시각은 `first_committed_at`으로 표시한다.

## 사용 및 기술 가이드

### 시스템 아키텍처

[시스템 구조](guide/03_SYSTEM_ARCHITECTURE.md) · [카메라 기하](guide/04_CAMERA_GEOMETRY.md) · [측정 데이터와 회전 규약](guide/13_IMPLEMENTATION_GUIDE.md#회전-분석과-데이터-형식)

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-26 | [QuadPose 프로젝트 개요](guide/01_PROJECT_OVERVIEW.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [QuadPose 시스템 구조와 측정 흐름](guide/03_SYSTEM_ARCHITECTURE.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [카메라 보정과 좌표계](guide/04_CAMERA_GEOMETRY.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [영상 분할과 기하 관측](guide/05_IMAGE_PROCESSING.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [물리 특징점과 모서리 대응](guide/06_FEATURE_CORRESPONDENCE.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [재투영 잔차 기반 6DoF 자세 추정](guide/07_POSE_ESTIMATION.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [다중 시점 융합과 부분집합 검증](guide/08_MULTI_VIEW_FUSION.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [카메라 설치 배치와 시야](guide/09_CAMERA_LAYOUT.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [실험 지표와 결과 해석](guide/10_EXPERIMENTAL_RESULTS.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [처리율과 지연 계측](guide/11_REALTIME_PERFORMANCE.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [자세 추정의 실패 사례와 한계](guide/12_LIMITATIONS.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [QuadPose Studio 분석과 연구 재현](guide/13_IMPLEMENTATION_GUIDE.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [실제 카메라 검증 절차와 기록](guide/15_PHYSICAL_VALIDATION.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [QuadPose 기술 용어집](guide/GLOSSARY.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [기술 가이드 출처와 구현 범위](guide/REFERENCES.md) | guide | active | Git 등록 · 시각 미확인 |

## 연구 마일스톤

### v0.1 · Initial Perception

카메라 녹화, SAM 2.1 대상 분할, Canny·LSD 관측 후보를 검증했다.

[초기 통합 스냅샷 · `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-11-24 | [초기 인계 파일 구성과 변경 이력](research/v0.1/2026-11-24_file_organization_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-24 | [초기 다중 카메라 연구 진행 요약](research/v0.1/2026-11-24_notion_summary_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-24 | [초기 프로젝트 상태와 작업 인계](research/v0.1/2026-11-24_project_context_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-25 | [초기 QuadPose 코드베이스 감사](research/v0.1/2026-11-25_codebase_audit_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-25 | [SAM 2.1 실행 환경과 벤치마크](research/v0.1/2026-11-25_environment_report_KO.md) | experiment | archived | 문서 · 시각 미확인 |
| 2026-11-26 | [Canny와 LSD 선분 비교 실험](research/v0.1/2026-11-26_canny_lsd_comparison_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [초기 전체 인계 패키지의 구성과 검증](research/v0.1/2026-11-26_full_package_start_here_KO.md) | history | archived | Git 등록 · 시각 미확인 |

### v0.2 · Model-based Multi-view Geometry

실측 직육면체의 코너·모서리를 다중 시점에 투영해 공동 SE(3)로 적합하고, 네 시점과 3-of-4 가설을 합성 자료에서 비교했다.

[기하 구현과 Phase I–II 실험 · `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-11-24 | [카메라 보정 기반 강체 추적 설계 기록](research/v0.2/2026-11-24_calibrated_tracking_plan_KO.md) | decision | superseded | 문서 · 시각 미확인 |
| 2026-11-25 | [문헌과 구현 출처](research/v0.2/2026-11-25_geometry_references_KO.md) | guide | active | 문서 · 시각 미확인 |
| 2026-11-26 | [대응과 자세 추정 후보 비교](research/v0.2/2026-11-26_algorithm_comparison_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [서로 다른 시점의 관측을 같은 상자에 연결하는 방법](research/v0.2/2026-11-26_feature_fusion_research_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 합성 융합 백엔드 CPU 시간](research/v0.2/2026-11-26_fusion_backend_timing_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [신뢰도 학습용 계약](research/v0.2/2026-11-26_neural_reliability_contracts_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase I 투영·융합 독립 검증](research/v0.2/2026-11-26_phase1_independent_audit_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 카메라 보정과 시각 정렬 재현](research/v0.2/2026-11-26_phase2_calibration_and_sync_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 다중 시점 융합 실험과 재현 절차](research/v0.2/2026-11-26_phase2_results_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 합성 다중 시점 융합 벤치마크](research/v0.2/2026-11-26_phase2_synthetic_fusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [네 시점 강체 추적의 통합 제안](research/v0.2/2026-11-26_proposed_architecture_KO.md) | decision | superseded | Git 등록 · 시각 미확인 |
| 2026-11-26 | [실제 프레임의 기하 관측과 대응 실험](research/v0.2/2026-11-26_recorded_frame_observations_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [초기 다중 시점 자세 추정 연구 노트](research/v0.2/2026-11-26_research_notes_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [SAM 2.1 처리 시간과 LK 추적 비교](research/v0.2/2026-11-26_sam_lk_profiling_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [합성 다중 시점 직육면체 추적 실험](research/v0.2/2026-11-26_synthetic_multiview_fusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |

### v0.3 · Robust Geometric Estimation

대각 마운트, 물리 모서리 ID, 제외 뷰 검증, 반복 할당과 재획득을 독립 합성 시험에서 비교했다.

[Phase III–IV 벤치마크 구현 · `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357) · [가이드 정리 기준 · `0c514ee`](https://github.com/miro-han/quadpose/tree/0c514ee1c26b0165de798f3789ebf46be608b556)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-11-26 | [Phase III 카메라 배치 비교와 현장 후보](research/v0.3/2026-11-26_camera_layout_comparison_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase III 대각 마운트 기하 비교](research/v0.3/2026-11-26_diagonal_camera_geometry_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [대각 카메라 배치와 블라인드 자세 추정](research/v0.3/2026-11-26_diagonal_camera_pose_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [네 번째 카메라 설치와 보정 가능성](research/v0.3/2026-11-26_diagonal_mount_validation_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [대각 카메라 배치와 손 가림 실험](research/v0.3/2026-11-26_mount_occlusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase IV 대응과 반복의 개발용 절제 실험](research/v0.3/2026-11-26_phase4_ablation_study_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase IV 기하 추정기 설계](research/v0.3/2026-11-26_phase4_algorithm_design_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase IV 고정 벤치마크 설계와 재현](research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase IV 실패 분석](research/v0.3/2026-11-26_phase4_failure_analysis_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [교차 시점 가설 평가와 추적 복구](research/v0.3/2026-11-26_phase4_hypotheses_and_recovery_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase IV 기하학 참고 자료](research/v0.3/2026-11-26_phase4_references_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [자세 적합 후 물리 모서리 ID 검증](research/v0.3/2026-11-26_physical_edge_identity_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Radeon 680M OpenCL 성능과 관측 처리 실험](research/v0.3/2026-11-26_radeon_opencl_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [실험 장치 선택과 자원 격리 기록](research/v0.3/2026-11-26_resource_isolation_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Team 7 다중 카메라 상자 추적](research/v0.3/provenance/baseline_root_document.md) | history | archived | Git 등록 · 시각 미확인 |

### v0.4 · Physical Multi-camera Motion Capture

기존 4슬롯 오프라인 재생을 연결하고, 실시간 촬영에서 두 시점 보정부터 세 시점 추적과 두 시점 폴백까지 확장했다.

[4슬롯 오프라인 재생 · `3cc8487`](https://github.com/miro-han/quadpose/tree/3cc84872c6832492131f6bffb31e95fc23401f4a) · [두 시점 통합 · `79d2942`](https://github.com/miro-han/quadpose/tree/79d294217a64f5d37b667f78a0bfab0eac3ee75c) · [세 시점 추적 · `8695925`](https://github.com/miro-han/quadpose/tree/8695925a16912ff6caa0e4b215a04ef9489e3a2f)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-11-26 | [QuadPose 개발 이력과 결정 근거](research/v0.4/2026-11-26_early_development_history_KO.md) | history | archived | Git 등록 · 시각 미확인 |
| 2026-11-28 | [기존 4슬롯 다중 카메라 오프라인 재생](research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-28 | [다중 카메라 실험과 실시간 강체 추적 개발 순서](research/v0.4/2026-11-28_next_multicamera_KO.md) | decision | superseded | Git 등록 · 시각 미확인 |
| 2026-12-02 | [Studio의 세 카메라 추적과 두 카메라 복구](research/v0.4/2026-12-02_studio_two_view_fallback_KO.md) | research | final | Git 등록 · 시각 미확인 |

### v0.5 · Temporal Robustness & Asynchronous Fusion

복합 회전과 일시 가림에서 자세 손실을 진단하고, 비동기 단안 자세 융합을 조건부 단기 보조로 채택했다.

[12개 녹화 비교 · `723f866`](https://github.com/miro-han/quadpose/tree/723f866e18fff4e19c40113ad83acb1e1fcc3396) · [Studio 보조 융합 통합 · `87ece7e`](https://github.com/miro-han/quadpose/tree/87ece7e920bfc7d15481c384f9fc9cb4eaf81c85) · [표면점 오차 전파 · `a3df991`](https://github.com/miro-han/quadpose/tree/a3df991dc27b9e29c0bbd57eff6938bb2d84263e)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-12-03 | [Studio에서 손으로 상자를 돌릴 때의 추적 복구](research/v0.5/2026-12-03_studio_rotation_recovery_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [카메라별 비동기 자세 추정 실험](research/v0.5/2026-12-03_studio_async_pose_fusion_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [비동기 자세 퓨전 채택 판단](research/v0.5/2026-12-03_studio_async_fusion_decision_KO.md) | decision | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [Studio 보조 융합 통합과 실카메라 검증](research/v0.5/2026-12-03_studio_live_pose_assist_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [복합 회전에서 자세 추정이 끊긴 원인](research/v0.5/2026-12-03_studio_compound_rotation_diagnosis_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [복합 회전에서 3D 표면점 오차가 전파되는 경로](research/v0.5/2026-12-03_studio_feature_point_propagation_KO.md) | research | final | Git 등록 · 시각 미확인 |

### v0.6 · General Rigid-body & CAD Tracking

실촬영의 3D 모서리 지도와 영상 형상을 검증하고, 계단형 시편의 STEP 솔리드 추적과 Track B 재획득을 비교했다.

[STEP 솔리드 추적 · `a060ed2`](https://github.com/miro-han/quadpose/tree/a060ed2c6d30d98880e69e5ac94f03a7022b0bb5) · [Track B 결합 평가 · `77f4447`](https://github.com/miro-han/quadpose/tree/77f4447c98adbf7fbd20cb664cff3738d69c79bf)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-12-03 | [치수 없이 정지 시편의 3D 모서리 복원](research/v0.6/2026-12-03_studio_static_line_map_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [영상 자동 형상 복원과 상대 쿼터니언](research/v0.6/2026-12-03_studio_vision_shape_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [정지 형상 오차와 회전 중 형상 갱신 실험](research/v0.6/2026-12-03_studio_motion_shape_audit_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [계단형 물체의 STEP 기반 자세 추적](research/v0.6/2026-12-03_studio_cad_tracking_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [Track B 물리 특징점 검출과 다중 시점 대응 실험](research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) | experiment | final | Git 등록 · 시각 미확인 |

### v0.7 · Hardware-aware Motion Capture

프레임 시차와 서브픽셀 관측을 반영한 온라인 추정 및 오프라인 SE(3) 복원을 구현하고, 저장된 독립 실물 녹화로 검증했다.

[독립 녹화 검증과 오프라인 복원 · `fd8e731`](https://github.com/miro-han/quadpose/tree/fd8e7314ce756d2521a9ce67ce72c0ecd31dbf86)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-12-04 | [하드웨어 인지형 다중 시점 모션 캡처 연구](research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md) | research | final | Git 등록 · 시각 미확인 |

### v0.8 · Partial Observation Fusion

제외된 제3시점의 부분 모서리 융합 세 가지를 비교했다. 변형은 Studio에서 실험용으로 제공하고 Hardware-aware Online을 기본으로 유지했다.

[실험 자료와 채택 결정 · `efb40dc`](https://github.com/miro-han/quadpose/tree/efb40dc4a23ade9adb154ad14baccb7890ce9ebb)

| 기준일 | 보고서 및 재현 절차 | 유형 | 상태 | 작성 시각 근거 |
|---|---|---|---|---|
| 2026-12-04 | [연구 진행 체크포인트 — 실패 시점 부분 픽셀 융합 및 Studio 알고리즘 전환기](research/v0.8/2026-12-04_1804_partial_observation_checkpoint_KO.md) | checkpoint | superseded | 문서 18:04 |
| 2026-12-04 | [QuadPose 제3시점 부분 관측 융합 연구](research/v0.8/2026-12-04_partial_observation_fusion_KO.md) | research | final | Git 등록 · 시각 미확인 |

## 제품화와 개발 마일스톤

| 버전 | 마일스톤 | 상태와 재현 근거 |
|---|---|---|
| v0.9 | Productization & Refactoring | Studio 통합, 배포 및 구조 정리 |
| v0.9.0 | [Studio Consolidation](development/v0.9/2026-12-04_v0.9.0_studio_consolidation_KO.md) | 구현 · [Studio 통합 · `6dd9155`](https://github.com/miro-han/quadpose/tree/6dd9155813fe82b4975e237c3b694c2686343f55) |
| v0.9.1 | [Studio Polish](development/v0.9/2026-12-04_v0.9.1_studio_polish_KO.md) | 구현 · 로컬 구현 기준 `f061632977a8d1914c633d106f6ee1440c6fb49e` |
| v0.9.2 | [Tracking Core Consolidation](development/v0.9/2026-12-05_v0.9.2_tracking_core_KO.md) | 구현 · 3카메라 Studio |
| v0.9.3 | [Native Performance Optimization](development/v0.9/2026-12-05_v0.9.3_native_performance_KO.md) | 현재 작업 버전 · 네이티브 모서리 커널 |
| v0.9.4 | Camera Throughput Optimization | 계획 |
| v0.9.5 | Data & Geometry Contracts | 계획 |
| v0.9.6 | Backend Modularization | 계획 |
| v1.0 | First Stable Release | 계획 |
