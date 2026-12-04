# QuadPose 문서 목차

- **Created** · 2026-12-04T20:34:08+09:00
- **Updated** · 2026-12-04T20:34:08+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `6dd9155813fe82b4975e237c3b694c2686343f55`

설치, 연결, 보정과 녹화 절차는 [QuadPose README](../README.md)에서 시작한다. 기술 및 연구 문서의 시각은 Asia/Seoul(UTC+09:00) 기준이다.

표의 기준일은 문서에 기록된 일자 또는 Git 최초 등록일이다. 작성 시각을 확인한 체크포인트에만 파일명에 HHMM을 붙였다. 최초 등록 시각은 문서의 `first_committed_at`에 별도로 표시한다. 표의 ‘시각 미확인’ 행은 최초 작성 시각을 확인하지 못한 문서다.

## 사용 및 기술 가이드

### 시스템 아키텍처

[시스템 구조](guide/03_SYSTEM_ARCHITECTURE.md) · [카메라 기하](guide/04_CAMERA_GEOMETRY.md) · [측정 데이터와 회전 규약](guide/13_IMPLEMENTATION_GUIDE.md#회전-분석과-데이터-형식)

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-28 | [기존 4슬롯 다중 카메라 오프라인 재생](MULTIVIEW_TRACKING_KO.md) | guide | active | Git 등록 · 시각 미확인 |
| 2026-11-25 | [문헌과 구현 출처](REFERENCES.md) | guide | active | 문서 · 시각 미확인 |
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
| 2026-11-26 | [Phase IV 고정 벤치마크 설계와 재현](../evaluation/pose_benchmark/BENCHMARK_PROTOCOL.md) | guide | active | Git 등록 · 시각 미확인 |

## 연구 발전 과정

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-26 | [대응과 자세 추정 후보 비교](2026-11-26_algorithm_comparison_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [서로 다른 시점의 관측을 같은 상자에 연결하는 방법](2026-11-26_feature_fusion_research_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [초기 다중 시점 자세 추정 연구 노트](2026-11-26_research_notes_KO.md) | research | archived | Git 등록 · 시각 미확인 |
| 2026-12-02 | [Studio의 세 카메라 추적과 두 카메라 복구](2026-12-02_studio_two_view_fallback_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [Studio에서 손으로 상자를 돌릴 때의 추적 복구](2026-12-03_studio_rotation_recovery_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [카메라별 비동기 자세 추정 실험](2026-12-03_studio_async_pose_fusion_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [복합 회전에서 3D 표면점 오차가 전파되는 경로](2026-12-03_studio_feature_point_propagation_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [치수 없이 정지 시편의 3D 모서리 복원](2026-12-03_studio_static_line_map_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [영상 자동 형상 복원과 상대 쿼터니언](2026-12-03_studio_vision_shape_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [계단형 물체의 STEP 기반 자세 추적](2026-12-03_studio_cad_tracking_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-04 | [하드웨어 인지형 다중 시점 모션 캡처 연구](2026-12-04_hardware_aware_mocap_research_KO.md) | research | final | Git 등록 · 시각 미확인 |
| 2026-12-04 | [QuadPose 제3시점 부분 관측 융합 연구](2026-12-04_partial_observation_fusion_KO.md) | research | final | Git 등록 · 시각 미확인 |

## 실험 및 검증 결과

실제 카메라 확인은 Studio 보조 융합 통합 및 현장 검증 기록을 참고한다. 하드웨어 인지와 부분 융합 보고서는 저장된 실물 녹화 재생과 합성 GT를 구분한다.

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-25 | [SAM 2.1 실행 환경과 벤치마크](2026-11-25_environment_report_KO.md) | experiment | archived | 문서 · 시각 미확인 |
| 2026-11-26 | [Phase II 다중 시점 융합 실험과 재현 절차](archive/2026-11-26_phase2_results_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase III 카메라 배치 비교와 현장 후보](../evaluation/2026-11-26_camera_layout_comparison_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase I 투영·융합 독립 검증](../evaluation/audit/2026-11-26_phase1_independent_audit_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [자세 적합 후 물리 모서리 ID 검증](../evaluation/edge_identity/2026-11-26_physical_edge_identity_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase III 대각 마운트 기하 비교](../evaluation/layout_geometry/2026-11-26_diagonal_camera_geometry_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [대각 카메라 배치와 블라인드 자세 추정](../evaluation/layout_pose/2026-11-26_diagonal_camera_pose_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [SAM 2.1 처리 시간과 LK 추적 비교](../evaluation/profiling/2026-11-26_sam_lk_profiling_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 합성 융합 백엔드 CPU 시간](../evaluation/timing/2026-11-26_fusion_backend_timing_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Radeon 680M OpenCL 성능과 관측 처리 실험](../experiments/amd/opencl/2026-11-26_radeon_opencl_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [합성 다중 시점 직육면체 추적 실험](../experiments/fusion/2026-11-26_synthetic_multiview_fusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [대각 카메라 배치와 손 가림 실험](../experiments/mount_occlusion/2026-11-26_mount_occlusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [실제 프레임의 기하 관측과 대응 실험](../perception/observations/2026-11-26_recorded_frame_observations_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 합성 다중 시점 융합 벤치마크](../pose/2026-11-26_phase2_synthetic_fusion_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [Phase II 카메라 보정과 시각 정렬 재현](../rig/2026-11-26_phase2_calibration_and_sync_KO.md) | experiment | archived | Git 등록 · 시각 미확인 |
| 2026-12-03 | [Studio 보조 융합 통합과 실카메라 검증](2026-12-03_studio_live_pose_assist_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [복합 회전에서 자세 추정이 끊긴 원인](2026-12-03_studio_compound_rotation_diagnosis_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [정지 형상 오차와 회전 중 형상 갱신 실험](2026-12-03_studio_motion_shape_audit_KO.md) | experiment | final | Git 등록 · 시각 미확인 |
| 2026-12-03 | [Track B 물리 특징점 검출과 다중 시점 대응 실험](2026-12-03_track_b_keypoint_correspondence_KO.md) | experiment | final | Git 등록 · 시각 미확인 |

## 개발 의사결정

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-24 | [카메라 보정 기반 강체 추적 설계 기록](2026-11-24_calibrated_tracking_plan_KO.md) | decision | superseded | 문서 · 시각 미확인 |
| 2026-11-26 | [네 시점 강체 추적의 통합 제안](2026-11-26_proposed_architecture_KO.md) | decision | superseded | Git 등록 · 시각 미확인 |
| 2026-11-28 | [다중 카메라 실험과 실시간 강체 추적 개발 순서](2026-11-28_next_multicamera_KO.md) | decision | superseded | Git 등록 · 시각 미확인 |
| 2026-12-03 | [비동기 자세 퓨전 채택 판단](2026-12-03_studio_async_fusion_decision_KO.md) | decision | final | Git 등록 · 시각 미확인 |
| 2026-12-04 | [연구 진행 체크포인트 — 실패 시점 부분 픽셀 융합 및 Studio 알고리즘 전환기](2026-12-04_1804_partial_observation_checkpoint_KO.md) | checkpoint | superseded | 문서 18:04 |

## 인계와 기록

| 기준일 | 문서 | 유형 | 상태 | 시각 근거 |
|---|---|---|---|---|
| 2026-11-24 | [초기 인계 파일 구성과 변경 이력](2026-11-24_file_organization_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-24 | [초기 다중 카메라 연구 진행 요약](2026-11-24_notion_summary_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-24 | [초기 프로젝트 상태와 작업 인계](2026-11-24_project_context_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-25 | [초기 QuadPose 코드베이스 감사](2026-11-25_codebase_audit_KO.md) | history | archived | 문서 · 시각 미확인 |
| 2026-11-26 | [초기 전체 인계 패키지의 구성과 검증](2026-11-26_full_package_start_here_KO.md) | history | archived | Git 등록 · 시각 미확인 |
| 2026-11-26 | [QuadPose 개발 이력과 결정 근거](guide/14_DEVELOPMENT_HISTORY.md) | history | archived | Git 등록 · 시각 미확인 |

인계 시점의 [원본 바이트 보존 사본](../evaluation/pose_benchmark/provenance/baseline_root_document.md)과 인계 패키지의 보존 매니페스트는 [Phase IV 보존 검증](../evaluation/pose_benchmark/BENCHMARK_PROTOCOL.md#인수-시점의-보존-검증-기록)에 사용된다.
