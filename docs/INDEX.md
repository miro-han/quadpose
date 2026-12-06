# QuadPose 문서 목차

설치, 카메라 연결, 보정, 녹화 및 전체 개요는 [README](../README.md)에서 시작한다. 버전별 구현 변경 이력은 [CHANGELOG](../CHANGELOG.md)에, 전체 참고문헌은 [통합 참고문헌](guide/REFERENCES.md)에 정리했다.

`v0.1`–`v0.8`은 프로젝트 진행 과정을 마일스톤별로 분류한 연구 기록이며, `v0.9.x`는 제품화 및 코드 통합 기록이다. 초기 문서의 `Phase I–IV` 표기는 당시 실험 단계 구분을 그대로 유지했다.

---

## 1. 기술 가이드 (`docs/guide/`)

처음 이 프로젝트를 접하는 사람 입장에서 시스템의 원리와 구현을 이해할 수 있도록 주제별로 정리한 문서다.

| 문서 | 다루는 내용 |
|---|---|
| [01. 프로젝트 개요](guide/01_PROJECT_OVERVIEW.md) | 연구 동기, 문제 정의, 현재 운용 범위 |
| [03. 시스템 구조](guide/03_SYSTEM_ARCHITECTURE.md) | 3-카메라 실시간 추적·녹화·오프라인 분석 전체 흐름 |
| [04. 카메라 기하와 보정](guide/04_CAMERA_GEOMETRY.md) | 좌표계, 렌즈 왜곡 투영, Epipolar geometry, 시간 동기화 |
| [05. 영상 처리와 관측 추출](guide/05_IMAGE_PROCESSING.md) | Canny, LSD, SAM 2.1 마스크, 서브픽셀 에지 관측 |
| [06. 특징점과 모서리 대응](guide/06_FEATURE_CORRESPONDENCE.md) | 물리 모서리 ID, 선분 잔차, Hungarian 할당, 대칭성 |
| [07. 6DoF 자세 추정](guide/07_POSE_ESTIMATION.md) | $SE(3)$ 증분, Jacobian 유도, Huber IRLS 최적화 |
| [08. 다중 시점 융합과 검증](guide/08_MULTI_VIEW_FUSION.md) | 교차 시점 검증, 2-뷰 fallback, 단기 보조 융합 |
| [09. 카메라 배치와 시야](guide/09_CAMERA_LAYOUT.md) | 4-카메라 대각 배치 연구와 3-카메라 실물 배치 |
| [10. 실험 지표와 결과 해석](guide/10_EXPERIMENTAL_RESULTS.md) | 합성 GT 벤치마크, 실물 녹화 재처리, 지표 정의 |
| [11. 실시간 처리율과 지연](guide/11_REALTIME_PERFORMANCE.md) | 수신 FPS·게시율·지연 구분 및 병목 계측 |
| [12. 실패 사례와 한계](guide/12_LIMITATIONS.md) | 가림, 대칭, 보정 편향, 비동기 시차 등 확인된 한계 |
| [13. 구현·분석·재현 가이드](guide/13_IMPLEMENTATION_GUIDE.md) | Studio 사용법, 회전 표현·CSV 규약, CLI 재현 명령 |
| [15. 실물 검증 절차](guide/15_PHYSICAL_VALIDATION.md) | 현장 보정, 치수·회전·가림 검증 체크리스트 |
| [용어집](guide/GLOSSARY.md) | 기하·추정·시스템 주요 용어 정의 |
| [통합 참고문헌](guide/REFERENCES.md) | 라이브러리, 연구 문헌, 미채택 대안, 이론 원전 |

---

## 2. 연구 마일스톤 (`docs/research/`)

### v0.1 · Initial Perception (초기 관측 파이프라인)
카메라 녹화, SAM 2.1 분할, Canny·LSD 선분 후보 추출을 검증했다. ([스냅샷 `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357))

- [초기 프로젝트 상태와 작업 인계](research/v0.1/2026-11-24_project_context_KO.md)
- [초기 다중 카메라 연구 진행 요약](research/v0.1/2026-11-24_notion_summary_KO.md)
- [초기 인계 파일 구성과 변경 이력](research/v0.1/2026-11-24_file_organization_KO.md)
- [초기 QuadPose 코드베이스 감사](research/v0.1/2026-11-25_codebase_audit_KO.md)
- [SAM 2.1 실행 환경과 벤치마크](research/v0.1/2026-11-25_environment_report_KO.md)
- [Canny와 LSD 선분 비교 실험](research/v0.1/2026-11-26_canny_lsd_comparison_KO.md)
- [초기 전체 인계 패키지의 구성과 검증](research/v0.1/2026-11-26_full_package_start_here_KO.md)

### v0.2 · Model-based Multi-view Geometry (모델 기반 다중 시점 기하)
알려진 직육면체의 코너·모서리를 다중 시점에 투영해 공동 $SE(3)$ 자세를 최적화하고, 4시점 전체 적합과 3-of-4 가설 선택을 합성 데이터에서 비교했다. ([스냅샷 `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357))

- [카메라 보정 기반 강체 추적 설계 기록](research/v0.2/2026-11-24_calibrated_tracking_plan_KO.md)
- [대응과 자세 추정 후보 비교](research/v0.2/2026-11-26_algorithm_comparison_KO.md)
- [서로 다른 시점의 관측을 같은 상자에 연결하는 방법](research/v0.2/2026-11-26_feature_fusion_research_KO.md)
- [네 시점 강체 추적의 통합 제안](research/v0.2/2026-11-26_proposed_architecture_KO.md)
- [Phase I 투영·융합 독립 검증](research/v0.2/2026-11-26_phase1_independent_audit_KO.md)
- [Phase II 카메라 보정과 시각 정렬 재현](research/v0.2/2026-11-26_phase2_calibration_and_sync_KO.md)
- [Phase II 다중 시점 융합 실험과 재현 절차](research/v0.2/2026-11-26_phase2_results_KO.md)
- [Phase II 합성 다중 시점 융합 벤치마크](research/v0.2/2026-11-26_phase2_synthetic_fusion_KO.md)
- [Phase II 합성 융합 백엔드 CPU 시간](research/v0.2/2026-11-26_fusion_backend_timing_KO.md)
- [실제 프레임의 기하 관측과 대응 실험](research/v0.2/2026-11-26_recorded_frame_observations_KO.md)
- [SAM 2.1 처리 시간과 LK 추적 비교](research/v0.2/2026-11-26_sam_lk_profiling_KO.md)
- [합성 다중 시점 직육면체 추적 실험](research/v0.2/2026-11-26_synthetic_multiview_fusion_KO.md)
- [신뢰도 학습용 계약](research/v0.2/2026-11-26_neural_reliability_contracts_KO.md)
- [초기 다중 시점 자세 추정 연구 노트](research/v0.2/2026-11-26_research_notes_KO.md)
- [문헌과 구현 출처 (v0.2 기록)](research/v0.2/2026-11-25_geometry_references_KO.md)

### v0.3 · Robust Geometric Estimation (강건 대응 및 교차 시점 검증)
대각 마운트 배치, 물리 모서리 ID 후검사, 제외 시점 검증, 반복 할당과 재획득을 고정 벤치마크에서 평가했다. ([Phase III–IV 스냅샷 `1f8d65d`](https://github.com/miro-han/quadpose/tree/1f8d65d4abe5f528d4320c46fdf8aa24a52e1357) · [가이드 문체 기준 `0c514ee`](https://github.com/miro-han/quadpose/tree/0c514ee1c26b0165de798f3789ebf46be608b556))

- [Phase III 카메라 배치 비교와 현장 후보](research/v0.3/2026-11-26_camera_layout_comparison_KO.md)
- [Phase III 대각 마운트 기하 비교](research/v0.3/2026-11-26_diagonal_camera_geometry_KO.md)
- [대각 카메라 배치와 블라인드 자세 추정](research/v0.3/2026-11-26_diagonal_camera_pose_KO.md)
- [네 번째 카메라 설치와 보정 가능성](research/v0.3/2026-11-26_diagonal_mount_validation_KO.md)
- [대각 카메라 배치와 손 가림 실험](research/v0.3/2026-11-26_mount_occlusion_KO.md)
- [자세 적합 후 물리 모서리 ID 검증](research/v0.3/2026-11-26_physical_edge_identity_KO.md)
- [Phase IV 기하 추정기 설계](research/v0.3/2026-11-26_phase4_algorithm_design_KO.md)
- [Phase IV 고정 벤치마크 설계와 재현](research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md)
- [Phase IV 대응과 반복의 절제 실험](research/v0.3/2026-11-26_phase4_ablation_study_KO.md)
- [교차 시점 가설 평가와 추적 복구](research/v0.3/2026-11-26_phase4_hypotheses_and_recovery_KO.md)
- [Phase IV 실패 분석](research/v0.3/2026-11-26_phase4_failure_analysis_KO.md)
- [Phase IV 기하학 참고 자료 (v0.3 기록)](research/v0.3/2026-11-26_phase4_references_KO.md)
- [Radeon 680M OpenCL 성능과 관측 처리 실험](research/v0.3/2026-11-26_radeon_opencl_KO.md)
- [실험 장치 선택과 자원 격리 기록](research/v0.3/2026-11-26_resource_isolation_KO.md)
- [초기 기준 문서 (provenance)](research/v0.3/provenance/baseline_root_document.md)

### v0.4 · Physical Multi-camera Motion Capture (실물 다중 카메라 추적)
4슬롯 오프라인 재생과 실물 체커보드 보정을 연결하고, 실시간 추적을 세 카메라 및 검증된 두 시점 fallback으로 확장했다.

- [QuadPose 초기 개발 이력과 결정 근거](research/v0.4/2026-11-26_early_development_history_KO.md)
- [기존 4슬롯 다중 카메라 오프라인 재생](research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md)
- [다중 카메라 실험과 실시간 강체 추적 개발 순서](research/v0.4/2026-11-28_next_multicamera_KO.md)
- [Studio의 세 카메라 추적과 두 카메라 복구](research/v0.4/2026-12-02_studio_two_view_fallback_KO.md)

### v0.5 · Temporal Robustness & Asynchronous Fusion (복합 회전 복구와 비동기 보조)
복합 회전과 일시 가림에서 회전이 끊기는 원인을 진단하고, 선분 검출·초기화·대안 기법을 비교한 뒤 비동기 단안 자세 융합을 조건부 단기 보조로 채택했다.

- [Studio에서 손으로 상자를 돌릴 때의 추적 복구](research/v0.5/2026-12-03_studio_rotation_recovery_KO.md)
- [카메라별 비동기 자세 추정 실험](research/v0.5/2026-12-03_studio_async_pose_fusion_KO.md)
- [비동기 자세 퓨전 채택 판단](research/v0.5/2026-12-03_studio_async_fusion_decision_KO.md)
- [Studio 보조 융합 통합과 실카메라 검증](research/v0.5/2026-12-03_studio_live_pose_assist_KO.md)
- [복합 회전에서 자세 추정이 끊긴 원인](research/v0.5/2026-12-03_studio_compound_rotation_diagnosis_KO.md)
- [복합 회전에서 3D 표면점 오차가 전파되는 경로](research/v0.5/2026-12-03_studio_feature_point_propagation_KO.md)

### v0.6 · General Rigid-body & CAD Tracking (일반 강체 및 CAD 추적)
미지 형상의 3D 모서리·Visual Hull 복원 한계를 감사하고, 계단형 시편의 STEP 솔리드 추적과 ResNet-18 물리 꼭짓점 재획득(Track B)을 구현·검증했다.

- [치수 없이 정지 시편의 3D 모서리 복원](research/v0.6/2026-12-03_studio_static_line_map_KO.md)
- [영상 자동 형상 복원과 상대 쿼터니언](research/v0.6/2026-12-03_studio_vision_shape_KO.md)
- [정지 형상 오차와 회전 중 형상 갱신 실험](research/v0.6/2026-12-03_studio_motion_shape_audit_KO.md)
- [계단형 물체의 STEP 기반 자세 추적](research/v0.6/2026-12-03_studio_cad_tracking_KO.md)
- [Track B 물리 특징점 검출과 다중 시점 대응 실험](research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md)

### v0.7 · Hardware-aware Motion Capture (시차 보정과 오프라인 복원)
비동기 카메라 시차와 서브픽셀 관측을 반영한 온라인 추정기 및 전후 영상 재검증 기반 오프라인 $SE(3)$ 복원기를 구현·검증했다.

- [하드웨어 인지형 다중 시점 모션 캡처 연구](research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md)

### v0.8 · Partial Observation Fusion (제외 시점 부분 관측 융합)
제외된 제3시점의 부분 모서리를 추가하는 세 방법(Proximity, Geometric, Photometric)을 합성 GT와 실물 녹화에서 평가하고 기본 적용 기각 결정을 내렸다.

- [QuadPose 제3시점 부분 관측 융합 연구](research/v0.8/2026-12-04_partial_observation_fusion_KO.md)
- [부분 관측 융합 중간 체크포인트 (v0.8 과정 기록)](research/v0.8/2026-12-04_1804_partial_observation_checkpoint_KO.md)

---

## 3. 개발 및 제품화 기록 (`docs/development/`)

| 버전 | 마일스톤 | 내용 |
|---|---|---|
| v0.9.0 | [Studio Consolidation](development/v0.9/2026-12-04_v0.9.0_studio_consolidation_KO.md) | Studio 단일 GUI 통합 및 설치기 정비 |
| v0.9.1 | [Studio Polish](development/v0.9/2026-12-04_v0.9.1_studio_polish_KO.md) | 회전 표현 4종, Pretendard 내장, 문서 정리 |
| v0.9.2 | [Tracking Core Consolidation](development/v0.9/2026-12-05_v0.9.2_tracking_core_KO.md) | `rig/async_pose/` 승격, `tracking_core` 공통화, 패키지 정리 |
| v0.9.3+ | Camera Throughput Optimization | 계획 (실시간 수신율·지연 프로파일링 및 네이티브 최적화) |
