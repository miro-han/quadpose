# 03. 시스템 구조와 측정 흐름

QuadPose는 실시간 추적·녹화·촬영 후 분석을 하나의 웹 UI로 통합한 **QuadPose Studio**와, 오프라인 연구·벤치마크를 위한 **독립 기하 파이프라인**으로 구성된다.

---

## 1. 현재 운영 구조 (QuadPose Studio · 3-카메라)

Studio 백엔드([studio/server.py](../../studio/server.py))는 JSON-RPC와 MJPEG 스트림으로 프론트엔드와 통신한다. 실시간 측정과 저장된 녹화의 재분석은 동일한 인과적 프레임 선택 및 후보 검증 코어([rig/tracking_core.py](../../rig/tracking_core.py))를 공유한다.

```mermaid
flowchart LR
  A["USB RGB 3대<br/>(camera_core.py)"] --> B["프레임 묶음 선택<br/>(live_board.py)"]
  A --> R["원본 AVI + 수신 시각 CSV<br/>(motion_take.py)"]
  B --> C{"시편별 추적기<br/>(studio/stereo.py)"}
  C --> D["직육면체<br/>(frame_motion.py)"]
  C --> E["CAD + Track B<br/>(cad_motion.py / cad_keypoint_assist.py)"]
  C --> F["Vision<br/>(vision_motion.py)"]
  D --> G["자세 게시 · FRD 회전 분석<br/>(rotation_history.py)"]
  E --> G
  F --> G
  R --> H["촬영 결과 재분석 / 오프라인 복원<br/>(algorithm_variants.py / offline_mocap.py)"]
  G --> I["Studio UI · CSV · PNG · MP4<br/>(motion_library.py / motion_replay.py)"]
  H --> I
```

### 주요 단계별 역할

1. **카메라 수신 및 녹화** ([capture/camera_core.py](../../capture/camera_core.py), [capture/motion_take.py](../../capture/motion_take.py))
   각 카메라는 별도 스레드에서 프레임을 읽고 호스트 단조 시계(`host_monotonic_ns`)를 함께 기록한다. 녹화 시 원본 AVI와 타임스탬프 CSV를 분리 저장해 인코더 FPS와 실제 측정 시각을 섞지 않는다.
2. **인과적 프레임 선택** ([capture/live_board.py](../../capture/live_board.py))
   최근 350 ms 이내의 미소비 프레임 중 묶음 내 시차가 40 ms 이내인 조합을 고른다. 세 카메라를 우선 시도하고, 한 대가 지연되거나 가려지면 검증 가능한 두 카메라 쌍으로 fallback한다.
3. **시편별 6DoF 추정** ([studio/stereo.py](../../studio/stereo.py))
   - **직육면체**: 모서리 법선 에지 적합, 비동기 속도 보정, KLT 표면점 기반 대칭 유지, 선택형 단기 보조 융합([rig/async_pose/](../../rig/async_pose/)).
   - **CAD**: STEP 삼각형 메시 경계 적합 + 추적 실패 시 ResNet-18 물리 꼭짓점 PnP 재획득([rig/cad_keypoint_assist.py](../../rig/cad_keypoint_assist.py)).
   - **Vision**: 초기 3-시점 전경 마스크의 Visual Hull을 고정한 뒤 32방향 실루엣 지지함수로 추적([rig/vision_motion.py](../../rig/vision_motion.py)).
4. **촬영 결과 분석 및 출력** ([studio/motion_library.py](../../studio/motion_library.py), [rig/rotation_history.py](../../rig/rotation_history.py), [tools/motion_replay.py](../../tools/motion_replay.py))
   실시간과 촬영 결과 모두 CAM 01 FRD 좌표계에서 동일한 회전 시계열 계산을 사용한다. 원본 자세 CSV는 보존하고, 재계산한 알고리즘 변형은 `outputs/studio/variants/`에 별도 저장한다.

---

## 2. 오프라인 연구 경로 (4-카메라 합성·어댑터 파이프라인)

초기 연구 단계(`v0.1`–`v0.3`)에서는 가림과 오대응의 영향을 통제하기 위해 4-카메라 오프라인 파이프라인을 구축했다. 현재는 Studio의 **고급 도구 → 오프라인 분석·검증**과 회귀 벤치마크에서 사용한다.

```mermaid
flowchart LR
  A["4개 RGB AVI + 수신 시각 CSV"] --> B["점멸 오프셋 및 동기 그룹<br/>(rig/synchronize.py)"]
  A --> C["카메라별 SAM 2.1 마스크 · LSD 선분<br/>(perception/)"]
  K["Intrinsic · Extrinsic 보정<br/>(rig/calibrate.py)"] --> D["Undistorted-K 픽셀 관측<br/>(observations/adapter.py)"]
  C --> D
  D --> F["가시 모델 특징과 할당"]
  B --> F
  M["실측 상자 + 이전 자세"] --> F
  F --> H["4시점 또는 3-of-4 가설 적합<br/>(pose/fusion.py, hypotheses.py)"]
  H --> J["잔차 · 모서리 ID · 관측 가능성 검증"]
  J --> R["재할당 및 재적합<br/>(pose/refinement.py)"]
  R --> J
  J --> V["유효 자세 또는 보류 상태"]
```

한 시점의 관측 계약에는 카메라 ID, 원본 프레임 번호, 픽셀 좌표계(원본 왜곡 vs undistorted-K), 보정 버전, 시각 정보가 함께 포함된다. 합성 벤치마크에서는 추정기에 픽셀 관측과 보정 정보만 전달하고, 정답 자세와 물리 ID는 평가 모듈로 분리해 정보 누수를 막는다. [Phase I 입력 분리 감사](../research/v0.2/2026-11-26_phase1_independent_audit_KO.md) · [Phase IV 벤치마크 프로토콜](../research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md)
