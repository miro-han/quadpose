# QuadPose Studio 분석과 연구 재현

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:34:08+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `1f8d65d4abe5f528d4320c46fdf8aa24a52e1357`
- **first_committed_at** · 2026-11-26T12:52:58+09:00

## 설치와 촬영

설치, 카메라 연결과 녹화 절차는 [QuadPose README](../../README.md)에 있다. 장치와 해상도를 바꾼 경우 [보정 기준](04_CAMERA_GEOMETRY.md)을 적용한다.

## 회전 분석과 데이터 형식

CAM 01 FRD는 X 전방, Y 오른쪽, Z 아래인 오른손 좌표계다. OpenCV 카메라의 오른쪽·아래·전방 성분은 FRD에서 Y·Z·X다. 각 알고리즘의 전체 자세 시계열을 먼저 분석하고 재생 시에는 해당 행을 조회한다. 3D 자세는 원본 Quaternion 또는 이전 형식에서 복원한 회전행렬로 계산한다.

- **누적 축별 회전량**은 연속 자세를 FRD로 바꾼 뒤 ΔRₖ = RₖRₖ₋₁ᵀ의 주 회전벡터 δθₖ = Log(ΔRₖ)∨를 계산해 구간 내에서 합산한다. 단위는 도다. 같은 축별 합을 갖는 서로 다른 회전 순서가 서로 다른 최종 자세를 만들 수 있다.
- **연속 Euler 각**은 첫 유효 자세 R₀를 기준으로 RₖR₀ᵀ를 고정축 X → Y → Z 순서로 분해한다. 행렬 곱은 Rz(yaw) Ry(pitch) Rx(roll)이며, 이동축 표현으로는 역순 Z → Y → X와 동등하다. 이전 Euler 값과 프레임 간 회전 증분으로 사용 가능한 branch를 고르고 ±360°를 풀어 연속 표시한다. 정확한 ±90° 특이점에서는 Roll과 Yaw의 조합만 결정된다. 직전 Yaw를 유지해 정확한 조합을 계산하며, 해당 샘플에 특이점을 표시한다.
- **상대 회전각**은 ∥Log(RₖR₀ᵀ)∨∥로, 0–180° 범위의 최단 회전각이다. **Quaternion**은 같은 상대 자세의 부호 연속 Hamilton w/x/y/z다.
- **구간 총 회전 이동량**은 Σ∥δθᵢ∥다. 완료 회전수는 라이브 화면에서 별도의 연속 축 검증을 통과한 회전에 한해 집계한다.

유효하지 않은 자세, 위치 전용 측정, 영상 지지 없는 오프라인 보간, 650 ms를 넘거나 증가하지 않는 타임스탬프, 40°를 넘는 증분에서 회전 이력을 끊는다. 정확히 180°인 증분은 방향이 모호하므로 누적에서 제외한다. 대칭 전환이 큰 자세 점프로 나타나면 같은 규칙을 적용한다. 기록에 대칭 후보나 관측 근거가 남아 있지 않으면 작은 대칭 오답을 사후 식별할 수 없다. 공백 이후 축별 누적과 이동량은 0°에서 시작하고 Euler winding은 새로 선택한다. 상대 최단각과 Quaternion의 촬영 기준은 그대로다. 고급 모드에서는 오프라인 보간으로 저장된 Quaternion을 미측정으로 표시한다.

촬영 시계를 맞추기 위한 빈 CAM 01 프레임에는 회전값을 채우지 않는다. 이 프레임 자체를 자세 추정 실패로 간주하지 않으며, 앞뒤 실측 자세의 시차와 증분이 연속 기준을 충족할 때만 증분을 합산한다.

기존 `motion_pose.csv`의 필드와 단위는 유지한다. `motion_frd.csv`는 기존 열 뒤에 축별 누적, 연속 Euler, 상대 회전각과 총 회전 이동량을 추가한다. `rotation_segment`는 유효 구간 번호, `euler_singular`는 특이점 여부다. `rotation_break_code`는 0 일반, 1 미측정 이후 재시작, 2 시각 단절, 3 큰 증분을 뜻한다. 분석할 수 없는 행은 NaN이다. PNG와 MP4는 기본 축별 누적과 구간 경계를 그린다.

## 분할과 오프라인 분석

1. 저장소 README의 SAM 설치 절차를 따른다. 구간 추적을 실행하거나 취소할 수 있고, 결과 폴더의 `session.json`에서 상태를 확인한다. [검증된 CUDA 환경](../research/v0.1/2026-11-25_environment_report_KO.md)
2. **오프라인 분석·검증**에서 분석 단계를 실행하고 결과를 확인한다. 연구 CLI로 마스크와 LSD 산출물을 처리할 때는 원본 프레임 번호, 카메라 ID, 픽셀 좌표계와 보정 정보를 확인한다. [실영상 어댑터 예제](../research/v0.2/2026-11-26_recorded_frame_observations_KO.md)
3. **자세 benchmark**는 고정 합성 데이터로 특징 대응과 기하 기반 추정 정책을 비교한다. Studio는 `evaluation.resource_limits`로 `evaluation.pose_benchmark.benchmark`를 실행한다. Hardware-aware Online, AsyncPose 및 실물 카메라 처리율은 별도 평가 대상이다. [고정 설정](../../evaluation/pose_benchmark/benchmark_config.json) · [벤치마크 설계](../research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md)

기존 4슬롯 연구의 세계 좌표 궤적과 카메라 구성 비교 명령은 [v0.9.1 스냅샷](https://github.com/miro-han/quadpose/tree/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb)에서 실행한다. [오프라인 3D 재생](../research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md) · [카메라 구성 비교](../research/v0.4/2026-11-28_next_multicamera_KO.md)

카메라 없이 AVI·타임스탬프 저장을 검사하거나 저장된 직육면체 촬영을 재현하려면 루트에서 실행한다.

```powershell
.\.venv\Scripts\python.exe -m capture.verify_recorder
.\.venv\Scripts\python.exe -B -m tools.evaluate_hardware_aware recordings/20261203_153653_de0375
.\.venv\Scripts\python.exe -B -m tools.reconstruct_offline_mocap recordings/20261203_153653_de0375 --output outputs/offline_mocap/153653_offline.csv
```
