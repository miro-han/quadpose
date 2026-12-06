# 13. QuadPose Studio 분석과 연구 재현

설치, 카메라 연결, 보정 및 기본 녹화 절차는 [README](../../README.md)에 정리되어 있다. 이 문서는 촬영 결과의 회전 표현 규약, CSV 데이터 형식, 오프라인 분석 및 CLI 재현 명령을 다룬다.

---

## 회전 분석과 데이터 형식

Studio의 실시간 그래프와 촬영 결과 분석은 모두 **CAM 01 FRD** 좌표계(X 전방, Y 오른쪽, Z 아래인 오른손 좌표계)에서 동일한 시계열 계산([rig/rotation_history.py](../../rig/rotation_history.py))을 사용한다. OpenCV 광학 좌표계의 `(오른쪽, 아래, 전방)` 성분은 FRD에서 `(Y, Z, X)`에 대응한다.

### 4가지 회전 표현

1. **누적 축별 회전량 (기본값)**
   연속 유효 자세를 FRD로 변환한 뒤, 프레임 간 상대 회전 $\Delta R_k = R_k R_{k-1}^\top$의 주 회전벡터 $\delta\theta_k = \log(\Delta R_k)^\vee$를 구해 연속 구간 내에서 축별로 합산한다(단위: °). 비가환성 때문에 같은 축별 합을 갖더라도 회전 순서가 다르면 최종 자세가 다를 수 있다.
2. **연속 Euler 각**
   첫 유효 자세 $R_0$ 대비 상대 회전 $R_k R_0^\top$을 고정축 $X \to Y \to Z$ 순서로 분해한다($R_z(\text{yaw}) R_y(\text{pitch}) R_x(\text{roll})$, 이동축 $Z \to Y \to X$와 동등). 이전 값과 증분을 이용해 분기(branch)와 $\pm 360^\circ$ 래핑을 연속으로 푼다. $\pm 90^\circ$ 짐벌 락 특이점에서는 직전 Yaw를 유지해 Roll과 Yaw의 합/차 조합을 계산하고 `euler_singular` 플래그를 남긴다.
3. **상대 회전각 (최단각)**
   $\|\log(R_k R_0^\top)^\vee\|$로 계산한 $0\text{–}180^\circ$ 범위의 최단 회전각이다.
4. **Quaternion (고급)**
   같은 상대 자세 $R_k R_0^\top$의 부호 연속 Hamilton quaternion $(w, x, y, z)$다.

추가로 **구간 총 회전 이동량** $\sum \|\delta\theta_i\|$를 함께 제공하며, 완료 회전수(바퀴 수)는 라이브 화면에서 별도 축 검증을 통과한 연속 회전에 대해서만 집계한다([rig/turn_counter.py](../../rig/turn_counter.py)).

### 회전 이력 단절(Break) 규칙과 CSV 열 규약

다음 조건에서는 회전 누적을 끊고 새 구간을 시작한다: 유효하지 않은 자세, 위치 전용 측정, 영상 지지 없는 오프라인 보간(`interpolated_gap`), 650 ms를 초과하거나 단조 증가하지 않는 타임스탬프, $40^\circ$를 초과하는 프레임 간 증분(정확히 $180^\circ$ 증분은 방향이 모호하므로 제외). 단절 이후 축별 누적과 이동량은 $0^\circ$에서 다시 시작하며, 그래프에는 점선으로 표시된다.

- `motion_pose.csv`: 촬영 당시 원본 자세, 카메라 프레임 번호, 사용 카메라 마스크, 측정 출처(`primary`, `assist`, `position_only` 등)를 보존한다.
- `motion_frd.csv`: 원본 열 뒤에 축별 누적, 연속 Euler, 상대 회전각, 총 회전 이동량과 함께 `rotation_segment`(유효 구간 번호), `euler_singular`(특이점 여부), `rotation_break_code`(`0` 일반, `1` 미측정 후 재시작, `2` 시각 단절, `3` 큰 증분)를 추가한다. PNG와 분석 MP4는 기본 누적 표시와 구간 경계를 그린다.

---

## 분할과 오프라인 분석 · CLI 재현

1. **SAM 2.1 영상 분할**: `Setup_Project.cmd --sam`으로 선택 패키지를 설치한 뒤 Studio **고급 도구 → 녹화 영상 분할**에서 구간과 프롬프트를 지정한다. [CUDA 환경 보고서](../research/v0.1/2026-11-25_environment_report_KO.md)
2. **합성 기하 벤치마크**: Studio **고급 도구 → 오프라인 분석·검증**의 자세 benchmark는 `evaluation.resource_limits` 아래 `evaluation.pose_benchmark.benchmark`를 실행해 합성 관측 기반 대응·가설 선택 정책을 평가한다. [벤치마크 설정](../../evaluation/pose_benchmark/benchmark_config.json) · [프로토콜](../research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md)
3. **CLI 검증 및 재현 명령** (저장소 루트 PowerShell):

```powershell
# 전체 단위 테스트
.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v

# 카메라 없이 녹화기 저장·동기 무결성 검증
.\.venv\Scripts\python.exe -m capture.verify_recorder

# 저장된 직육면체 녹화의 Hardware-aware 온라인 평가 및 오프라인 SE(3) 복원
.\.venv\Scripts\python.exe -B -m tools.evaluate_hardware_aware recordings/20261203_153653_de0375
.\.venv\Scripts\python.exe -B -m tools.reconstruct_offline_mocap recordings/20261203_153653_de0375 --output outputs/offline_mocap/153653_offline.csv

# 동기화 분석 MP4 생성
.\.venv\Scripts\python.exe -m tools.motion_replay recordings/20261203_153653_de0375
```

초기 4슬롯 오프라인 재생 및 카메라 구성 비교 CLI는 [v0.9.1 스냅샷](https://github.com/miro-han/quadpose/tree/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb)에서 재현할 수 있다.
