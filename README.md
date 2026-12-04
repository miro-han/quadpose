# QuadPose — Hardware-aware Multi-view Motion Capture with Commodity RGB Cameras

QuadPose는 고가의 상용 적외선 모션캡처 장비(OptiTrack 등)를 대체하거나 보완하기 위해, 범용 저가 RGB 웹캠 환경에서 다중 시점 기하학과 시공간 추정 기법을 활용하여 강체의 3차원 위치와 자세(6DoF)를 정밀 추정하는 오픈소스 컴퓨터 비전·로보틱스 연구 프로젝트입니다.

종결 연구에서 제3시점의 부분 모서리가 주는 개선과 실패 조건을 측정했다. 하드웨어 인지 온라인 추정을 기본으로 유지하고, Studio에서 세 부분 융합 방식을 선택해 비교할 수 있다. [부분 관측 융합 최종 보고서](docs/PARTIAL_OBSERVATION_FUSION_KO.md)

[프로젝트 개요](docs/guide/01_PROJECT_OVERVIEW.md) · [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md) · [하드웨어 인지형 모캡 연구 보고서](docs/HARDWARE_AWARE_MOCAP_RESEARCH_KO.md)

---

## 1. 연구 동기 및 방향성 재정립 (Research Mission & Evolution)

- **출발점**: OptiTrack 등 고가 상용 적외선 모션캡처 장비를 범용 저가 RGB 웹캠 환경에서 모사할 수 있는지에 대한 가능성 탐색.
- **전환 배경**: 다중 시점 기하, 강체 형상 정합, 표면 특징점 추적, 가림 검증 및 회전 연속성 연구를 심화하면서 저가 웹캠의 물리적 한계(**비동기 수신, 롤링셔터, 모션 블러, 보정 잔차**)를 명확히 확인하였습니다. 단순 상용 계측기 대체를 넘어 **범용 강체 모션캡처 시스템**으로서 로봇 물체 인식 및 Perception, 외부 카메라 기반 로봇 자세·궤적 추적, 실내 로봇 제어 성능 사후 평가, 실시간 추적 및 오프라인 운동 복원으로 연구 방향을 재정립하였습니다.
- **Central Research Question**: 
  > *"Can we overcome the physical limitations of commodity RGB cameras through multi-view geometry and spatiotemporal estimation, enabling reliable and practically useful low-cost motion capture?"*

---

## 2. 하드웨어 기준선과 물리적 관측 한계 (Hardware Baseline: Advertised vs. Calibrated Reality)

- **사용 장비**: `SILUNA 웹캠 Q-26-1080P` 3대 ([제품 링크](https://link.coupang.com/a/jbnB66zxKu)), 범용 USB RGB Rolling Shutter 웹캠, 하드웨어 동기화 미지원. 규격 직육면체 `100×100×50 mm` 및 계단형 STEP 시편(`354,646 mm³`), 관측 거리 `CAM 01` 기준 `500~900 mm` (`153653` 세션 기준 `709~898 mm`).
- **광고 사양 vs 실제 보정·실측 사양 구분** (34개 실물 녹화 및 3개 독립 보정 세트 `7ecfe5fe`, `1b496f95`, `ea1af87e` 전수 감사 결과):
  - **해상도 및 화각**: 광고는 `1920×1080 / 120° 광각`이나, 실제 운용 해상도는 `1280×720`이며 보정된 초점거리 `fx = 1210~1337 px` 기준 **실제 수평 화각(HFOV) `51.2°~55.7°`, 수직 화각(VFOV) `30.5°~33.1°`, 대각 화각(DFOV) `57.9°~62.5°`**로 광각이 아닌 표준 화각임.
  - **자동초점(AF) 변동**: 동일 물리 카메라(`CAM 03`)에서 보정 세션 간 `fx`가 `1259.8 → 1337.2 px (+6.1%)` 변동 가능.
  - **프레임레이트 및 노출 블러**: 요청 사양은 `30 FPS`이나 실내 자동노출 조건에서 노출 적분 시간이 길어지며(`~15–25 ms` 간접 추정) 실수신 속도가 **`~14.4–15.0 FPS`**로 반감되는 세션 다수 발생. 이동 구간(`|vx| 중앙값 141 px/s`)에서 수직 에지 전이 폭이 정지 `1.03 px` → 이동 `3.15 px (p90 4.61 px)`로 번짐.
  - **비동기 시차**: `VideoCapture.read()` 호스트 타임스탬프 기준 40 ms 묶음 내부에서도 3대 간 시차 중앙값 **`29.70 ms` (p95 `31.92 ms`)** 존재 → 능동 운동 구간에서 프레임 묶음 내 미보정 픽셀 불일치 **중앙값 `3.63 px`, p95 `11.98 px`**.
  - **미확인 사항 명시**: 센서 칩셋 모델, 정확한 행 판독 시간($\tau_{\text{row}}$), 실제 센서 노출 시작 오프셋은 하드웨어 직접 계측 전까지 추정치와 명확히 구분함.

---

## 3. 연구 발전 과정과 실험적 근거 (Chronological Research Lineage — 삭제·왜곡 금지)

1. **Phase I–IV 다중 시점 기하 및 교차 검증 (`pose/`)**:
   - 합성 벤치마크에서 전체 시점 일괄 최적화(`85.93%` 성공, 오답률 `9.73%`) 대비 시점 교차 검증(`cross_verify`, 오답률 `0%`, 성공률 `70.74%`)으로 오탐 억제 근거 확립 ([실험 결과](docs/guide/10_EXPERIMENTAL_RESULTS.md), [Ablation](evaluation/pose_benchmark/ABLATION_STUDY.md)).
2. **직육면체 실시간 추적·2시점 폴백·쿼터니언/FRD 판독 (`rig/`, `studio/`)**:
   - 직육면체(`100×100×50 mm`)는 CAD 추적기의 구버전이 아니라 치수 사전정보만으로 동작하는 독립 자산임. 피치 `±90°` 부근 오일러 짐벌락(`89.8°` 급변)을 분리 규명하고 상대 쿼터니언 및 CAM 01 FRD 좌표계 도입, 카메라별 독립 KLT 광류(`CameraFlow`)로 복합 회전 공백을 `9.989s → 0.439s`로 단축 ([복합 회전 진단](docs/STUDIO_COMPOUND_ROTATION_DIAGNOSIS_KO.md), [2시점 폴백](docs/STUDIO_TWO_VIEW_FALLBACK_KO.md)).
3. **비동기 자세 퓨전 및 조건부 Assist (`experiments/async_pose/`, `studio/pose_assist.py`)**:
   - 12개 녹화(294.95초, 4,413회 조회)에서 단독 가용성은 `22.55%`로 주 추정기(`89.21%`)를 대체할 수 없으나, 조건부 인계 시 `89.58% (+0.36%p)`로 단기 공백 보조 가치를 확인 ([비동기 퓨전 판단](docs/STUDIO_ASYNC_FUSION_DECISION_KO.md)).
4. **미지 형상 Visual Hull 복원 → 계단형 STEP/CAD 솔리드 추적 (`rig/vision_shape.py`, `rig/cad_motion.py`)**:
   - 3시점 실루엣 복원은 정지 IoU `0.963~0.983`에도 오목 단차 비가시성으로 체적이 STEP 대비 `+89.2~90.5%` 과대 복원됨을 규명([형상·시차 감사](docs/STUDIO_MOTION_SHAPE_AUDIT_KO.md)). 이에 정확한 STEP 솔리드 모델을 도입해 동일 복합 회전 녹화(`20261203_142509_9228b6`) 가용성을 **전체 `73.2% → 88.0%`, 이동 구간 `54.4% → 80.5%`**로 개선 (가용성 지표이며 절대 정확도 입증과는 구분) ([STEP 추적](docs/STUDIO_CAD_TRACKING_KO.md)).
5. **Track B 물리 꼭짓점 학습 재획득 (`learning/track_b/`, `rig/cad_keypoint_assist.py`)**:
   - STEP 공백 원인을 분해하고 20개 물리 꼭짓점 ResNet-18 검출기 + 실루엣 IoU 하이브리드 검증으로 `142509` 가용성을 비인과 동기 `88.0% → 98.0%`(최장 공백 `1.657s → 0.166s`), 인과 동기 `68.2% → 78.6%`(`1.785s → 0.373s`)로 개선 ([Track B 보고서](docs/TRACK_B_KEYPOINT_CORRESPONDENCE_KO.md)).

---

## 4. 최신 직육면체 기준 실험 및 하드웨어 인지형 개선 연구

- **최신 기준선 (`20261203_153653_de0375`, `54.46s`, 861 묶음)**:
  - **라이브 기록 (`motion_pose.csv`)**: 유효 6DoF `777 (90.24%)`, `pos_only 2`, 최장 회전 공백 `0.663s`, 45~50s 복합 회전 `64.9%`, 정지 외란 오탐 `2건 (최대 Yaw 57.83°)`, Assist 채택 `0`
  - **기존 코드 재생 (`Stock Replay`)**: 유효 6DoF `828 (96.17%)`, `pos_only 3`, 최장 회전 공백 `0.663s`, 45~50s 복합 회전 `72.15%`, 정지 외란 오탐 `1건 (58.10°)`, 3-cam 정지 위치 산포 `0.342 mm`, 전 서브셋 정지 회전 산포 `4.80°`, 지연 `p50 86.3 ms`
  - **개선 온라인 (`Hardware-aware Online + Assist`)**: 유효 6DoF **`847 (98.37%)`**, `pos_only 0`, 최장 회전 공백 **`0.217s (-67.3%)`**, 45~50s 복합 회전 **`89.87%`**, 정지 외란 오탐 **`0건 (최대 Yaw 2.76°)`**, 3-cam 정지 위치 산포 **`0.311 mm (-9.1%)`**, 전 서브셋 정지 회전 산포 **`0.88°`**, 급변 오탐 점프(`>25°`) **`0건`**, Assist 채택 `1` (합의 `69 → 234회`), 지연 `p50 82.6 ms`
  - **오프라인 시공간 복원 (`Offline Mocap`, 보간 제외 순수 영상 지지)**: 관측 지지 6DoF **`849 (98.61%)`** (`measured_3cam 559`, `measured_2cam 287`, `recovered_offline 3`, 별도 분리된 `interpolated_gap 12`), 45~50s 복합 회전 **`92.41%`**, 서브셋 계통 편향 보정 후 전 서브셋 정지 산포 **`0.504 mm / 0.686°` (`최대 Yaw 1.87°`)**.

- **독립 검증(Held-Out) 및 일반화 요약** (튜닝에 사용하지 않은 5개 독립 녹화 + 1개 추가 개발 녹화, `14.7~30.0 FPS` 및 두 보정 세트 `1b496f95`·`ea1af87e` 포괄):
  - `20261203_025302_2c9651` (Dev, 14.8 FPS): 온라인 `98.93% → 99.76%` (오프라인 `99.88%`), 최장 공백 `0.281s → 0.156s (-44.5%)`
  - `20261203_043408_c09016` (Held-out 정상 조건, 15.1 FPS): 온라인 `98.22% → 98.95%` (오프라인 `99.58%`), 최장 공백 `0.284s → 0.159s (-44.0%)`
  - `20261203_110547_3469bb` (Held-out 동적/가림, 15.0 FPS): 온라인 `91.09% → 96.53% (+5.44%p)` (오프라인 `99.01%`), 최장 공백 `0.374s → 0.189s (-49.5%)`
  - `20261203_135713_0445bb` (Held-out 장시간 동적, 14.7 FPS, `ea1af87e`): 온라인 `91.29% → 95.05% (+3.76%p)` (오프라인 `95.93%`), 최장 공백 `1.272s → 1.164s`, `pos_only 4 → 2`
  - `20261203_050345_33c1e5` (Held-out 30.0 FPS, 35s): `99.70% → 99.90%`
  - `20261203_123100_6e6da7` (Held-out 30.0 FPS, 35s): `100.0% → 100.0%`
  - **확인된 Trade-off 명시**: 심한 손 가림이 반복되는 녹화(`110547`, `135713`)에서는 국소 다중 시드 `prior_edge` 탐색이 추가 호출되면서 꼬리 지연(`p95 latency`)이 `350~407 ms → 448~494 ms`로 증가하고 가려진 시점을 제외한 2시점 채택 비중이 늘어나는 연산-가용성 trade-off가 존재함.
- **정밀도의 물리적 의미 (Fisher 정보량 분석)**:
  - 원시 1픽셀 공간 간격은 `0.56~0.73 mm` (`0.65x` Canny 격자 `0.86~1.12 mm`)이나, 605~984 mm 광기선 3시점의 238개 직교 모서리 법선 표본(`emp_res_std = 1.33 px`)이 결합되어 이론적 Fisher 하한 `0.214 mm / 0.329°`를 형성하며 실측 정지 반복 정밀도(`0.282 mm / 0.334°`)와 부합함. 단, 카메라 서브셋 전환 시 보정 잔차(`held_out_rms 1.29~2.20 px`)로 인한 계통 편향(`0.3~0.4 mm`, `0.4~1.2°`)이 존재하므로 정지 표준편차를 절대 정확도로 해석해서는 안 됨.
- **핵심 실패 원인 규명**:
  1. `7.07s` 정지 중 `Yaw -57.8°` 대규모 오탐: 인접 흑색 물체 이동 시 손 가림(CAM 02)과 46.2 ms 비동기 시차로 인한 CAM 03 배제(`mask=3`) 및 단일 뷰 KLT 모순 미차단이 겹쳐 발생.
  2. `Assist 채택 0건`: 무특징 흑색 직육면체에서 내부 텍스처 점 조건(`track.surface >= 2`)이 유효한 3D 와이어프레임 코너 추적을 기각(`CAM 01` 단안 추정 `3/810`건)하고, `14.4 FPS`(`69 ms` 주기)에서 `80 ms` 창·`25 ms` 비교 창이 불일치했기 때문.
  3. 비동기 시차 vs 롤링셔터 식별성: 실측 조건 반영 합성 GT 실험에서 비동기 시차+서브픽셀 보정은 동적 위치/회전 RMSE를 `3.91 mm / 1.76° → 1.51 mm (-61.3%) / 1.09° (-37.9%)`로 크게 개선하나, 기존 실물 영상에서 행 판독 시간($\tau_{\text{RS}} \in [0, 20]\text{ ms}$)에 따른 에지 잔차 변화는 `0.005 px`에 불과해 모션 블러(`3.15 px`) 아래에서 단독 식별이 불가함을 확인.
  4. 기각된 가설 기록: 생묶음 동기 창을 단순 확대(`40 → 58 ms`)하면 비동기 KLT 시딩 오차로 `surface_fit`이 절반 이하로 감소해 기각함.
- **구현된 개선 모듈 (`24/24` 단위 테스트 검증 완료)**:
  - 서브픽셀 법선 그래디언트 피크 보간 및 속도 보정 비동기 `fit_edges` (`rig/silhouette_pose.py`)
  - 2시점 급변 오탐에 대한 단일 뷰 KLT 모순 게이트·제3시점 배경 침범 거부 및 초기값 기반 국소 모서리 추적 (`rig/frame_motion.py`)
  - 와이어프레임 코너 허용 단안 PnP 정규화 및 15-FPS 대응 대칭 정렬 인계 (`experiments/async_pose/tracker.py`, `rig/pose_handover.py`, `studio/pose_assist.py`)
  - 온라인 추적과 엄격히 분리된 **오프라인 시공간 $SE(3)$ 궤적 복원기** (`rig/offline_mocap.py`, `tools/reconstruct_offline_mocap.py` — `measured_3cam`, `measured_2cam`, `recovered_offline`, `interpolated_gap`, `rejected_outlier` 출처 명시 분리).

 상세한 분석은 [하드웨어 인지형 모캡 연구 보고서](docs/HARDWARE_AWARE_MOCAP_RESEARCH_KO.md)를 참조하십시오.

---

## 5. 검증된 기능 vs 미검증 연구 가설

| 구분 | 항목 | 상태 | 비고 / 한계점 |
| :--- | :--- | :--- | :--- |
| **검증됨** | 다중 시점 교차 검증 오탐 억제 | `[x]` 완료 | 합성 벤치마크 및 다중 뷰 비교 도구 검증 |
| **검증됨** | STEP 솔리드 모델 기반 추적 가용성 개선 | `[x]` 완료 | `142509` 세션 가용성 `73.2% → 88.0%` |
| **검증됨** | 24개 단위 테스트 및 오프라인 복원기 | `[x]` 완료 | 모듈 단위 회귀 방지 및 궤적 출처 분리 |
| **검증됨** | 다중 독립 녹화 세션 전수 벤치마크 완주 | `[x]` 완료 | `7개 실물 녹화 · 7,037 프레임 묶음 및 전체 116개 단위 테스트 통과` |
| **보류/미검증** | 외부 광학 장비(OptiTrack 등) 대비 절대 정확도 | `[ ]` 보류 | 지그 기반 절대 지상진실(Ground Truth) 비교 미실시 |
| **보류/미검증** | 직접 광원 기반 롤링셔터 행 판독 시간($\tau_{\text{row}}$) 실측 | `[ ]` 보류 | 고속 센서 실측 전까지 간접 추정치 유지 |

---

## 6. 로보틱스 활용 가능성 (Robotics Applications)

- **물체 조작 및 인지(Perception)**: 저가 RGB 카메라로 로봇 주변 객체의 6DoF 자세를 추정하여 파지(Grasping) 및 조작 제어에 활용.
- **로봇 자세 및 궤적 추적**: 외부 관측 카메라를 통한 로봇 팔(Manipulator) 또는 모바일 로봇의 실내 실시간 운동 궤적 사후 분석.
- **제어 성능 사후 평가(Benchmarking)**: 실내 로봇 제어 루프의 궤적 추종 성능 및 오차를 비침습적 외부 비전 시스템으로 정밀 평가.

---

## 7. 빠른 시작 및 Studio 실행 안내

**Studio에서는 보정 후 추적 방식을 선택합니다.** 기본값인 **계단형 물체 · STEP 모델**은 설계 솔리드를 CAM 01·02·03에 투영해 위치와 회전을 맞춥니다. 공통 시야에 시편을 잠시 정지시키고 **물체 인식 · 추적 시작**을 누릅니다.

Windows에서 `Setup_Project.cmd`로 Python 3.10 이상 환경을 준비하고 [QuadPose_Studio.cmd](QuadPose_Studio.cmd)를 실행합니다. 설치기는 기존 `.venv`를 재사용하며 카메라 탐색과 CSV·PNG·MP4 처리 의존성을 설치합니다. 같은 서버를 터미널에서 실행하려면 `.\.venv\Scripts\python.exe -m studio.server`를 사용합니다.

SAM 영상 분할이 필요하면 `Setup_Project.cmd --sam`을 실행합니다. CUDA 환경은 [검증된 Windows 구성](docs/ENVIRONMENT_REPORT.md)을 참고하세요. 배포본에는 `studio/frontend/dist/`가 포함됩니다. 프론트엔드 소스를 수정하거나 산출물이 없는 경우 `studio/frontend/`에서 `npm ci`와 `npm run build`를 실행합니다.

**촬영 결과**에서는 `recordings/`와 `outputs/motion_takes/`의 완료된 측정 세션을 열 수 있습니다. 기본 알고리즘은 Hardware-aware Online이며 Proximity, Geometric, Photometric은 비교용입니다. 재계산 결과는 `outputs/studio/variants/`에 저장됩니다. 분석 MP4를 자동화에서 생성하려면 `python -m tools.motion_replay <세션 폴더 또는 motion_pose.csv>`를 실행합니다. 별도 폴더의 알고리즘 결과를 내보낼 때는 `--take <원본 세션 폴더>`를 지정합니다.

```powershell

# 오프라인 시공간 SE(3) 궤적 복원 실행 예시
.\.venv\Scripts\python.exe -B -m tools.reconstruct_offline_mocap recordings/20261203_153653_de0375 --output outputs/offline_mocap/153653_offline.csv

# 재현 및 A/B 평가 CLI 실행 예시
.\.venv\Scripts\python.exe -B -m tools.evaluate_hardware_aware recordings/20261203_153653_de0375

# 전체 단위 테스트 실행
.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v
```

[Studio 실행](QuadPose_Studio.cmd) · [STEP 모델 추적](docs/STUDIO_CAD_TRACKING_KO.md) · [오프라인 3D 재생](docs/MULTIVIEW_TRACKING_KO.md)

---

## 8. 디렉터리 구조

| 폴더 | 역할 | 담당 / 비고 |
| :--- | :--- | :--- |
| [studio/](studio/) | QuadPose Studio 프론트엔드, 백엔드, RPC, 촬영 결과 및 알고리즘 비교 | 통합 GUI |
| [capture/](capture/) | 카메라 프레임 수신, 동기화, AVI·타임스탬프 CSV 기록, 측정 데이터 결합 | 촬영·장치 검증 |
| [rig/](rig/) | 카메라 보정, 점멸 동기화, 자세 추적, 오프라인 궤적 복원(`offline_mocap.py`) | 기하 검증 및 복원 |
| [learning/](learning/) | Track B 물리 꼭짓점 학습 및 객체 검출 모델(`learning/track_b/`) | 딥러닝 보조 추적 |
| [perception/](perception/) | Canny/LSD 에지(`edges/`), SAM 2.1 분할(`segmentation/`), 관측 어댑터 | 영상 관측 파이프라인 |
| [pose/](pose/) | 6DoF 다중 시점 융합(`fusion.py`), 가설(`hypotheses.py`), 복구 | 핵심 자세 추정 코어 |
| [evaluation/](evaluation/) | 배치 가시성/자세 평가, 독립 벤치마크(`pose_benchmark/`) | 실험·재현·감사 |
| [experiments/](experiments/) | 초기 PoC 및 비동기 자세 퓨전(`async_pose/`) 실험 모음 | 참고/보관 |
| [tools/](tools/) | 결과 그래프·동기화 MP4, 오프라인 3D 재생, 오프라인 복원 CLI | 결과 분석·재현 |
| [docs/](docs/) | [기술 가이드](docs/guide/INDEX.md), [하드웨어 인지형 연구 보고서](docs/HARDWARE_AWARE_MOCAP_RESEARCH_KO.md) | 문서 일체 |

---

## 문서 안내

- **최신 연구 및 하드웨어 물리 한계 분석**: [하드웨어 인지형 모캡 연구 보고서](docs/HARDWARE_AWARE_MOCAP_RESEARCH_KO.md)
- **전체 기술 가이드 목차**: [기술 가이드 목차](docs/guide/INDEX.md)
- **시스템 구조 및 설계**: [시스템 구조](docs/guide/03_SYSTEM_ARCHITECTURE.md)
- **과거 단계별 기록 및 자료**: [소스 지도](docs/guide/SOURCE_MAP.md) · [아카이브](docs/archive/)
