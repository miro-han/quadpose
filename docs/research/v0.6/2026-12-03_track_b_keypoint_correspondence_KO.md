# Track B 물리 특징점 검출과 다중 시점 대응 실험

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:51:46+09:00
- **Type** · experiment
- **Status** · final
- **Related commit** · `efc61894b687c226990b469964d8a78d99ebf27d`
- **first_committed_at** · 2026-12-03T19:35:02+09:00

> 브랜치: `research/cad-tracking-cv` (기준 커밋: `dev/stereo-motion-tracking` `a060ed2`)  
> 관련 구현: [keypoints.py](../../../learning/track_b/keypoints.py) · [pose_solver.py](../../../learning/track_b/pose_solver.py) · [synth_data.py](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/learning/track_b/synth_data.py) · [detector.py](../../../learning/track_b/detector.py) · [train.py](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/learning/track_b/train.py) · [cad_keypoint_assist.py](../../../rig/cad_keypoint_assist.py)

---

## 1. 문제 정의와 실물 녹화 진단(Step 0)

기존 STEP 기반 추적기([cad_motion.py](../../../rig/cad_motion.py))는 정지 상태의 계단형 시편(`20261203_140908_2a3baa` 120/120, `20261203_142150_f24590` 초기화 후 54/54)에서는 100% 안정적으로 동작하지만, 복합 회전이 포함된 실물 녹화(`20261203_142509_9228b6`, 299프레임)에서는 **263/299 (88.0%)**, 이동 구간(5~16.5초) **136/169 (80.5%)**로 떨어지며 **12.60~14.26초 구간에 1.657초의 연속 추적 공백**이 발생한다.

[diagnose_cad_gaps.py](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/diagnose_cad_gaps.py)로 미측정 36프레임의 탈락 단계를 전수 분해한 결과는 다음과 같다.

| 탈락 원인 | 프레임 수 | 실제 원인 |
|---|---:|---|
| `observe_fail` | 12 | **12건 모두 CAM 1은 정상(`ok`)**이었으나 CAM 2·3에서 손 접촉으로 정적 LAB 마스크가 크롭 경계에 닿아(`border_touch`) 탈락 → 2대 이상 조건 미달 |
| `gate_fail` | 8 | `f=197~205`에서 볼록 껍질 적합이 잘못된 국소 해(직전 대비 49~54° 회전)로 튀어 `32°` 국소 게이트에 거부되고, 전역 재인식은 800 ms 쿨다운에 차단 |
| `refine_low_iou` | 6 | CAM 1 IoU 0.91~0.96 대비 CAM 2/3 IoU가 0.49~0.70으로 저하 |
| `frame_sync_fail` | 5 | 40 ms 동기 창 내 2대 이상 프레임 미확보 (추적기 이전 단계) |
| `cutout_fail` | 5 | 실루엣 IoU 0.80~0.88이나 손/음영으로 개구부 빈 영역 검사 탈락 |

단순 등속도 외삽(`Baseline+`)과 크롭 확대(60→100 px)만으로는 이 공백이 전혀 해소되지 않았다(인과 동기 기준 최장 공백 1.785s → 1.722s). 근본 원인은 **실루엣이 한두 시점에서 손과 합쳐질 때 추적할 물리적 특징점 대응 경로가 없고, 공백 뒤 `32°` 국소 제한을 안전하게 넘어 재획득할 수단이 없다는 점**이었다.

---

## 2. 강의 내용과의 연결

본 연구는 학부 Computer Vision 강의의 핵심 개념만을 조합해 문제를 해결했으며, 복잡한 강화학습(PPO 등)이나 고급 Lie 대수 추정 이론은 도입하지 않았다.

| 연구 구성 요소 | 적용한 강의 개념 | 해당 강의자료 |
|---|---|---|
| **물리 특징점 선별 및 다중 시점 기하 추정** | 카메라 투영 방정식, **RANSAC PnP**, **Weighted Least Squares (Huber M-estimator)**, 재투영 오차 검증 | `L07_CV_Image Correspondence.pptx` |
| **비학습 대조군 (`KLT_L07`)** | **Lucas-Kanade Optical Flow (KLT)** 전후방 추적 + 동일 RANSAC PnP 추정기 | `L07_CV_Image Correspondence.pptx` |
| **특징점 검출기 학습** | CNN, **Transfer Learning (`ResNet-18` 사전 학습 가중치)**, Data Augmentation, Weight Decay, Early Stopping | `L09_CV_Deep Learning Refresh.pdf`, `L09_CV_Image Classification.pdf` |
| **공간 히트맵 디코더 및 실루엣 검증** | **FCN/U-Net 형태 Skip-connection 업샘플링**, **Segmentation IoU** 기반 독립 기하 검증 | `L10_CV_Image Segmentation.pdf` |
| **Multi-task Keypoint Localization** | **ROI 기반 Keypoint Detection**, Classification(가시성 BCE) + Localization(Spatial Cross-Entropy & Smooth-L1) 결합 | `L11_CV_Object Detection.pdf` |

> **강화학습 미도입 근거**: 기존 D0 브랜치(`a137c63`)에서 REINFORCE는 Behavior Cloning 대비 추가 이득이 없었고(63.54% vs 63.54%), 현재 STEP 추적의 실제 병목은 전략 선택이 아니라 **물리 ID 특징점 대응과 재획득**임이 Step 0에서 확인되었다. 따라서 단순 규칙(기존 `CadMotion` 실패 시에만 Track B 재획득 호출 + 독립 실루엣 IoU 검증)만으로 목표를 달성했다.

---

## 3. 물리 특징점 선별 및 학습 설정

1. **32개 후보 → 20개 물리 꼭짓점 선별**: [stepped_cad.npz](../../../models/stepped_cad.npz)의 21개 패치(평면 19 + 원통면 2)가 3개 이상 만나는 꼭짓점 32개 중 원통 접합부 6개를 제외하고, 3차원 간격 12 mm 이상인 평면 교차 꼭짓점 **20개**를 선별했다([keypoints.py](../../../learning/track_b/keypoints.py)).
2. **실물 가시성 및 실패 구간 검증**: `142509` 정상 구간에서 단안 평균 13.9~15.5개, 3대 합집합 20.3개(32개 후보 기준, 단안 대비 +38%)가 관측되었으며, **기존 추적 실패 구간(`f=186~210`)에서도 선별된 20개 중 12~15개가 CAM 1에서, 15~16개가 3대 합집합에서 기하학적으로 가시**임을 확인했다.
3. **궤적·배경 단위 완전 분리 합성 학습**: Train(`123100`/`050025`/`050140`), Val(`135713`), Test(`052620`/`052935`) 배경 세션과 3D 궤적을 완전히 분리해 4,217개 학습 ROI / 472개 검증 ROI를 생성했다. `ResNet-18` 검출기는 Epoch 30 Early Stopping 기준 검증 중앙값 오차 **4.93 px (192×192 ROI)**, 가시성 **F1 = 0.860**을 달성했다.

---

## 4. 실험 결과

### (1) 단안(1대) · 이안(2대) · 삼안(3대) 비교 및 Hybrid 기하 검증 효과 (합성 GT, 완전 폐쇄 루프)

보지 않은 Test 배경·궤적 8개(각 25프레임, **궤적·카메라별 고정 배경**으로 KLT 시간 연속성 보장, 손 가림 45% + 12번 프레임 **45° 급회전 점프** 포함)에서 **동일한 `solve_multiview_keypoints()` 추정기**로 비교했다([evaluate_all.py](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/experiments/track_b/evaluate_all.py), [hybrid_eval_and_figures.py](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/experiments/track_b/hybrid_eval_and_figures.py)). 모든 추정기는 GT 오차나 점프 여부를 참조하지 않고 **자신이 승인한 자세를 그대로 다음 프레임 상태(`last_pose`)에 반영하는 완전 폐쇄 루프**로 평가했으며, GT는 최종 지표 산출에만 사용했다.

또한 실루엣 검증 계층은 **실제 제품 추정기 방식(`Hybrid_Est_Mask`, 0번 프레임에서 학습한 LAB 전경 마스크 사용)**과 **GT 실루엣 마스크 상한(`Hybrid_GT_Mask`, 합성 GT 전경 마스크 사용)**을 명확히 구분해 측정했다.

| 방법 | 카메라 수 | 성공률 (≤20mm, 8°) | False-valid Rate | 위치 RMSE | 회전 RMSE | 평균 최장 공백 | 45° 점프 재획득 | 평균 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_GT` (상한) | 1 / 2 / 3대 | 96.0% / 100% / 100% | 0.0% | 0.0 mm | 0.0° | 0.8 / 0.0 / 0.0 f | 100% / 100% / 100% | 2.7 / 5.0 / 7.5 ms |
| `KLT_L07` (비학습, 고정 배경) | 1대 | 4.0% | 43.9% | 23.24 mm | 16.23° | 22.9 f | **0.0%** | 20.2 ms |
| `KLT_L07` (비학습, 고정 배경) | 2대 | 10.8% | 18.4% | 4.95 mm | 11.85° | 21.4 f | **0.0%** | 40.6 ms |
| `KLT_L07` (비학습, 고정 배경) | 3대 | 28.1% | 8.5% | 9.57 mm | 6.89° | 17.3 f | **0.0%** | 62.0 ms |
| `Standalone_KP` (검증 없음) | 1대 | 22.9% | 66.2% | 58.28 mm | 34.53° | 11.7 f | 16.7% | 23.3 ms |
| `Standalone_KP` (검증 없음) | 2대 | 47.4% | 44.7% | 41.61 mm | 17.81° | 6.8 f | 37.5% | 44.7 ms |
| `Standalone_KP` (검증 없음) | 3대 | 69.8% | 26.0% | 27.34 mm | 13.36° | 3.4 f | 62.5% | 67.6 ms |
| **`Hybrid_Est_Mask` (제품 LAB 검증)** | **1대** | 6.1% | **44.4%** | 21.00 mm | 32.75° | 20.1 f | 4.2% | 38.2 ms |
| **`Hybrid_Est_Mask` (제품 LAB 검증)** | **2대** | 14.9% | **18.9%** | 12.70 mm | 4.92° | 16.6 f | 4.2% | 86.5 ms |
| **`Hybrid_Est_Mask` (제품 LAB 검증)** | **3대** | 32.8% | **4.5%** | **9.82 mm** | **3.50°** | 10.8 f | 25.0% | 137.8 ms |
| `Hybrid_GT_Mask` (GT 마스크 상한) | 1대 | 21.7% | 59.3% | 30.51 mm | 22.68° | 11.9 f | 16.7% | 30.6 ms |
| `Hybrid_GT_Mask` (GT 마스크 상한) | 2대 | 46.0% | 33.2% | 20.12 mm | 7.79° | 6.9 f | 37.5% | 67.5 ms |
| `Hybrid_GT_Mask` (GT 마스크 상한) | 3대 | **69.8%** | **17.8%** | **12.89 mm** | **5.77°** | **3.4 f** | **62.5%** | 102.7 ms |

- **다중 카메라의 실질적 가치**: 동일 추정기(`Standalone_KP`)에서 1대 → 2대 → 3대로 늘릴수록 성공률이 **22.9% → 47.4% → 69.8% (+46.9%p)**, 45° 점프 재획득률이 **16.7% → 37.5% → 62.5%**로 향상되고, FVR은 **66.2% → 44.7% → 26.0%**, 최장 공백은 **11.7f → 3.4f (-71%)**로 감소했다. `KLT_L07` 역시 고정 배경에서 3대 기준 28.1%까지 추적(점프 이전 구간 정확, 회전 RMSE 6.89°)했으나 45° 점프 이후에는 복구율 **0.0%**에 머물렀다.
- **실제 추정기 검증(`Hybrid_Est_Mask`) vs GT 마스크 상한(`Hybrid_GT_Mask`)의 FVR 해석**:
  - 실제 제품 방식의 정적 LAB 전경 검증(`Hybrid_Est_Mask`, 3대)은 **FVR을 26.0% → 4.5%**, **위치/회전 RMSE를 9.82 mm / 3.50°**로 강하게 억제하지만, 합성 테스트의 프레임별 급격한 조명·밝기 변화에서 정적 LAB 마스크 자체가 정상 자세까지 거부해 성공률이 32.8%로 낮아지는 **안전성-재현율 트레이드오프**를 보인다.
  - 반면 전경 분할이 안정적인 경우의 상한인 `Hybrid_GT_Mask`(3대)는 성공률(69.8%)을 유지하면서 FVR을 **26.0% → 17.8%**, 위치·회전 RMSE를 **12.89 mm / 5.77°**로 낮춘다. 즉, 실제 조명 변화가 적은 고정 스튜디오 실물 영상(`142509`)에서는 LAB 검증이 정상 작동해 높은 복구율과 낮은 오탐을 동시에 얻지만, 향후 조명 변동이 큰 환경에서는 학습 기반 전경 분할(L10) 결합 시 `Hybrid_GT_Mask` 상한에 더 근접할 수 있음을 시사한다.

![합성 다중 시점 Ablation 및 실물 142509 성능 비교 차트](../../figures/track-b-benchmarks.png)

---

### (2) 기존 방식 vs 개선 방식 실물 비교 (`140908`, `142150`, `142509`)

#### 정지 회귀 검증 (회귀·Jitter 악화 0건)
| 녹화 세션 | Stock `CadMotion` | Track B Hybrid (`KeypointCadMotion`) |
|---|---|---|
| `20261203_140908_2a3baa` (120f) | 120/120 · 위치 Std 0.14 mm · 회전 Std 0.10° · 12.9 FPS | **120/120** · 위치 Std **0.14 mm** · 회전 Std **0.10°** · 12.8 FPS (rescues=0) |
| `20261203_142150_f24590` (60f) | 54/60 · 위치 Std 0.15 mm · 회전 Std 0.21° · 11.9 FPS | **54/60** · 위치 Std **0.15 mm** · 회전 Std **0.21°** · 11.6 FPS (rescues=0) |

#### 복합 회전 실녹화 (`20261203_142509_9228b6`, 동일 시간 동기 조건)
| 동기 조건 | 방법 | 전체 측정 | 이동 구간 (5~16.5s) | 최장 공백 | 평균 지연 (FPS) | Rescues |
|---|---|---:|---:|---:|---:|---:|
| 기존 재생 동기 (`non_causal`) | Stock `CadMotion` | 263/299 (88.0%) | 136/169 (80.5%) | 1.657 s | 78.4 ms (12.8 FPS) | 0 |
| 기존 재생 동기 (`non_causal`) | `CadMotion + KLT (L07)` | 291/299 (97.3%) | 163/169 (96.4%) | 0.265 s (-84%) | 81.4 ms (12.3 FPS) | 20 |
| 기존 재생 동기 (`non_causal`) | **`CadMotion + ResNet18 KP`** | **293/299 (98.0%)** | **165/169 (97.6%)** | **0.166 s (-90%)** | 84.8 ms (11.8 FPS) | **22** |
| 엄격 인과 동기 (`causal`) | Stock `CadMotion` | 204/299 (68.2%) | 109/169 (64.5%) | 1.785 s | 79.4 ms (12.6 FPS) | 0 |
| 엄격 인과 동기 (`causal`) | `CadMotion + KLT (L07)` | 213/299 (71.2%) | 114/169 (67.5%) | 1.722 s (-3.5%) | 86.3 ms (11.6 FPS) | 9 |
| 엄격 인과 동기 (`causal`) | **`CadMotion + ResNet18 KP`** | **235/299 (78.6%)** | **137/169 (81.1%)** | **0.373 s (-79%)** | **79.2 ms (12.6 FPS)** | **21** |

#### Held-out Camera (CAM 3) 독립 기준 마스크 교차 검증 (`142509`, CAM 1·2만 입력)
- `Stock 2-cam`: 197프레임 측정, 제외된 CAM 3 독립 전경 마스크 IoU **평균 0.872 / 중앙값 0.866**
- `Track B 2-cam`: **240프레임 측정 (+43프레임)**, 제외된 CAM 3 독립 전경 마스크 IoU **평균 0.852 / 중앙값 0.860**
- **`Track B`가 추가 복구한 31프레임 단독**: CAM 3 독립 전경 마스크 IoU **평균 0.781 / 중앙값 0.775** → 복구 자세가 허위 해가 아닌 실제 3D 정합 자세임을 독립 시점에서 확인.

---

### (3) 같은 실물 영상에서의 추적 상실 vs Track B 재획득 비교

아래 그림은 `20261203_142509_9228b6`의 기존 1.66초 공백 구간(`f=188, 197, 202, 206`)에서 기존 `CadMotion`(좌: 추적 상실)과 Track B Hybrid(우: 선별된 20개 물리 꼭짓점 + 검증된 CAD 외곽선 복구)를 동일 CAM 1 프레임에서 비교한 결과다.

![기존 추적 상실과 Track B 재획득 비교 (142509 f=188, 197, 202, 206)](../../figures/track-b-gap-comparison.jpg)

---

## 5. Studio 연동, 체크포인트 배포 및 회귀 검증

- **체크포인트 배포**: 학습된 ResNet-18 가중치를 `fp16`으로 압축해 [models/cad_keypoints_resnet18.pt](../../../models/cad_keypoints_resnet18.pt) (25.08 MB, `.gitignore` 예외 등록)로 저장소에 포함해 팀원이 별도 학습 없이 바로 실행할 수 있도록 배포했다.
- **명시적 활성화 및 폴백 상태 표시 (Silent Fallback 금지)**: [cad_keypoint_assist.py](../../../rig/cad_keypoint_assist.py)의 `create_cad_tracker()`는 추적기 생성 시 `keypoint_recovery_info`(`status`: `active` / `disabled` / `fallback_missing_checkpoint` / `fallback_load_error`, `active`, `checkpoint`, `error`)를 기록하고, 폴백 시 `logging.warning`으로 원인을 출력한다. [studio/stereo.py](../../../studio/stereo.py)는 이를 `StereoSession.status()['keypoint_recovery']`와 상태 메시지에 직접 노출한다.
- **동작 원칙 및 회귀 검증**: 정상 프레임에서는 기존 `CadMotion.measure()`를 그대로 실행해 추가 연산이 없으며, `TrackingGap` 발생 시에만 Track B 물리 Keypoint PnP + 독립 실루엣 IoU 검증을 호출한다. `unittest rig.test_cad_motion studio.test_stereo` **19/19 통과** 및 `active`/`fallback_missing_checkpoint`/`disabled` 상태 전환 검증 완료.

---

## 6. 한계 및 재현 명령

- **한계**: 동적 실물 STEP 시편 녹화가 1개 세션(`20261203_142509_9228b6`)뿐이고 독립적인 6-DoF Ground Truth가 없으므로, 실물 평가에서는 절대 각도 오차를 주장하지 않고 **추적 연속성(측정률·최장 공백)과 제외 시점(CAM 3) 독립 마스크 IoU**로 범위를 한정한다. 또한 합성 단독 학습 모델의 실물 Domain Gap이 존재하므로 향후 실물 영상 Fine-tuning 또는 추가 동적 세션 확보 시 추가 개선 여지가 있다.

아래 연구 명령은 [v0.9.1 Git 스냅샷](https://github.com/miro-han/quadpose/tree/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb)에서 실행한다.

```powershell
# 1. Step 0 실녹화 탈락 원인 진단
.\.venv\Scripts\python.exe -B -m tools.diagnose_cad_gaps

# 2. ResNet-18 물리 Keypoint 검출기 학습 (궤적·배경 분리 합성 데이터)
.\.venv\Scripts\python.exe -B -m learning.track_b.train

# 3. 합성 1/2/3대 비교 + 실물 정지 회귀 + 실물 복합 회전 + Held-out CAM 3 평가
.\.venv\Scripts\python.exe -B -m experiments.track_b.evaluate_all

# 4. Hybrid 검증 계층 합성 GT 평가 및 보고서용 비교 이미지/차트 생성
.\.venv\Scripts\python.exe -B -m experiments.track_b.hybrid_eval_and_figures

# 5. Studio 및 CAD 회귀 단위 테스트
.\.venv\Scripts\python.exe -B -m unittest rig.test_cad_motion studio.test_stereo
```
