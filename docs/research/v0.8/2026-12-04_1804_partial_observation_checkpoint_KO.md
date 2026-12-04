# 연구 진행 체크포인트 — 실패 시점 부분 픽셀 융합 및 Studio 알고리즘 전환기

- **Created** · 2026-12-04T18:04:00+09:00
- **Updated** · 2026-12-04T20:51:46+09:00
- **Type** · checkpoint
- **Status** · superseded
- **Related commit** · `b31072977d4d6920846ee5114c5cb137588dd51a`
- **first_committed_at** · 2026-12-04T18:25:28+09:00

- **기준 브랜치**: `research/hardware-aware-mocap`
- **기록 시각**: 2026-12-04 18:04 KST (주간 쿼터 잔여 약 3% 시점 안전 중단)

---

인계 후 완료된 구현, 실험 수치 및 기본 적용 판정은 [최종 보고서](2026-12-04_partial_observation_fusion_KO.md)에 있다. 아래 내용은 인계 시점의 기록이다.

## 1. 완료된 작업 (단위 테스트 통과 완료)

### 1.1 Studio 촬영 결과 알고리즘 전환 기능 (완성)
- **백엔드**: `studio/algorithm_variants.py`, `studio/motion_library.py`, `studio/server.py`
  - 원본 `recordings/`를 절대 수정하지 않고 `outputs/studio/variants/<take_name>/<variant>/` 경로에 알고리즘별 `motion_pose.csv` 및 `calibration.json`(`scene_shape.json`)을 생성·조회하도록 구현.
  - 지원 알고리즘: 기본 기록 원본(`""`), 하드웨어 인지 온라인(`online_hw`), 기존 온라인 직육면체(`online_stock`), 오프라인 시공간 $SE(3)$ 복원(`offline_mocap`), 계단형 STEP 모델(`cad`), 영상 자동 복원(`vision`) 및 기존 하위 폴더 변형본 자동 인식.
  - JSON-RPC 엔드포인트 `motion.generate_variant`, `motion.variant_status` 연동 완료.
- **프론트엔드**: `studio/frontend/src/views/MotionAnalysisView.tsx` (`studio/frontend/dist` 빌드 완료)
  - 상단 툴바에 최소한의 UI 변경으로 `촬영 세션` 옆 `알고리즘` 선택 드롭다운 및 미계산 알고리즘용 `계산 실행` 버튼 추가.
  - 동일 촬영 세션 내 알고리즘 전환 시 재생 시점 `t`를 유지(`key={take.name}`)하여 **자세 추정 그래프(`ResultCharts`)와 3D 뷰(`PoseScene`)를 같은 시각에서 즉시 비교** 가능.
- **검증**: `studio/test_stereo.py` (`MotionVariantTests` 포함 통과), `rig` 전체 66개 단위 테스트 통과.

### 1.2 제3시점 부분 관측(Partial-Pixel) 융합 모듈 구현 (코드 코어 완성)
- **구현 파일**: `rig/partial_observation.py`, `rig/frame_motion.py`(`partial_fusion` 옵션 훅 연동, 기본값 `None`으로 기존 동작 보존)
- **구현 내용**:
  - 3대 중 1대에서 전체 윤곽/면 검증이 실패해 2카메라 자세 $\hat{T}_{2\text{cam}}$으로 폴백된 경우, 실패한 제3시점의 잔존 모서리 법선 서브픽셀 샘플을 추출해 불확실도 가중($w_{\text{eff}}$) 및 Trust Region($\le 3\text{ mm}, \le 2^\circ$) 제한 결합 Gauss-Newton으로 보정.
  - **3단계 분리 게이팅 모드 구현**:
    1. `proximity`: 단순 투영 근접성 기반 기준선 (대응 모호성 검증용)
    2. `geometric`: 외관 비의존적 단일 피크 비모호성 + 그래디언트 극성 일관성 + 동일 모서리 내 직선성(Affine RANSAC/MAD) + 적응형 분산 가중치 (범용 물체 일반화용)
    3. `photometric`: 무광 흑색 시편 전용 내부 명암·채도(`I < 95`, `chroma <= 16`) 및 경계 대비 검증 추가
  - `seed_partial_face_tracks`: 전체 외곽 IoU가 깨져도 가려지지 않은 개별 가시 면 단위로 KLT 특징점을 재시딩하는 보조 함수 구현.

---

## 2. 쿼터 복구 후 이어서 수행할 잔여 작업 (다음 세션 인계 사항)

1. **6대 유의사항(Caveats) 정량 검증 실험 실행**
   - **합성 GT 벤치마크** (실물 GT 부재 보완):
     - (Caveat 2 & 6) 장애물 모서리 근접 시 `proximity` 대비 `geometric`/`photometric`의 오인입률 및 Trust Region 내부 보정 방향 코사인($\cos\angle(\delta\xi, \xi_{\text{gt}}-\hat{\xi}_2)$) 분포 측정.
     - (Caveat 3) 가시 모서리 방향 퇴화 및 제3시점 블러 노이즈($\sigma_3 \gg \sigma_2$) 조건에서 깊이 방향 분산이 감소하지 않거나 증가하는 구간 실증.
     - (Caveat 4) 제3시점 외부 파라미터 보정 오차(`1.5~2.2 px`) 주입 시 2-cam ↔ 3-cam 전환 단차는 줄어들더라도 절대 자세가 제3시점 편향 쪽으로 끌려가는 현상 정량화.
     - (Caveat 5) 밝거나 채도가 있는 비흑색 물체에서 `photometric` 모드의 실패와 `geometric` 모드의 유지 비교.
   - **실물 녹화 평가 (`recordings/20261203_153653_de0375` 등 — 외부 GT 없음 명시)**:
     - 3-cam ↔ 2-cam 전환 단차, 정지 구간 카메라 부분집합 간 편차, 평면 이동 구간 $\Delta Z$ 산포, 연산 지연시간(`ms`) 비교.
2. **단위 테스트 및 연구 보고서 마감**
   - `rig/test_partial_observation.py` 추가 및 전체 테스트 스위트 실행.
   - 필요 시 `studio/algorithm_variants.py`의 `ALGORITHMS` 목록에 `partial_fusion` 항목 1줄 추가.
   - 실험 수치를 바탕으로 `docs/PARTIAL_OBSERVATION_FUSION_KO.md` 최종 보고서 작성 및 `README.md` 링크 반영.
