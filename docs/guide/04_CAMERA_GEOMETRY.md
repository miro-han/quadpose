# 04. 카메라 기하와 보정

두 영상에 찍힌 같은 픽셀 좌표 $(120, 80)$은 서로 다른 3D 광선이다. 픽셀 값만으로는 물체까지의 거리도, 두 관측이 같은 물리 점인지도 알 수 없다. 따라서 첫 단계는 각 카메라가 3D 공간의 한 점을 어떤 픽셀로 mapping하는지 정확히 모델링하는 것이다.

---

## 1. 좌표계와 카메라 투영 모델

물체 좌표계의 3D 점 $X_O \in \mathbb{R}^3$를 homogeneous coordinate $\tilde{X}_O = (X_O^\top, 1)^\top$로 나타내자. 물체에서 기준 좌표계(global frame)로 보내는 강체 변환을 ${}^W T_O$, 기준 좌표계에서 카메라 $i$ 좌표계로 보내는 extrinsic 변환을 $E_i = {}^i T_W = [R_i^c \mid b_i]$라 하자.

카메라 $i$ 좌표계의 점 $X_i = (x, y, z)^\top$ ($z > 0$)에 대한 이상적인 핀홀 projection은 다음과 같다.

$$
s\,\tilde{u}_i = K_i [I \mid 0]\, E_i\, {}^W T_O\, \tilde{X}_O, \qquad
u = f_x \frac{x}{z} + c_x, \quad v = f_y \frac{y}{z} + c_y
$$

여기서 $K_i$는 초점거리 $(f_x, f_y)$와 주점 $(c_x, c_y)$으로 이루어진 intrinsic matrix다. 기준 좌표계에서 카메라 $i$ 광학 중심의 위치는 $C_i = -(R_i^c)^\top b_i$가 된다.

실제 렌즈에는 방사(radial) 왜곡과 접선(tangential) 왜곡이 존재한다. 정규화 평면 좌표 $x_n = x/z$, $y_n = y/z$와 반지름 제곱 $q = x_n^2 + y_n^2$에 대해 OpenCV 5계수 왜곡 모델($k_1, k_2, k_3, p_1, p_2$)은 다음과 같이 적용된다.

$$
\begin{aligned}
g &= 1 + k_1 q + k_2 q^2 + k_3 q^3, \\
x_d &= x_n g + 2p_1 x_n y_n + p_2(q + 2x_n^2), \\
y_d &= y_n g + p_1(q + 2y_n^2) + 2p_2 x_n y_n, \\
\hat{u}_i &= (f_x x_d + c_x,\; f_y y_d + c_y)^\top
\end{aligned}
$$

- **단위 통일**: 3D 점 좌표를 mm로, 병진 $t$를 m로 섞어 쓰면 원근 분모 $z$가 틀어진다. QuadPose는 모든 내부 기하 계산을 **m·rad**로 통일하고, CSV 기록과 UI 표시에만 **mm·°**를 사용한다.
- **왜곡 처리 일관성**: Studio 운영 경로([rig/silhouette_pose.py](../../rig/silhouette_pose.py))는 원본 왜곡 영상에서 직접 에지를 찾으므로 투영 시 $D_i$를 포함한 `cv2.projectPoints`를 호출한다. 반면 초기 연구 어댑터([pose/fusion.py](../../pose/fusion.py))는 이미 왜곡을 제거한 undistorted-K 픽셀을 입력받으므로 투영 시 왜곡을 다시 적용하지 않는다. 왜곡을 중복 제거하면 화면 가장자리에서 일관된 residual이 발생한다.

### 프로젝트 내 좌표계 규약

| 경로 | 기준 좌표계 | 축 방향 |
|---|---|---|
| **Studio 내부 계산** | CAM 01 광학 좌표계 | +X 오른쪽, +Y 아래쪽, +Z 전방(렌즈에서 멀어지는 방향) |
| **Studio 그래프·FRD 출력** | CAM 01 FRD 좌표계 | 광학 $(x, y, z) \to (z, x, y)$: +X 전방(Forward), +Y 오른쪽(Right), +Z 아래(Down) |
| **초기 4-카메라 합성 연구** | World Z-up 좌표계 | +X 오른쪽, +Y 안쪽, +Z 위쪽 |

Studio에서는 CAM 02·03 두 대만 사용하는 fallback 구간에서도 기준 좌표계는 항상 CAM 01 광학 좌표계로 고정된다.

---

## 2. Intrinsic / Extrinsic Calibration

**Intrinsic calibration**은 알려진 격자 간격의 체커보드를 여러 거리와 기울기로 촬영해 각 보드 자세를 reprojection했을 때 픽셀 오차가 최소화되도록 $K_i$와 왜곡 계수 $D_i$를 구하는 과정이다. 이때 체커보드 한 칸의 실제 길이(25 mm)가 외부 이동량 $t$의 물리적 스케일(m)을 결정한다.

**Studio 3-카메라 보정** ([rig/box_pair.py](../../rig/box_pair.py), [capture/calibration_video.py](../../capture/calibration_video.py)):
1. 내부 교점 8×6, 한 칸 25 mm 체커보드를 세 카메라가 동시에 보도록 위치와 기울기를 바꾸며 각 자세에서 약 1초간 정지한다.
2. 선명하고 서로 다른 자세의 표본을 12세트 이상 수집한다.
3. 매 6번째 세트는 학습에서 제외(holdout)한 뒤, CAM 01에서 구한 보드 자세를 CAM 02·03에 교차 투영해 검증한다. 독립 검증 표본의 최대 RMS 오차가 **3 px**를 넘으면 보정을 거부한다.

4-카메라 오프라인 리그 도구([rig/calibrate.py](../../rig/calibrate.py))는 기준 보드가 직접 보이지 않는 카메라도 공통 보드가 겹치는 인접 카메라의 상대 변환을 연결해 하나의 보정 그래프로 묶는다.

---

## 3. Epipolar Geometry와 삼각측량

렌즈 왜곡을 제거한 픽셀을 $\tilde{u} = (u, v, 1)^\top$라 하면, 정규화된 광선 방향은 다음과 같다.

$$
x = K^{-1}\tilde{u} = \left(\frac{u - c_x}{f_x},\; \frac{v - c_y}{f_y},\; 1\right)^\top
$$

단일 영상에는 깊이 정보가 없으므로 마지막 성분을 1로 둔다. 즉 픽셀 $\tilde{u}$에 찍힌 실제 3D 물체는 카메라 기준 광선 $\lambda x$ ($\lambda > 0$) 위의 어딘가에 놓여 있다. 여기서 $\lambda$가 알 수 없는 실제 깊이다.

카메라 1에서 관측한 정규화 광선을 $x_1$, 카메라 1 좌표를 카메라 2 좌표로 옮기는 변환을 $X_2 = R X_1 + t$라 하자. 카메라 1의 광선 위의 점 $X_1 = \lambda x_1$은 카메라 2 좌표계에서

$$
X_2(\lambda) = t + \lambda R x_1
$$

으로 표현된다. 여기서 $t$는 카메라 2에서 본 카메라 1의 광학 중심 위치이고, $R x_1$은 카메라 2 좌표계로 옮긴 광선의 방향이다. 두 벡터 $t$와 $R x_1$이 만드는 평면이 **Epipolar plane**이며, 이 평면의 법선 벡터는 외적 $t \times (R x_1) = [t]_\times R x_1$이다.

카메라 2에서 같은 물리 점을 관측한 광선 $x_2$ 역시 같은 Epipolar plane 위에 놓여야 하므로 평면의 법선 벡터와 수직이다.

$$
x_2^\top [t]_\times R x_1 = 0
$$

여기에 $x_1 = K_1^{-1}\tilde{u}_1$, $x_2 = K_2^{-1}\tilde{u}_2$를 대입하면 픽셀 좌표계의 **Fundamental Matrix** $F$와 Epipolar constraint를 얻는다.

$$
\tilde{u}_2^\top F \tilde{u}_1 = 0, \qquad F = K_2^{-\top} [t]_\times R K_1^{-1}
$$

카메라 1의 한 점 $\tilde{u}_1$에 대응하는 카메라 2의 후보는 Epipolar line $\ell_2 = F\tilde{u}_1$ 부근에 놓인다. 실제 검출과 보정에는 오차가 있으므로 선으로부터 몇 px 이내의 후보를 남긴다.

동일 물리 점이 확인되면 각 카메라의 투영 행렬 $P_i = K_i E_i$에 대해 $\tilde{u}_i \times (P_i \tilde{X}) = 0$에서 독립인 두 행을 쌓아 선형 삼각측량(DLT) 행렬을 만들고, SVD에서 가장 작은 특이값에 대응하는 우측 특이벡터를 homogeneous 3D 점 해로 얻는다. 다만 광선이 거의 평행하거나 움직이는 물체를 서로 다른 시각에 촬영하면 깊이 오차가 급격히 커진다. 따라서 QuadPose는 삼각측량을 초기 중심 추정과 진단용으로만 쓰고, 기본 6DoF 추정은 알려진 모델을 각 영상에 직접 투영하는 방식을 택한다.

---

## 4. 영상 직선의 Inverse Projection

두 픽셀의 외적 $\ell = \tilde{u}_a \times \tilde{u}_b$는 homogeneous 영상 직선이다. 이 직선에 투영되는 모든 3D 점 $\tilde{X}$는 $\ell^\top P_i \tilde{X} = 0$을 만족하므로, $P_i^\top \ell$은 카메라 중심과 영상 직선을 지나는 3D 평면(back-projection plane)을 정의한다.

두 카메라에서 얻은 두 평면의 교선은 3D 무한 직선 후보가 된다. 하지만 **서로 다른 물리 모서리를 잘못 짝지어도 두 평면은 일반적으로 3D 교선을 만들며**, 무한 직선만으로는 선분의 실제 양 끝점을 알 수 없다. 이 기하학적 한계 때문에 QuadPose는 변의 길이, 인접 면, 유한 구간 겹침을 강제하는 모델 기반 투영을 핵심 제약으로 사용한다. ([통합 참고문헌](REFERENCES.md) · Liu et al., CVPR 2023)

---

## 5. 시간 동기화와 비동기 시차

USB 카메라는 하드웨어 트리거가 없어 각 프레임의 수신 시각을 호스트 단조 시계 CSV(`host_monotonic_ns`)로 기록한다. 실제 센서 노출 시각과 호스트 수신 시각 사이의 오프셋·지터는 공통 점멸(flash) 이벤트로 측정할 수 있다([rig/synchronize.py](../../rig/synchronize.py)).

예를 들어 물체가 영상에서 200 px/s 속도로 움직일 때, 두 카메라 사이에 20 ms의 시차만 있어도 약 4 px의 위치 차이가 생긴다. 이 오차만으로도 선분 대응 게이트를 넘기거나 자세 잔차를 키울 수 있다. Studio 실시간 경로는 묶음 내 시차를 40 ms 이내로 제한하고, 직육면체 추적에서는 최근 선속도·각속도로 각 카메라 수신 시각에 맞게 모델을 이동시키는 **비동기 속도 보정**([rig/frame_motion.py](../../rig/frame_motion.py))을 적용한다.
