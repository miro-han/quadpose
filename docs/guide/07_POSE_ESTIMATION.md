# 07. Pixel Residual 기반 6DoF Pose 추정

눈에 보이는 각각의 점과 선을 독립적으로 3D에 배치하면 작은 픽셀 잡음만으로도 상자의 변 길이와 직각 조건이 깨진다. 대신 하나의 강체 변환 $T = (R, t) \in SE(3)$를 모든 모델 점에 동시에 적용하면 상자의 형상이 그대로 유지된다. 여기서 회전행렬 $R \in SO(3)$는 $R^\top R = I$, $\det R = +1$을 만족한다.

---

## 1. 초기 자세(Initialization)와 비교 대안

- **PnP (Perspective-n-Point)**: 보정된 단일 카메라에서 3D 점과 2D 픽셀 대응이 주어졌을 때 물체→카메라 자세를 구한다. 점들이 한 직선에 놓이거나 평면 한 면만 보이면 비슷한 투영을 만드는 복수 해가 생길 수 있으므로, 다른 면이나 다른 시점에서 지지를 확인해야 한다. Studio의 CAD 재획득(Track B, [learning/pose_solver.py](../../learning/pose_solver.py))에서는 카메라별 RANSAC PnP(EPnP·SQPnP)로 후보를 만들고 다중 시점 실루엣 IoU로 검증한다.
- **3D SVD 강체 정합**: 이미 동일 물리 점의 3D 좌표 쌍 $(X_j, Y_j)$가 주어져 있다면 중심을 뺀 공분산 행렬 $H = \sum (X_j - \bar{X})(Y_j - \bar{Y})^\top = U\Sigma V^\top$에서 $R = V\,\mathrm{diag}(1, 1, \det(VU^\top))U^\top$, $t = \bar{Y} - R\bar{X}$로 닫힌 해를 구할 수 있다(비공선 3점 이상 필요). 하지만 RGB 영상에서는 3D 삼각측량 오차가 크므로, QuadPose 기본 경로는 2D 영상의 reprojection residual을 직접 최소화한다.

---

## 2. 목적함수와 Huber IRLS

선택된 카메라 집합 $S$와 각 카메라의 관측 대응 $\mathcal{A}_i$를 고정했을 때, 우리가 구하려는 미지수는 강체 자세 $T = (R, t)$다. 특징점은 2D 픽셀 오차 $r_p = u - \hat{u}_i(p)$를, 모서리 선분은 검출 선분의 법선 방향 오차 $r_e = n^\top(u - \hat{u}_i(p_s))$를 잔차로 사용한다.

손 경계나 배경 선분 같은 이상치(outlier)가 전체 자세를 끌어당기는 것을 막기 위해 **Huber loss** $\rho_\tau$를 적용한다.

$$
\hat{T}_S = \arg\min_{T \in SE(3)} \sum_{i \in S} \sum_{j \in \mathcal{A}_i} a_{ij}\,\rho_\tau\big(r_{ij}(T)\big), \qquad
\rho_\tau(r) =
\begin{cases}
\frac{1}{2} r^2 & (|r| \le \tau) \\
\tau\left(|r| - \frac{\tau}{2}\right) & (|r| > \tau)
\end{cases}
$$

작은 잔차($|r| \le \tau$)에는 일반 최소제곱과 같은 2차 벌점을, 큰 잔차($|r| > \tau$)에는 1차 선형 벌점을 준다. IRLS(Iteratively Reweighted Least Squares) 단계에서는 각 잔차에 가중치 $w_j = a_j \min(1, \tau / |r_j|)$를 부여한다. 다만 강건 손실도 여러 개의 거짓 선분이 같은 방향으로 일관되게 나타나는 경우까지 막아주지는 못한다.

---

## 3. $SE(3)$ 증분과 Jacobian 유도

회전행렬 $R$은 직교 제약이 있어 일반 벡터처럼 단순 덧셈할 수 없다. 따라서 작은 회전 벡터 $\delta\theta \in \mathbb{R}^3$에 대해 왜대칭 행렬 $[\delta\theta]_\times$의 지수 사상 $E = \exp([\delta\theta]_\times) \approx I + [\delta\theta]_\times$를 곱해 자세를 갱신한다. ([통합 참고문헌](REFERENCES.md) · Solà 2017, Modern Robotics 3.2.2)

QuadPose 코드베이스에는 **운영 구현**과 **초기 연구 구현** 두 가지 갱신 규약이 있으며, 각 구현 내부에서 부호와 회전 중심이 일관되게 맞춰져 있다.

### A. 현재 Studio 운영 구현 (`rig/silhouette_pose.py` · `pose_step`)

물체 중심을 기준으로 회전시키고 기준 좌표계의 병진을 더한다.

$$
R' = \exp([\delta\theta]_\times)\, R, \qquad t' = t + \delta t
$$

물체 점 $p$의 기준 좌표계 위치는 $Y = Rp + t$이므로, 미소 증분 $(\delta\theta, \delta t)$에 의한 1차 변화는 다음과 같다.

$$
\delta Y = [\delta\theta]_\times (Rp) + \delta t = -[Rp]_\times \delta\theta + \delta t
$$

여기서 외적의 반대칭성 $a \times b = -b \times a$를 사용해 $-[Rp]_\times \delta\theta$로 정리했다. 회전의 레버암(lever arm)은 물체 중심에서 잰 $Rp$다. 카메라 $i$ 좌표계 $X_i = R_i^c(Y - C_i)$의 미소 변화는 $\delta X_i = R_i^c(-[Rp]_\times \delta\theta + \delta t)$이고, 투영 함수 $\pi_i$의 미분 $D\pi_i = \frac{\partial \pi_i}{\partial X_i}$를 연쇄 법칙으로 곱하면 예측 픽셀의 Jacobian을 얻는다.

$$
J_p = D\pi_i\, R_i^c \begin{bmatrix} -[Rp]_\times & I \end{bmatrix}, \qquad J_e = n^\top J_p
$$

실제 코드에서는 `cv2.projectPoints`에 영 회전·영 병진을 넣어 얻은 병진 미분 열(`[:, 3:6]`)을 왜곡 포함 $D\pi_i$로 사용한다. 운영 코드는 잔차를 $r = \text{관측} - \text{예측}$으로 정의하므로 $r(T') \approx r(T) - J\delta$가 되며, Gauss–Newton 정규방정식은 다음과 같다.

$$
(J^\top W J + \Lambda)\,\delta = J^\top W r
$$

기본 다중 시점 모서리 적합은 $\tau = 3\text{ px}$, $\Lambda = 0$으로 풀고, 단안 추적이나 부분 융합(`rig/partial_observation.py`, $\tau = 2.5\text{ px}$)에서는 약한 damping $\Lambda$를 추가한다.

### B. 초기 연구 구현 (`pose/fusion.py` · `advance`)

초기 4-카메라 연구 코드는 기준 좌표계 원점 기준 좌측 섭동 $T' = \exp(\widehat{\delta\xi}) T$, 즉 $R' = E R$, $t' = E t + \delta v$를 사용한다. 이 경우 $\delta Y = -[Y]_\times \delta\omega + \delta v$가 되어 레버암이 $Y = Rp + t$가 된다. 또한 `Problem.evaluate`가 잔차를 $\text{예측} - \text{관측}$으로 쌓으므로 우변 부호가 반전된 $(J^\top W J + \lambda D)\delta\xi = -J^\top W r$를 푼다.

---

## 4. 비동기 시차에 대한 속도 보정

하드웨어 동기화가 없는 카메라 $i$의 수신 시각 $s_i$가 기준 시각 $s_{\text{ref}}$(참여 시점 중 가장 이른 수신 시각)와 $\Delta t_i = (s_i - s_{\text{ref}})\times 10^{-9}\text{ s}$만큼 다르면, 최근 선속도 $v$와 각속도 $\omega$를 이용해 각 카메라 시점의 자세를 예측한다.

$$
Q_i = \exp([\omega \Delta t_i]_\times), \qquad R(t_i) = Q_i R, \qquad t(t_i) = t + v\Delta t_i
$$

각 시점 자세에서 계산한 Jacobian의 회전 열 오른쪽에 $Q_i$를 곱해 기준 시각의 증분 $\delta\theta$로 변환한 뒤 하나의 정규방정식으로 결합한다([rig/frame_motion.py](../../rig/frame_motion.py), [rig/silhouette_pose.py](../../rig/silhouette_pose.py)).

---

## 5. 관측 가능성(Observability)과 불확실성 분석

가중 Jacobian에 단위 스케일 행렬 $D$를 곱한 $A = W^{1/2} J D = U\Sigma V^\top$를 SVD 분해하면 국소 관측 가능성을 진단할 수 있다.

- **Rank와 조건수**: 6DoF를 모두 국소적으로 결정하려면 $\operatorname{rank}(A) = 6$이어야 한다. 가장 작은 특이값 $\sigma_6$에 해당하는 우측 특이벡터는 픽셀 잔차를 거의 바꾸지 않고 물체가 움직일 수 있는 약한 자유도 방향이다. 각도(rad)와 이동(m)의 단위가 다르므로 회전 열을 물체 특성 길이(또는 고정 배율)로 스케일링해 조건수 $\kappa_2(A) = \sigma_1 / \sigma_6$를 평가한다. CAD 경로([rig/cad_motion.py](../../rig/cad_motion.py))는 회전 열을 20배 스케일한 뒤 $\kappa > 120$이면 적합을 거부한다.
- **국소 공분산과 Schur Complement**: 올바른 대응과 독립 픽셀 잡음 $\sigma_u$를 가정하면 정보행렬 $\mathcal{I} = J^\top \Sigma_u^{-1} J$의 역행렬 $\Sigma_\delta \simeq \sigma_u^2 (J^\top J)^{-1}$로 반복 측정 산포를 근사할 수 있다. 또한 회전과 병진이 결합된 Hessian $H = J^\top W J$에서 회전 성분을 제거한 병진 Schur complement는 다음과 같다.

$$
S_t = H_{tt} - H_{tr} H_{rr}^{+} H_{rt}
$$

$S_t$의 최소 고유벡터 $u$가 병진의 가장 약한 방향이다. v0.8 부분 관측 연구([rig/partial_observation.py](../../rig/partial_observation.py))는 제3시점 추가 전후의 정보비 $g_u = (u^\top S_{\text{joint}} u)/(u^\top S_{\text{pair}} u)$를 계측했으나, 오대응이나 보정 편향이 있으면 틀린 해 주변에서도 $g_u > 1$이 될 수 있음을 확인했다.

---

## 6. 대응과 자세의 교대 갱신(Alternating Refinement)

초기 자세가 조금 어긋나면 근처의 다른 평행선이 잘못 대응될 수 있다. 따라서 자세 $T$를 고정해 대응 $\mathcal{A}$를 갱신하고, 다시 $\mathcal{A}$를 고정해 $T$를 최적화하는 교대 과정을 반복한다([pose/refinement.py](../../pose/refinement.py)). 이산 할당과 연속 최적화가 결합되어 있으므로 잔차 감소만 보지 않고 관측 수 급감, 진동 여부, 반복 횟수 상한을 함께 검사한다.
