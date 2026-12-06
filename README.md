# QuadPose — 비동기 RGB 카메라를 이용한 강체 6DoF 자세 추정

컴퓨터비전 텀프로젝트 · 구현 기준 `main` [`74cafee`](https://github.com/miro-han/quadpose/commit/74cafee4d8458cea2a5807675e728bc0bf4bd592) · [수학적 모델](#iii-mathematical-formulation) · [실험 결과](#vi-experimental-results) · [연구 보고서 목차](docs/INDEX.md) · [설치 및 시연](#ix-installation-demonstration-and-reproducibility)

## I. Abstract

하드웨어 동기화가 없는 USB RGB 카메라 세 대로 손에 든 강체의 중심 위치와 물리적 방향을 어디까지 측정할 수 있는가? QuadPose는 카메라를 보정한 뒤 알려진 형상이나 영상에서 복원한 형상을 여러 영상에 투영한다. 하나의 강체 자세가 설명하는 모서리·표면점·실루엣을 찾고, 가림이 있는 시점은 제외할 수 있게 했다. 정사각형 면을 가진 상자에서는 같은 외곽을 만드는 회전이 여덟 개이므로, 영상 간 대응이 끊어지면 중심만 게시할 수 있다. 계단형 CAD 시편에서는 정상 추적이 실패할 때 학습한 물리 꼭짓점으로 자세를 다시 구한다.

검증은 세 종류다. **합성 정답(GT)** 이 있는 독립 시험 1,620프레임에서 교차 시점 검증은 전체 시점 적합의 오답 측정 150건을 0건으로 줄였고 추적 성공률은 85.93%에서 70.74%로 낮아졌다. **실물 녹화 재처리**에서는 계단형 시편의 인과적 재생 299프레임에서 특징점 재획득을 더하자 최장 공백이 1.785초에서 0.373초로 줄었다. **실제 라이브 계측**에서는 같은 장면에서도 카메라 수신률, 유효 자세 게시율, 게시 지연이 서로 다른 양임을 확인했다. 실물에서 입증한 성과는 지정된 장면의 추적 연속성·반복 정밀도·운영 동작까지이며, 외부 계측기 기준의 절대 6DoF 정확도는 미검증이다. [합성 시험](evaluation/pose_benchmark/results/primary/summary.csv) · [CAD 녹화 평가](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) · [라이브 계측](docs/research/v0.5/2026-12-03_studio_live_pose_assist_KO.md)

## II. Research Problem and Motivation

한 시점에 보이는 선분의 끝은 물체의 꼭짓점일 수도, 손이 모서리를 가린 경계일 수도 있다. 같은 영상에서 픽셀 오차가 작다는 사실만으로는 어느 쪽인지 결정하기 어렵다. 연구 목표는 시점·시간·형상 제약을 이용하여 **관측이 지지하는 자유도만** 측정하고, 각 결과를 원본 영상까지 거슬러 확인하는 것이다.

| 관측 조건 | 추정에 미치는 영향 |
|---|---|
| 부분 가림과 완전 가림 | 손에 잘린 모서리는 일부 법선 정보를 남긴다. 한 카메라가 물체를 완전히 잃으면 다른 두 시점으로 검증할 수 있다. 모든 유효 시점이 사라진 구간은 영상만으로 측정할 수 없다. |
| 회전 대칭성과 복합 회전 | 정사각형 면의 앞뒤나 축의 부호를 바꿔도 같은 외곽이 나온다. 여러 축으로 돌다 추적점이 사라지면 중심이 복귀해도 처음의 물리 축을 이어 붙일 근거가 사라진다. |
| 보정 오차와 시간 불일치 | 초점거리·기선·외부 회전 오차는 시점마다 다른 방향의 재투영 편향을 만든다. 움직이는 시편은 정확히 보정한 카메라에서도 서로 다른 시각에 다른 자세로 보인다. |
| 오대응과 퇴화 | 손 경계나 평행선이 실제 물체 선처럼 선택될 수 있다. 한 방향의 모서리만 남거나 두 시선이 거의 평행하면 깊이와 일부 회전에 대한 민감도가 작아진다. |
| 연산과 대역폭 | 웹캠 세 대의 USB 수신, 디코딩, 녹화와 재검출이 같은 호스트 자원을 쓴다. 카메라 요청 FPS만으로 새 6DoF 측정의 주기나 지연을 예측할 수 없다. |

초기 4시점 연구는 알고리즘의 실패를 통제하기 위한 합성 배치였다. 실물 연구 장비는 SILUNA Q-26-1080P 세 대, 대표 입력은 1280×720이다. 시편은 주로 100×100×50 mm 직육면체와 계단형 물체였다. 임의 형상과 조명에서의 일반화, 정밀 모션캡처 장비와의 동등성은 별도의 검증 질문이다. [합성 배치와 결함 설계](docs/research/v0.2/2026-11-26_phase2_synthetic_fusion_KO.md) · [실물 장비·보정·시차 계측](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md)

## III. Mathematical Formulation

### 1. 좌표계와 왜곡 투영

물체 좌표의 점을 $p$, 기준계에서의 물체 중심을 $t$, 물체 축을 기준계로 보내는 능동 회전을 $R$이라 한다. 기준계에서 카메라 $i$의 중심은 $C_i$, 기준계에서 그 카메라의 광학축으로 보내는 회전은 $R_i^c$다.

$$
R^\top R=I,\quad \det R=1,\quad
T=\begin{bmatrix}R&t\\0&1\end{bmatrix}\in SE(3),\qquad
Y=Rp+t,\quad X_i=R_i^c(Y-C_i).
$$

Studio는 CAM 01 광학 좌표계(오른쪽·아래·전방)를 기준으로 삼는다. 보정 파일의 외부 병진이 $b_i$이면 $C_i=-(R_i^c)^\top b_i$다. CAM 02·03만 참여해도 기준계는 같다. 계산은 m·rad, 기록과 표시에는 mm·°를 쓴다. 그래프의 FRD는 광학 벡터 $(x,y,z)$를 $(z,x,y)$, 즉 전방·오른쪽·아래 순으로 옮긴다. 초기 합성 실험의 Z-up 세계축과 구분된다. [보정값에서 카메라 구성](rig/live_cuboid.py) · [광학축·쿼터니언·FRD 변환](rig/take_coordinates.py)

$X_i=(X,Y_c,Z)$, $Z>0$에 대해 $x=X/Z$, $y=Y_c/Z$, $q=x^2+y^2$로 둔다. 체커보드 보정의 일반적인 5계수 OpenCV 모델에서 방사 왜곡 계수는 $k_1,k_2,k_3$, 접선 왜곡 계수는 $p_1,p_2$다.

$$
\begin{aligned}
g&=1+k_1q+k_2q^2+k_3q^3,\\
x_d&=xg+2p_1xy+p_2(q+2x^2),\\
y_d&=yg+p_1(q+2y^2)+2p_2xy,\\
\hat u_i(p)&=\pi_i(X_i)=(f_{xi}x_d+c_{xi},\,f_{yi}y_d+c_{yi})^\top .
\end{aligned}
$$

이 식은 실측 모델점을 원본 픽셀에 겹치는 데 쓰인다. Studio는 슬롯별 내부행렬 $K_i$와 저장된 왜곡계수 $D_i$를 `projectPoints`에 전달한다. 초기 연구용 `pose/fusion.py`의 입력은 왜곡을 제거한 $K_i$ 픽셀이므로 그 경로의 투영식에는 왜곡을 다시 적용하지 않는다. [보정](rig/box_pair.py) · [운영 투영](rig/silhouette_pose.py) · [연구용 투영](pose/fusion.py)

### 2. 관측과 다중 시점 목적함수

특징점은 두 픽셀 좌표를, 직선은 주로 법선 방향 한 성분을 제약한다. 모델 모서리의 두 끝 $p_a,p_b$ 사이 표본을 $p_s=(1-s)p_a+sp_b$라 하자. 관측 픽셀 $u$, 단위 법선 $n$, 전경 픽셀 집합 $M$의 방향별 최외곽 $h_M(n)=\max_{u\in M}n^\top u$를 쓰면 세 잔차를 다음처럼 표현할 수 있다.

$$
r_p=u-\hat u_i(p),\qquad
r_e=n^\top(u-\hat u_i(p_s)),\qquad
r_h=h_M(n)-\max_{p\in V} n^\top\hat u_i(p).
$$

직육면체는 보이는 물리 모서리당 내부 11점을 투영해 법선상의 Canny·Sobel 응답을 찾는다. 서브픽셀 경로는 이웃 세 점의 그래디언트 정점으로 보간하고 원본 px로 환산한다. 외곽 초기 적합은 꼭짓점 집합 $V$의 24방향 지지값을 쓴다. 표면점 KLT 적합은 축소 영상의 점 좌표와 같은 척도로 투영과 Jacobian을 변환한다. 초기 연구 추정기는 관측 선의 지지 직선에 **모델 끝점**을 투영했다. 가림으로 잘린 영상 끝점을 3D 꼭짓점으로 고정할 필요가 없는 이유다. [모서리와 외곽](rig/silhouette_pose.py) · [표면점](rig/surface_pose.py) · [초기 점·선 대응](pose/fusion.py)

$$
\hat T_S=\underset{T}{\arg\min}\ \sum_{i\in S}\sum_{j\in\mathcal A_i}
a_{ij}\,\rho_\tau(r_{ij}(T)),\qquad
\rho_\tau(r)=
\begin{cases}
r^2/2 & |r|\le\tau,\\
\tau(|r|-\tau/2) & |r|>\tau .
\end{cases}
$$

선택한 카메라 집합 $S$와 현재 대응 $\mathcal A_i$를 고정한 **국소 기하 적합**이다. $a_{ij}$는 관측 가중치다. 여러 점의 3D 위치를 독립적으로 풀면 길이·직각을 다시 강제해야 한다. 공통 $R,t$로 풀면 한 시점에만 보이는 모서리도 강체 치수를 유지하며 해에 기여한다. 실제 코드는 후보 생성, 강건 적합, 지지 검사로 나뉜다. 외곽 시드의 단계 승인 비용, CAD의 렌더링 IoU, 학습 특징점의 신뢰도는 각 경로에 따로 정의된다. [공동 적합](pose/fusion.py) · [운영 후보 검증](rig/frame_detector.py) · [외곽 시드 승인](rig/silhouette_pose.py)

### 3. 운영 자세 증분과 Gauss–Newton

`pose_step`은 물체 중심을 기준으로 회전시키고 기준계의 병진을 더한다. $[a]_\times b=a\times b$, $E=\exp([\delta\theta]_\times)$로 두면

$$
R'=ER,\quad t'=t+\delta t,\qquad
\delta X_i=R_i^c\big(-[Rp]_\times\delta\theta+\delta t\big),\qquad
J_p=D\pi_i\,R_i^c\begin{bmatrix}-[Rp]_\times&I\end{bmatrix},\quad J_e=n^\top J_p .
$$

$J$는 **예측 픽셀의 미분**이다. $D\pi_i$는 광학 좌표에 대한 왜곡 투영의 미분으로, 영 회전·영 병진에서 `projectPoints`가 반환한 카메라 병진 열 `[:, 3:6]`을 쓴다. $a=n^\top D\pi_i R_i^c$이면 구현의 한 행은 $[(Rp\times a^\top)^\top,\ a]$다. 이 식에서 회전 레버암은 물체 중심에서 잰 $Rp$다. [`camera_points`, `image_jacobian`, `pose_step`](rig/silhouette_pose.py)

$$
r(T')\simeq r(T)-J\delta,\qquad
w_j=a_j\min(1,\tau/|r_j|),\qquad
(J^\top WJ+\Lambda)\delta=J^\top Wr .
$$

IRLS는 작은 잔차에 원래 가중치를 유지하고 큰 잔차의 영향을 제한한다($r_j=0$이면 $w_j=a_j$). 운영 모서리 적합은 $\tau=3$ px로 행에 $\sqrt{w_j}$를 곱해 `lstsq`를 푼다. 기본 다중 시점 모서리 단계는 $\Lambda=0$, 단안은 약한 정규화 행을 추가한다. 부분 융합은 $\tau=2.5$ px와 별도 damping을 쓴다. **초기 가이드의 좌측 섭동**을 쓰는 연구 코드 `advance`는 $R'=ER,\ t'=Et+\delta v$다. 따라서 회전 열의 레버암은 $Rp+t$이며, `Problem.evaluate`는 `예측 − 관측`을 쌓아 우변이 $-J^\top Wr$가 된다. 두 구현의 부호와 회전 중심은 각각의 갱신식 안에서 일치한다. [운영 최소제곱](rig/silhouette_pose.py) · [부분 융합](rig/partial_observation.py) · [초기 코드](pose/fusion.py) · [초기 유도](docs/guide/07_POSE_ESTIMATION.md)

### 4. 관측 가능성, 대칭, 시점 선택

$$
A=W^{1/2}JD=U\Sigma V^\top,\qquad
\operatorname{rank}(A)=6,\qquad
\kappa_2(A)=\sigma_1/\sigma_6 .
$$

여섯 독립 방향을 국소적으로 관측하려면 rank 6이 필요하다. 작은 $\sigma_6$에 대응하는 오른쪽 특이벡터는 픽셀을 거의 바꾸지 않고 움직일 수 있는 자세 방향이다. $D$는 rad와 m 열의 척도를 맞춘다. 운영 `fit_edges`는 표본 수와 원 Jacobian의 rank를 검사한다. CAD는 회전 열을 20배 한 Jacobian에서 $\kappa>120$이면 적합을 거부한다. 부분 융합은 물체 대각 길이의 역수로 회전 열을 스케일하고 Hessian 조건수를 검사한다. 서로 다른 척도의 조건수를 공통 신뢰도로 읽을 수 없고, rank 6이어도 잘못된 대응일 수 있다. [운영 모서리](rig/silhouette_pose.py) · [CAD 검사](rig/cad_motion.py) · [부분 융합 진단](rig/partial_observation.py) · [rank 6 오답 사례](docs/research/v0.3/2026-11-26_phase4_failure_analysis_KO.md)

$$
G=\{S\in SO(3):SV=V\},\qquad
d_G(R_a,R_b)=\min_{S\in G}\cos^{-1}\!\left(\frac{\operatorname{tr}(R_a^\top R_b S)-1}{2}\right).
$$

100×100×50 mm 상자의 $G$에는 정사각형 면 두 축의 교환과 부호 변경에서 얻는 정회전 8개가 있다. $R$과 $RS$는 같은 외곽을 낸다. 쌍 사이의 **형상 합의**에는 $d_G$를 쓰지만, 연속 **물리 방향**에는 같은 표면점의 광류·외관 대응이 필요하다. 최초에는 CAM 01 축에 가까운 대칭 대표를 기준으로 잡고, 이후 각 대표의 투영과 시간 추적점을 비교한다. 방향을 재식별할 수 없으면 위치만 기록한다. [대칭 생성·라벨 선택·위치 전용 출력](rig/frame_motion.py)

4시점 연구에서는 한 대씩 제외한 4개 자세 $T_{-i}$를 만든 뒤, 각 자세를 모든 시점 $j$에 투영한 잔차 행렬 $e_{ij}$와 지지 수를 평가했다. 적합에 쓰지 않은 시점의 오차는 자기 관측만 잘 설명하는 오답을 찾는 단서다. 공유 prior와 겹치는 시점 때문에 가설들은 통계적으로 독립이지 않다. Studio의 3시점 직육면체 경로는 가능한 2시점 쌍에서 시선 교차각 5°–175°, 여러 방향의 모서리 지지, 필요시 신선한 KLT·배경 모순을 검사한다. 후보끼리 중심 15 mm와 대칭 고려 20° 이내의 합의 수를 우선하고, 지지 점수가 비슷한 상충 후보는 보류한다. [연구용 교차 평가](pose/hypotheses.py) · [운영 쌍 선택](rig/frame_motion.py) · [가용 시점 선택](capture/live_board.py)

### 5. 영상 추적과 비동기 관측

$$
\begin{aligned}
\hat d&=\underset{d}{\arg\min}\sum_{x\in\Omega}
\big(I_{k+1}(x+d)-I_k(x)\big)^2,\\
\Delta t_i&=(s_i-s_\mathrm{ref})\,10^{-9},\qquad Q_i=\exp([\omega\Delta t_i]_\times),\\
R(t_i)&=Q_iR,\qquad t(t_i)=t+v\Delta t_i .
\end{aligned}
$$

첫 식은 KLT가 패치 $\Omega$의 밝기가 유지된다는 가정 아래 변위 $d$를 구하는 원리다. 카메라별 피라미드 LK는 중간 수신 프레임을 따라가며 왕복 오차 1.5 px 미만(축소 영상), 영상 범위와 점들의 분포를 검사한다. 두 번째 식에서 $s_i$는 호스트 단조 시계의 ns, $v,\omega$는 기준계의 m/s·rad/s다. 직육면체의 속도 보정 모서리 적합은 참여 시점 중 **가장 이른 수신 시각**을 기준으로 한다. 각 시점 자세에서 얻은 Jacobian의 회전 열에는 오른쪽에 $Q_i$를 곱해 기준 시각의 증분으로 되돌린다. `_refine_async_fit`은 시차·운동 문턱을 넘을 때만 재적합하고 실패하면 원래 후보를 쓴다. 부분 융합은 정상 쌍의 이른 시각을 써 제외 영상의 $\Delta t_i$가 음수일 수도 있다. **주 측정 CSV의 행 시각**은 사용 슬롯 중 **번호가 가장 작은 카메라**의 수신 시각을 녹화 시작 기준 초로 나타낸다. CAD·Vision은 공급된 슬롯의 최종 수신 시각으로 내부 추적 상태를 관리하며, 픽셀 투영에 이 속도 보정식을 적용하지 않는다. [KLT](rig/frame_flow.py) · [시차 보정](rig/frame_motion.py) · [회전 열 변환](rig/silhouette_pose.py) · [행 시각](rig/tracking_core.py)

직육면체의 선택형 **비동기 보조 융합**은 별도 추정기다. 카메라별 단안 자세 이력에서 이미 수신한 앞뒤 표본으로 공통 시각을 끼울 수 있을 때 병진은 선형, 회전은 상대 회전의 로그를 따라 보간한다. 적어도 두 시점이 같은 중심·방향을 지지해야 한다. 시선 방향 깊이의 가중치를 줄여 병진을 결합하고, 가중 회전행렬 합을 SVD로 $SO(3)$에 투영한다. 인계는 주 추정과 대칭을 맞춘 마지막 합의로부터 0.5초 이내이고, 후보의 나이와 게시 시각의 단조 증가 조건을 만족할 때만 허용한다. 보조 행의 시각은 융합 목표 시각이며, 카메라별 보간 앞뒤 프레임을 기록한다. [보간·융합](rig/async_pose/fusion.py) · [인계 조건](rig/pose_handover.py)

### 6. 국소 불확실성과 제3시점의 정보량

$$
\mathcal I=J^\top\Sigma_u^{-1}J,\qquad
\Sigma_{\delta}\simeq\mathcal I^{-1},\qquad
\Sigma_u=\sigma_u^2 I\ \Longrightarrow\
\Sigma_{\delta}\simeq\sigma_u^2(J^\top J)^{-1}.
$$

고정된 올바른 대응, 국소 선형성, 독립 픽셀 잡음과 여섯 독립 자세 방향을 가정한 Fisher 정보 및 Gauss–Newton 공분산 근사다. 녹화 `153653`의 3시점 모서리 법선 238표본, 잔차 표준편차 1.33 px에서 각 축 분산 합의 제곱근으로 예측한 산포는 위치 0.214 mm·회전 0.329°였다. 같은 보고서의 정지 산포는 0.282 mm·0.334°였다. 이는 반복 측정의 규모를 해석하는 계산이며, 보정 편향을 포함한 절대 오차의 상한이 아니다. [법선 Jacobian](rig/silhouette_pose.py) · [계측 조건·축별 수치](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md)

$$
[A_r\ A_t]=W^{1/2}J,\quad H=J^\top WJ,\qquad
S_t=A_t^\top(I-A_r A_r^+)A_t
=H_{tt}-H_{tr}H_{rr}^{+}H_{rt},\qquad
g_u=\frac{u^\top S_{\rm joint}u}{u^\top S_{\rm pair}u}.
$$

회전도 미지수이므로 병진 열에서 회전 열공간으로 설명되는 성분을 먼저 제거한다. 이 Schur complement의 두 시점 최소 고유벡터 $u$가 병진의 약한 방향이다. 부분 융합은 제3시점 표본 추가 전후의 $g_u$를 기록한다. $g_u>1$은 **채택한 대응 주위**에서 곡률이 커졌다는 뜻이다. 가림 경계를 물체 에지로 지정하거나 카메라 보정에 편향이 있으면 틀린 해 주변에서도 이 값이 커진다. [`marginal_translation`과 정보비 계산](rig/partial_observation.py) · [GT 대조](docs/data/partial_observation/synthetic_summary.csv)

부분 융합은 대응이 바뀌면 비용 감소를 비교할 수 없다는 점도 반영했다. 물리 모서리 ID·표본 위치·법선을 고정하고 병진 3 mm·회전 2° 이내의 증분을 시험한다. 공동 Huber 비용과 제3시점 비용이 모두 감소해야 하며, 원래 쌍의 모서리 지지와 배경, 제외 시점의 같은 표본을 다시 검사한다. 이 검사를 통과해도 잘못된 평행 경계가 반복해서 지지될 수 있다. [고정 대응과 사후 검사](rig/partial_observation.py)

### 7. CAD, Visual Hull, 물리 특징점 재획득

$$
\mathcal V=\{Y:\ Z_i(Y)>0,\ \pi_i(R_i^c(Y-C_i))\in M_i\ \text{for all }i\},\qquad
\operatorname{IoU}(B,M)=\frac{|B\cap M|}{|B\cup M|}.
$$

**Vision**은 세 전경 마스크 $M_i$의 역투영 교집합 $\mathcal V$를 복셀화한 뒤 그 형상을 고정한다. 추적 잔차는 관측 볼록 외곽과 모델 극점의 32방향 지지함수 차이다. **CAD**는 STEP에서 가져온 삼각형 메시를 투영해 렌더 마스크 $B$를 만든다. 앞·뒷면 삼각형 사이의 가시 경계 표본에서 관측 마스크의 부호 거리장 $d_M$을 읽고, 마스크 픽셀 크기 $s_{\rm px}$에 대해 $r=-s_{\rm px}d_M$를 원본 px로 맞춘다. 거리장 기울기가 Jacobian의 영상 방향을 정한다. IoU와 오목부가 실제로 비어 보이는지도 검사한다. 두 표현은 같은 바깥선을 설명하면서 구멍의 깊이에 대해서는 다른 예측을 낼 수 있다. [복셀 교집합](rig/vision_shape.py) · [Vision 잔차](rig/vision_motion.py) · [CAD 경계·개구부 검사](rig/cad_motion.py)

$$
\begin{aligned}
P_{ij}(x)&=\operatorname{softmax}_x H_{ij}(x),\qquad
\bar x_{ij}=\sum_x P_{ij}(x)x,\qquad c_{ij}=\operatorname{sigmoid}(z_{ij}),\\
\hat T&=\underset{T}{\arg\min}\sum_{(i,j)\in\mathcal K} c_{ij}\,
\rho_\tau\!\left(\lVert u_{ij}-\pi_i(R_i^c(Rp_j+t-C_i))\rVert_2\right).
\end{aligned}
$$

Track B는 합성 데이터로 학습한 ResNet-18에 업샘플링·skip connection을 붙여 192×192 ROI에서 CAD 물리 꼭짓점 20개의 48×48 히트맵 $H$와 가시성 logit $z$를 낸다. 기대 좌표 $\bar x$를 원본 픽셀 $u$로 되돌리고 가시성으로 점을 선별한다. 카메라별 RANSAC PnP(EPnP·SQPnP) 후보를 CAM 01로 옮겨 다중 시점 지지로 순위를 매긴다. 상위 후보의 인라이어 $\mathcal K$에서 신뢰도(하한 적용)와 Huber 가중 최소제곱으로 재투영 오차를 줄인다. 운영 경로는 `CadMotion.measure`가 실패할 때 호출하며, 최종 후보는 두 시점 이상에서 CAD 실루엣 IoU ≥ 0.70을 통과해야 한다. [검출기](learning/detector.py) · [PnP·다중 시점 개선](learning/pose_solver.py) · [재획득·검증](rig/cad_keypoint_assist.py)

## IV. Research Hypotheses and Iterative Validation

v0.1–v0.8은 연구 기록에 소급해 붙인 마일스톤이다. 아래에서 **문제·가설**은 비교를 시작한 이유, **방법·증거**는 실제 판별에 쓴 관측, **판정·수정**은 다음 설계에서 달라진 점을 뜻한다. [스냅샷과 보고서의 대응](docs/INDEX.md)

### 분할과 독립 특징 복원만으로 충분한가? (v0.1–v0.2)

| 문제와 가설 | 방법과 증거 | 판정과 후속 수정 |
|---|---|---|
| **v0.1 · 전경에서 물리 경계 찾기.** 마스크 안에서 길고 강한 선을 고르면 같은 물체의 모서리를 식별할 수 있는가? | 두 실물 클립에서 ROI·길이·Canny 지지로 LSD 후보를 골랐다. 동시 촬영 쌍은 확인되지 않았다. 후속 11번 프레임의 97개 선분 중 37개와 교점 7개가 남았으나 물리 ID는 미할당이었다. | **관측 생성에 채택.** 잘린 끝점과 손 경계가 함께 남으므로 마스크 단독으로 6DoF를 확정할 근거가 부족했다. 다음 단계에서 보정과 모델 재투영을 도입했다. [초기 비교](docs/research/v0.1/2026-11-26_canny_lsd_comparison_KO.md) · [프레임 관측 JSON](perception/observations/sample11/observations.json) |
| **v0.2 · 추정할 미지수 선택.** 대응마다 독립 3D 점·직선을 복원하는 대신, 모든 관측을 하나의 강체 자세로 설명할 수 있는가? | 두 영상선의 역투영 평면은 오대응이어도 교선을 만들 수 있다. 알려진 치수·직각을 고정하고 점·선의 투영을 공동 적합했다. 7종 결함 활성 483프레임에서 전체 적합은 3.85 mm·2.21° RMSE, 최적 3시점 적합은 2.00 mm·0.77°였다. | **공동 자세를 기본 미지수로 채택.** 삼각측량은 초기 중심 후보와 독립 재투영 진단에 남겼다. 수치는 공동 적합 안의 시점 선택 비교이며, 독립 3D 복원과의 직접 우열 시험은 기록되지 않았다. [방법 비교](docs/research/v0.2/2026-11-26_algorithm_comparison_KO.md) · [융합 시험](docs/research/v0.2/2026-11-26_phase2_results_KO.md) |

### 관측을 더 모을 때와 버릴 때의 비용은 무엇인가? (v0.3–v0.4)

| 문제와 가설 | 방법과 증거 | 판정과 후속 수정 |
|---|---|---|
| **v0.3 · 모서리 ID와 오검출.** 전체 시점의 낮은 적합 잔차가 물리 대응을 보장하는가? 후보를 제외 시점에서 검사하면 잘못된 게시를 줄일 수 있는가? | 동일 자세에서 유한 선분의 거리·방향·중첩을 검사하자 B 배치의 쌍 정밀도는 68.22%→98.15%, 재현율은 74.30%→68.25%였다. 별도의 폐쇄 루프 독립 시험에서 `cross_verify`는 오답 0건을 기록했지만 재획득은 30사건 중 6건이었다. | **교차 검증은 조건부 채택.** 물리 ID 검사와 자세 검증을 구분하고 오답률과 가용성을 함께 기록했다. 실물에서는 시점 수를 고정하지 않고 남은 쌍의 합의를 검사하게 했다. [물리 ID 후검사](docs/research/v0.3/2026-11-26_physical_edge_identity_KO.md) · [독립 시험](evaluation/pose_benchmark/results/primary/summary.csv) |
| **v0.4 · 실물 한 시점 누락.** 세 대가 보정된 상태에서 한 대가 늦거나 가려져도 같은 좌표계의 측정을 이어갈 수 있는가? | 회전 녹화 `225726`의 같은 162묶음에서 카메라 한 대씩을 전 구간 제외했다. 01+02는 위치 162회·회전 158회, 02+03은 위치 161회·회전 160회였다. 한 대만 남기는 별도 조작에서는 8/8묶음을 보류했다. | **검증된 두 시점 fallback 채택.** 다음 묶음에서 세 시점을 다시 시도하고 사용 슬롯을 저장한다. 세 시점 추정치와의 차이는 방법 간 일치도로 해석했다. [카메라 쌍별 결과와 녹화 ID](docs/research/v0.4/2026-12-02_studio_two_view_fallback_KO.md) |

### 중심이 돌아온 뒤에도 회전이 비는 이유는 무엇인가? (v0.5)

| 문제와 가설 | 방법과 증거 | 판정과 후속 수정 |
|---|---|---|
| **물리점의 재등록.** 복합 회전 공백은 잘못된 초기 표면점이 반복 등록되며 증폭된 결과인가? | 같은 76묶음에서 초기 X회전에 ±6°를 주어도 회전 출력은 모두 14회였다. CAM 01·03에서 삼각측량한 점을 CAM 02에 투영했을 때 나머지 다섯 장면 17점에서도 같은 방향의 편차가 남았다. 임시 수직 보상으로 회전 출력이 65회가 됐다. | **초기 오차 누적만으로 설명하는 가설 기각.** 시간 추적점의 모델 재투영과 카메라 간 보정을 함께 검사한다. 한 보정 세트에서 시험한 +18.5 px를 다른 촬영의 상수로 채택할 근거는 없었다. [진단](docs/research/v0.5/2026-12-03_studio_feature_point_propagation_KO.md) · [수동 점·측정 CSV](docs/figures/compound-seeds-112756/evidence.zip) |
| **비동기 단안 자세의 역할.** 독립 카메라의 자세를 공통 시각에 융합하면 주 추정기를 대체하거나 짧은 공백을 메울 수 있는가? | 12개 녹화의 4,413회 조회에서 단독 비동기 회전은 995회, 주 추정은 3,937회였다. 최근 합의에 따른 인계는 16회를 추가했다. 두 독립 라벨이 약 180° 다른 사례도 있었다. | **단기 보조로 조건부 채택.** 정상 출력은 주 추정기가 맡고, 대칭 대표·시각·중심을 맞춘 뒤에만 인계한다. 보조가 낸 값을 주 추정기의 다음 특징점으로 재등록하지 않는다. [구간별 집계·입력·재현](docs/research/v0.5/2026-12-03_studio_async_fusion_decision_KO.md) |

### 형상 정보와 학습은 어디에 필요한가? (v0.6)

| 문제와 가설 | 방법과 증거 | 판정과 후속 수정 |
|---|---|---|
| **비볼록 시편.** 세 영상의 바깥선을 정밀하게 찾으면 설계 형상까지 복원되는가? | 정지한 계단형 시편을 여섯 번 복원해 수동 외곽과 STEP 체적으로 채점했다. 마스크 외곽 IoU가 모든 카메라에서 0.96을 넘었지만 자동 메시 체적은 설계보다 89.2–90.5% 컸다. 수동 외곽을 넣어도 과대 복원이 지속됐다. | **실루엣으로 숨은 오목부의 깊이까지 복원한다는 가설 기각.** 미지 형상은 초기 Visual Hull을 고정한 상대 자세, 설계가 있는 시편은 개구부를 표현하는 CAD 메시로 나눴다. [마스크·형상 감사](docs/research/v0.6/2026-12-03_studio_motion_shape_audit_KO.md) · [STEP 정합](docs/research/v0.6/2026-12-03_studio_cad_tracking_KO.md) |
| **CAD 재획득.** 손에 합쳐진 실루엣으로 국소 추적이 끊겨도 서로 다른 면의 물리 꼭짓점으로 자세를 다시 찾을 수 있는가? | 같은 PnP 후단에서 KLT와 ResNet-18 특징점을 비교했다. 합성 45° 점프에서 3시점 KLT의 재획득률은 0%였다. 실물 인과적 재생에서 KLT 보조의 최장 공백은 1.722초, 학습 특징점 보조는 0.373초였다. | **CAD 실패 시에만 학습 보조 채택.** 히트맵과 가시성만 학습하고 강체 자세와 게시 여부는 다중 시점 기하로 결정한다. 독립 LAB 마스크 검증도 조명 변화에서 정상 후보를 거부했다. [폐쇄 루프·실물 비교](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) |

### 카메라별 시차와 가려진 제3시점은 어떻게 다뤄야 하는가? (v0.7–v0.8)

| 문제와 가설 | 방법과 증거 | 판정과 후속 수정 |
|---|---|---|
| **v0.7 · 동적 시차.** 묶음의 시간 창을 넓히거나, 각 영상 수신 시각으로 모델을 이동시키면 잔차가 줄어드는가? | `153653`의 능동 운동 380표본에서 미보정 픽셀 변위 불일치 p95는 11.98 px였다. 실측 보정을 사용한 합성 40회에서 속도 보정·서브픽셀 적합이 위치 RMSE를 3.908→1.513 mm로 줄였다. 단순 40→58 ms 창 확대는 세 시점 비율을 늘렸지만 표면점 적합을 줄였다. | **속도 보정 채택, 일괄 창 확대 기각.** 온라인은 수신 시각과 관측만 이용하고, 미래 영상에 의한 재검증은 별도 오프라인 복원기로 옮겼다. 실영상만으로 행 판독 시간을 추정하는 제안도 보류했다. [하드웨어 연구 5–6절](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md) |
| **v0.8 · 가려진 제3시점.** 두 시점으로 자세를 확정한 후 제외 영상의 일부 에지를 더하면 약한 병진 방향의 **실제 GT 오차**도 줄어드는가? | 같은 입력에 Proximity(근접), Geometric(방향·극성·분포), Photometric(명암·색도 추가)을 적용했다. 블러·잡음에서 Geometric의 국소 정보비 중앙값은 1.132였지만 약한 방향의 경험 분산은 1.36→1.39 mm²였다. 1.51 mm 외부 보정 교란에서는 정보량이 늘어난 채택 41회 중 9회의 GT 병진 오차가 커졌다. | **기본 적용 기각.** 편향된 투영이나 여러 표본이 공유하는 가림 경계는 곡률을 키우면서 해를 잘못된 방향으로 당긴다. 세 변형은 비교용으로 제공하고, 보정된 출력과 다음 프레임의 prior·속도·축 라벨을 분리했다. [최종 판정](docs/research/v0.8/2026-12-04_partial_observation_fusion_KO.md) · [시행별 GT](docs/data/partial_observation/synthetic.csv) |

## V. Final System Architecture and Engineering Decisions

```mermaid
flowchart TD
    A["USB RGB 3대 · 호스트 수신 시각"] --> B["체커보드 보정 · 슬롯별 프레임 이력"]
    A --> V["원본 AVI · 카메라별 타임스탬프"]
    B --> C["인과적 프레임 선택 · 3시점 우선 / 2시점 후보"]
    C --> D{"시편의 형상 정보"}
    D --> E["직육면체 · 모서리와 표면점 정합"]
    D --> F["CAD · STEP 메시 경계와 실루엣"]
    D --> G["Vision · 초기 Visual Hull과 외곽"]
    B --> H["직육면체 선택 기능 · 비동기 단안 추적과 융합"]
    E --> P["게시 판단 · 주 측정 / 보조 / 위치만 / 공백"]
    E --> I["실험용 · 제외 시점 부분 모서리 보정"]
    H --> P
    I --> P
    F --> P
    F -->|추적 실패| K["CAD 물리 꼭짓점 · PnP와 실루엣 재검증"]
    K --> P
    G --> P
    P --> R["자세 CSV · 사용 시점과 측정 출처"]
    V --> T["수신 순서 재생 · 공통 Tracking Core"]
    T --> C
    V --> O["직육면체 오프라인 궤적 재구성"]
    B --> O
    O --> L["촬영 결과 · 원본 영상과 같은 시점에서 분석"]
    R --> L
```

**프레임 선택.** 카메라별 최근 이력에서 아직 소비하지 않았고 도착한 지 350 ms 미만인 영상만 사용한다. 묶음 내 수신 시차 상한은 40 ms다. 세 대는 가림에 대한 여분의 시선과 모순 검사를 제공한다. 늦은 카메라를 계속 기다리면 사용 가능한 두 영상까지 잃으므로 검증 가능한 쌍을 허용한다. 보정된 기준계가 고정돼 있어 카메라 조합이 바뀌어도 위치 기준은 이어진다. [선택 정책](capture/live_board.py) · [실물 fallback 검증](docs/research/v0.4/2026-12-02_studio_two_view_fallback_KO.md)

**형상별 추정.** 직육면체는 규격과 모서리의 직교성, CAD는 실제 경계·개구부, Vision은 관측된 시각 외곽을 제공한다. 세 경로는 서로 다른 정보를 하나의 자세에 적합한다. 엔드투엔드 자세 회귀를 채점할 독립 실물 GT가 부족한 반면, 기하 추정은 실패한 시점·방향·대응을 원본과 대조할 수 있다. Track B의 국소 재획득은 이러한 검증을 유지하면서 큰 회전 후의 공백을 줄였다. [형상 비교](docs/research/v0.6/2026-12-03_studio_vision_shape_KO.md) · [특징점 보조 평가](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md)

독립 3D 특징 복원도 실물에서 시험했다. 정지 계단형 시편의 다섯 묶음으로 만든 희소 지도를 3.4초의 별도 묶음에 투영하자, 선분 6개 중 5개와 점 후보 17개 중 11개가 세 영상에서 다시 지지됐다. 구멍의 세로변과 바깥 세로변을 잘못 연결해도 작은 선 잔차가 나왔다. 이 결과는 일부 구조를 지도화할 수 있다는 근거이며, 운동 중에는 알려진 형상의 길이·인접성을 한 자세로 묶고 독립 특징은 검증에 활용하는 설계 판단을 뒷받침한다. [정지 지도 실험](docs/research/v0.6/2026-12-03_studio_static_line_map_KO.md) · [3D 선 지도](docs/figures/static-lines-140908/wireframe.ply) · [원본 픽셀 판독점](docs/figures/static-lines-140908/check-points.json)

**출력의 근거.** 후보에 공급한 슬롯(`supplied_camera_mask`), 실제 자세 적합에 기여한 슬롯(`used_camera_mask`), CAD 재획득의 특징점 인라이어 슬롯(`keypoint_camera_mask`)과 실루엣으로 확인한 슬롯(`verified_camera_mask`)은 다를 수 있다. 검증을 통과했다는 표시는 그 카메라를 완전히 숨긴 독립 시험이라는 뜻까지 담지 않는다. 부분 보정에는 별도 `partial_camera_mask`와 표본 수가 있다. 세 부분 융합 변형은 이미 승인한 두 시점 자세를 보정하며, 오대응에 대한 v0.8의 기각 결과에 따라 재분석에서만 선택한다. 한 비트가 한 슬롯을 가리키며 3·5·6·7은 각각 01+02·01+03·02+03·세 대다. 주 경로와 최근 합의한 보조 후보만 게시하고 독립 추적 상태를 유지하므로, 한 번의 보조 오대응이 주 경로의 물리점으로 되먹임되는 것을 막는다. [측정 필드](rig/take_coordinates.py) · [녹화 결합](capture/motion_take.py) · [CAD 검증](rig/cad_keypoint_assist.py) · [보조 인계](rig/pose_handover.py)

**Presentation Consistency.** 이전 CAD 재분석은 CAM 01 프레임마다 다른 카메라의 최근접 프레임을 찾아 미래 영상도 선택할 수 있었고, 실시간과 달리 `CadMotion`을 직접 생성해 Track B를 건너뛰었다. 현재 CAD의 실시간·재분석은 같은 `create_cad_tracker`와 같은 재획득 검사를 쓴다. CAD·Vision 재생도 도착 순서로 세 시점 초기화 후 `tracking_view_sets`와 공통 Tracking Core의 `measure_candidates`를 거친다. Core는 후보 순서, `TrackingGap` 뒤 재시도, 소비한 입력과 실제 사용 슬롯을 처리한다. 측정 실패와 원본 프레임, 등록에 쓴 프레임도 추적할 수 있다. 카메라 없이 이 정책을 재생할 수 있지만, 실제 워커가 연산 중 건너뛴 입력과 호스트 부하까지 같아지는 것은 아니다. [변경 전후 차이](https://github.com/miro-han/quadpose/commit/ddc3b43c1b2cbfc52102bea85c6befbd1696121f) · [실시간](studio/stereo.py) · [재분석](studio/algorithm_variants.py) · [공통 Core](rig/tracking_core.py)

**실시간과 오프라인.** 실시간은 그때까지 수신한 영상에서 새 자세를 검증하고, 정보가 부족하면 회전 또는 전체 측정을 비운다. 직육면체 오프라인 복원은 전후 자세로 얻은 시드를 해당 구간 영상에 다시 검증하고, 시점 조합 편향과 궤적의 급변을 보정한다. 영상 지지로 회복한 `recovered_offline`과 관측 없이 양 끝 자세에서 만든 `interpolated_gap`을 구분한다. 후자는 가용성 분자에서 제외한다. [복원기](rig/offline_mocap.py) · [출처를 보존하는 CSV 도구](tools/reconstruct_offline_mocap.py)

## VI. Experimental Results

합성에서 병진 오차는 추정 중심과 GT 중심의 유클리드 거리, 회전 오차는 두 회전 사이의 최단각이다. **추적 성공률**은 지정 오차 안에서 유효하게 측정한 비율이고, **오답 측정률**의 분모는 유효 측정이다. 실물의 **6DoF 가용성**은 위치와 회전이 모두 있는 비율이다. 아래 비교는 각 행에 명시한 같은 입력·선택 정책 안에서 읽는다.

### 합성 GT를 사용한 통제 비교

| 연구 질문과 표본 | 비교 결과 | 해석과 원자료 |
|---|---|---|
| **시점 선택** · v0.2 독립 24시험 중 7종 결함 활성 각 69프레임, 총 483. 방법마다 자체 이전 자세 사용 | 전체 시점 / 최적 3시점 / 지지 시점 재적합의 위치 RMSE는 3.85 / 2.00 / 22.07 mm, 회전 RMSE는 2.21 / 0.77 / 6.56°. 유효 측정은 483 / 483 / 418회 | 보류한 프레임에서는 마지막 자세도 RMSE에 들어간다. 엄격한 재적합이 오랜 공백을 만들면 오차가 커진다. [프레임별 지표](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/pose/results/autonomous_frame_metrics.csv) |
| **물리 모서리 대응 ablation** · v0.3 개발 시드 2개 × 분절·유령선·복합 결함 × 활성 7프레임 = 방법당 42 | 기존 단일 적합 → 유한 선분 게이팅 → 1회 재할당에서 에지 ID F1은 64.94% → 69.26% → 78.43%, 자세 성공률은 66.67% → 80.95% → 85.71% | 순차적으로 요소를 더한 실험이다. 분절 통합은 참 조각을 살렸지만 다른 ID까지 묶어 전체 성공률을 71.43%로 떨어뜨린 단계도 있었다. [개발 프레임 CSV](evaluation/pose_benchmark/results/assignment/frames.csv) · [단계별 집계](evaluation/pose_benchmark/results/assignment/summary.csv) |
| **교차 시점 검증** · v0.3 독립 3배치 × 15조건 × 2시드, 1,620프레임. 성공 문턱 20 mm·8° | 전체 시점은 1,542건 게시 중 오답 150건(9.73%), 교차 검증·제거는 1,146건 중 0건. 전체 성공률은 85.93% → 70.74%, 결함 후 3연속 정상 재획득은 18/30 → 6/30 | 잘못된 게시를 피하는 정책이 관측 회복 뒤의 재시작까지 보장하지 않는다. [주 시험 프레임](evaluation/pose_benchmark/results/primary/frames.csv) · [사건별 재획득](evaluation/pose_benchmark/results/primary/recovery.csv) |
| **비동기 보정** · v0.7 실측 보정, 시차 0/16/31 ms, 블러 18 ms, 행 판독 22 ms를 넣은 합성 40회 | 동기 글로벌셔터 참고군 / 미보정 / 속도 보정+서브픽셀의 위치 RMSE는 0.823 / 3.908 / 1.513 mm, 회전 RMSE는 0.413 / 1.758 / 1.092° | 주입한 센서 조건을 아는 시험이다. 보고서는 두 변경의 결합 효과를 제시한다. 이 40회의 개별 출력 파일은 공개 스냅샷에서 확인되지 않는다. [실험 설정·결과표 5.2](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md) |
| **CAD 특징점과 실루엣 검증** · 보지 않은 배경·궤적 8개 × 25프레임, 첫 프레임 초기화 후 폐쇄 루프. 손 가림·45° 급회전 포함 | 3시점 특징점 단독 → 추정 LAB 마스크 검증으로 오답 측정률 26.0% → 4.5%, 성공률 69.8% → 32.8%. 정답 마스크를 제공한 참고군은 각각 17.8%, 69.8% | 물리점을 찾아도 조명 변화로 마스크가 무너지면 참 후보까지 탈락한다. 합성 학습은 4,217 ROI, 검증은 472 ROI였다. [평가표·데이터 분할](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) · [당시 평가·JSON 생성 코드](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/experiments/track_b/hybrid_eval_and_figures.py) |

![손 가림 합성 B 배치에서 에지 ID 후검사 강도에 따른 카메라 쌍 정밀도와 재현율](docs/guide/assets/phase3_pr.svg)

B 배치(3시드 × 28프레임)의 같은 자세에 후검사만 적용했다. 카메라 쌍의 정답 수/주장 수는 983/1,441에서 적합 내 검사 903/920, 대상 카메라 제외 검사 847/857로 바뀌었다. 정밀도는 올랐지만 실제 검출된 쌍의 재현율은 74.30% → 68.25% → 64.02%로 낮아졌다. 이 그림은 물리 ID 주장에 대한 평가다. [프레임별 ID 검증 원자료](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/evaluation/edge_identity/results/validation_frames.csv)

### Partial Fusion의 GT 오차와 실패 조건

11조건 × 5방법 × 조건당 60회 = 3,300행이다. 같은 시드·GT·초기 자세·영상을 짝지어 비교했고, GT 근처에서 시작한 국소 보정이 거절되면 정상 두 시점 자세를 반환했다. 표의 값은 **fallback을 포함한 60회 전체의 병진 RMSE(mm) / 회전 RMSE(°)** 다. 다섯 번째 방법은 깨끗한 제3영상을 제공한 참고군이다. [설정과 시드](docs/data/partial_observation/synthetic_config.json) · [시행별 CSV](docs/data/partial_observation/synthetic.csv) · [조건별 집계](docs/data/partial_observation/synthetic_summary.csv)

| 제3시점 조건 | 정상 두 시점 | Proximity | Geometric | Photometric |
|---|---:|---:|---:|---:|
| A · 부분 가림 | 3.504 / 0.564 | 2.791 / 0.548 | 3.324 / 0.561 | 3.311 / 0.561 |
| A · 평행한 가짜 경계 | 3.504 / 0.564 | 2.712 / **0.616** | 3.318 / 0.564 | 3.305 / 0.563 |
| C · 카메라 3 외부 병진에 1.51 mm 편향 | 3.504 / 0.564 | 3.186 / 0.570 | 3.424 / 0.565 | 3.421 / 0.567 |
| C · 20 ms 시차 미보상 | 3.504 / 0.564 | **3.675** / 0.539 | **3.582** / 0.553 | **3.578** / 0.553 |

![조건별 제3시점 보정 전후의 짝지은 GT 병진·회전 오차 차와 bootstrap 구간](docs/data/partial_observation/paired_gt.png)

A 가림에서 Geometric의 짝지은 병진 오차 감소량은 평균 0.190 mm(95% bootstrap 구간 0.150–0.235 mm)였다. 5 mm 또는 5°를 넘긴 유효 오답은 두 방법 모두 2/60이었다. 평행 가짜 경계에서는 채택한 표본의 오대응이 Proximity 150/1,201, Geometric 124/1,292, Photometric 1/1,154였다. 반대로 밝은 시편에서 Photometric은 0/60회 채택됐다. **관측의 수·잔차·정보량 가운데 어느 하나도 물리 대응의 정답을 대신할 수 없었다.** [실패 조건과 채택 판정](docs/research/v0.8/2026-12-04_partial_observation_fusion_KO.md)

### 실물 녹화 재처리와 형상 기준 비교

| 입력·표본 | 같은 입력에서 비교한 결과 | 검증 범위와 자료 |
|---|---|---|
| **직육면체의 단기 보조** · 12개 녹화, 자연 가림 등 13구간·294.95초, 15 Hz로 4,413회 조회 | 주 경로 3,937회, 보조 단독 995회, 주 경로 우선+조건부 인계 3,953회. 기존 공백 476회 중 16회를 채웠고 최장 공백 약 26.1초는 지속 | 같은 시각에 새로 나온 회전만 집계했다. 원본은 로컬 `outputs/diagnostics/async-cross-take-20261203/`의 구간별 CSV·JSON에 있다. [녹화 ID·구간별 건수](docs/research/v0.5/2026-12-03_studio_async_fusion_decision_KO.md) |
| **복합 회전과 보정 편향** · `112756`의 9.5–19.8초 76묶음, 같은 입력·보정에서 한 항목씩 변경 | 기준 / 첫 표면점 등록만 / CAM 02 임시 수직 보상의 회전 출력은 14 / 0 / 65회, 최장 회전 공백은 8.241 / 10.300 / 0.802초 | 재등록은 방향 유지에 필요했고, 작은 광류 왕복 오차와 큰 교차 재투영 오차가 공존했다. [측정 CSV·수동 꼭짓점·확대 영상](docs/figures/compound-seeds-112756/evidence.zip) |
| **하드웨어 인지와 오프라인 회복** · `153653`, v0.7의 861묶음 | Stock 재생 828/861, 개선 주 경로 846/861, 보조 포함 847/861. 45–50초 복합 회전에서 Stock 72.15% → 개선 주 경로 89.87%. 오프라인 849/861은 3시점 559 + 2시점 287 + 영상 재검증 3이며 보간 12행 제외 | 개선 주 경로 최장 회전 공백 0.663→0.217초. 독립 녹화 `110547`에서는 404묶음 가용성 91.09→96.53%와 함께 p95 계산 지연도 407.4→494.0 ms로 증가했다. [세션별 통계와 재현](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md) |
| **CAD 재획득** · `142509`, 동적 계단형 시편 1개 녹화·299 기준 프레임. **동일 인과 조건** | CAD 단독 / CAD+KLT / CAD+ResNet-18은 204 / 213 / 235회 유효, 최장 공백 1.785 / 1.722 / 0.373초. 별도 **비인과 조건**의 같은 세 방법은 263 / 291 / 293회였다. | 235/299는 78.6%다. CAM 01·02만 쓴 별도 시험의 추가 복구 31프레임에서 제외 CAM 03 마스크 평균 IoU 0.781. 비교 근거는 연속성과 외형 지지다. [동기별 표·제외 시점 평가](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) · [평가 실행기](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/experiments/track_b/evaluate_all.py) |
| **Visual Hull 형상** · `140908` 정지 구간 여섯 시각 × 세 시점. 같은 격자에 자동·수동 윤곽 대입 | 설계 STEP 354,646 mm³, 자동 메시 670,948–675,564 mm³. 구멍을 채운 외곽만 쓴 대조에서는 수동 윤곽도 694,725–695,171 mm³. 별도 `142509` 첫 세 영상의 메시 676,942 mm³(+90.9%) | STEP은 체적·표면의 기준이다. 녹화 도중의 자세 GT는 제공하지 않는다. [수동 윤곽 JSON](docs/figures/static-lines-140908/silhouettes.json) · [여섯 시각 대조](docs/research/v0.6/2026-12-03_studio_motion_shape_audit_KO.md) · [형상 해시·채점](docs/research/v0.6/2026-12-03_studio_vision_shape_KO.md) |
| **Partial Fusion** · `153653`·`135713`·`025302`, v0.8의 858+1,246+844행. 기준·세 변형의 게시 여부와 시각 대조 | 네 방법 모두 2,879/2,948 유효, 세션별 최장 공백도 동일했다. `153653`에서 Geometric이 채택된 26건의 제3시점 잔차 중앙값은 0.979→0.838 px였고 정지 1–4초의 산포는 네 방법 모두 0.311 mm·0.461°였다. | 입력 시각과 기본 참여 시점이 일치하는 재생 비교다. v0.7의 861묶음과 별도 집계했다. [행별 재생 CSV·진단 JSONL](docs/data/partial_observation/recording_replays.zip) · [세션별 요약](docs/data/partial_observation/recordings_summary.csv) · [구간·해시](docs/data/partial_observation/recording_provenance.json) |

![계단형 시편의 같은 CAM 01 영상에서 기존 CAD 추적 공백과 물리 꼭짓점을 이용한 재획득 비교](docs/figures/track-b-gap-comparison.jpg)

`142509`의 과거 **비인과 재생**에서 공백 안의 네 프레임(188·197·202·206)을 뽑았다. 같은 손 가림 영상에서 어떤 물리점을 선택했고 어떤 윤곽이 다시 맞았는지 볼 수 있다. 인과 조건의 가용성은 실험표의 명시적 분자·분모 235/299(78.6%)를 따랐다. 기존 종합 그래프 C에는 79.3%가 기입돼 있어 두 출처가 다르다. [프레임 선정과 원본 비교](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) · [당시 그래프 C](docs/figures/track-b-benchmarks.png)

### 실제 라이브 측정

- v0.4 Studio의 최근 **600개 측정** 중 세 카메라 사용 575회, 01+02 2회, 01+03 3회, 02+03 20회였다. 그 시점의 수신률은 30.0 / 30.2 / 30.0 fps였다. 실제 운용 중 쌍 전환과 세 시점 복귀를 관찰한 표본이다. [현장 계측 기록](docs/research/v0.4/2026-12-02_studio_two_view_fallback_KO.md)
- v0.5 보조 융합을 켠 HD 라이브에서 카메라당 수신 중앙값은 30.0 fps였다. 전처리 변경 후 연속 두 구간의 유효 자세는 **323회/12.08초(26.74 Hz)**, **320회/12.11초(26.43 Hz)** 였다. 각 구간의 서로 다른 최신 자세 26개에서 수신→게시 지연 중앙값은 모두 48.0 ms, p95는 62.7 / 66.6 ms였다. 별도 약 29초 관찰에서는 실제 수신이 14.4–14.9 fps였다. 장면·장비 상태에 따라 바뀌므로 현재 `main`의 보장 처리율로 환산할 수 없다. [라이브 구간별 계측표와 방법](docs/research/v0.5/2026-12-03_studio_live_pose_assist_KO.md)

## VII. Limitations and Discussion

| 확인한 한계 | 남은 검증 질문 |
|---|---|
| 실물에서 작은 재투영 잔차, 반복 정지 산포, 높은 재획득률은 각각 영상 적합·정밀도·가용성을 설명한다. 독립적인 실물 6DoF 기준 궤적은 확보하지 못했다. | 동기화한 회전·병진 지그 또는 외부 모션캡처에서 시점 조합별 절대 위치·회전 편향이 얼마인가? [실물 검증 절차](docs/guide/15_PHYSICAL_VALIDATION.md) |
| 수신 시각에는 노출·전송·버퍼 지연이 섞인다. 자동초점과 카메라별 보정 오차도 남는다. `153653`의 109묶음에서 행 판독 시간 0–20 ms를 가정해도 결합 에지 RMS 변화는 약 0.005 px였다. | 공통 점멸 신호와 고정 노출로 실제 노출 시차와 행 판독 시간을 따로 측정할 수 있는가? [하드웨어 진단](docs/research/v0.7/2026-12-04_hardware_aware_mocap_research_KO.md) |
| 대칭체의 시간 대응이 끊기면 어느 면이 돌아왔는지 정할 수 없다. 평행 모서리·작은 시선 교차각에서는 국소 퇴화까지 겹친다. 손 경계의 일관된 오대응은 강건 손실도 통과할 수 있다. | 독립 물리 방향 기준을 둔 복합 회전에서 라벨 오류와 올바른 보류를 분리해 계수할 수 있는가? [회전 공백의 원본 영상 진단](docs/research/v0.5/2026-12-03_studio_compound_rotation_diagnosis_KO.md) |
| Visual Hull은 어떤 시점에도 드러나지 않는 오목부를 남긴다. CAD 특징점 모델은 계단형 시편 전용이고 동적 실물 평가는 한 녹화에 집중됐다. 직육면체의 보조 융합·오프라인 복원과 CAD의 학습 재획득은 서로 다른 기능이다. | 다른 시편·가림·배경에서 형상 오차와 자세 공백이 얼마나 함께 변하는가? [형상 감사](docs/research/v0.6/2026-12-03_studio_motion_shape_audit_KO.md) · [CAD 평가 범위](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) |
| 제3시점 부분 모서리는 일부 합성 조건에서 병진 오차를 줄였다. 편향과 잘못된 대응이 남으면 회전·깊이 분산이 악화되고, 정상 쌍을 재검증할 시간도 든다. | 보정 불확실성과 같은 물리 모서리 내 표본 상관을 반영하면 독립 GT에서도 개선되는가? [채택·기각 조건](docs/research/v0.8/2026-12-04_partial_observation_fusion_KO.md) |
| 카메라 입력 FPS, 선택된 묶음 수, 유효 자세 게시율, 계산 시간은 서로 다른 지표다. 원본을 끝까지 처리하는 재생은 라이브의 입력 건너뜀과 부하를 재현하지 않는다. | 동일 장비·영상 모드에서 캡처, 디코딩, 추정, 게시까지의 지연 분포가 장시간 유지되는가? [처리율 계측 가이드](docs/guide/11_REALTIME_PERFORMANCE.md) |

## VIII. References and Contributions

| 출처의 성격 | 역할과 근거 |
|---|---|
| **직접 사용한 공개 구현·자산** | OpenCV의 카메라 보정·왜곡 투영·PnP·피라미드 LK·Canny·LSD, NumPy 선형대수, PyTorch·torchvision의 ResNet-18을 사용했다. Meta SAM 2.1 Hiera Tiny와 공식 predictor는 선택형 녹화 분할 앞단이다. [OpenCV 보정 API](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [특징점 구현과 torchvision 호출](learning/detector.py) · [SAM 소스·체크포인트 명세](models/sam2_source.json) |
| **연구 당시 참고 기록** | Hartley & Zisserman의 다중 시점 기하, Lucas & Kanade의 국소 정합, Liu 등의 선 삼각측량 퇴화, EPOS의 회전 대칭이 연구 메모에 있다. Laurentini의 Visual Hull 정의는 실물 형상 감사에서 명시적으로 인용했다. [당시 문헌 목록](docs/research/v0.2/2026-11-25_geometry_references_KO.md) · [Phase IV 출처](docs/research/v0.3/2026-11-26_phase4_references_KO.md) · [Visual Hull 원전](https://doi.org/10.1109/34.273735) |
| **사후 대조한 이론 원전** | Huber(1964)는 큰 잔차의 영향을 제한하는 손실의 배경, He 등(CVPR 2016)은 잔차 연결을 쓰는 ResNet의 원전이다. 이 항목은 README의 이론 설명을 위한 서지 대조다. 당시 개발자가 해당 논문에서 임계값이나 디코더를 가져왔다는 근거는 없다. [Huber, *Robust Estimation of a Location Parameter*](https://doi.org/10.1214/aoms/1177703732) · [He et al., *Deep Residual Learning for Image Recognition*](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) |
| **관련 선행 연구** | DeepAC·M3T는 모델 윤곽과 복수 관측으로 자세를 개선하는 비교 맥락을 제공했다. 이 연구들의 추적기를 같은 실물 녹화에서 실행해 성능을 비교한 기록은 없다. [관련 연구와 사용 범위](docs/guide/REFERENCES.md) |
| **강의·과제 자료** | Track B 보고서는 L07 Image Correspondence를 KLT·PnP·재투영 검증에, L09–L11의 분류·분할·검출을 전이학습·히트맵·가시성 헤드에 연결한다. 강의 파일명과 과제 지침·Team 7 제안서의 출처는 당시 기록으로 확인할 수 있다. [강의 개념 대응표](docs/research/v0.6/2026-12-03_track_b_keypoint_correspondence_KO.md) · [과제·제안서 출처표](docs/research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md) |
| **프로젝트 자체 연구·설계** | 팀 프로젝트의 산출물은 리그 보정과 실물 녹화, 형상·시간별 관측의 연결, 물리 대응과 후보 검증, 합성 결함·ablation 설계, 공백과 오답을 포함한 평가 및 Studio 통합이다. 설계 판단은 코드·데이터·실험 기록 단위로 귀속한다. [연구 계보](docs/INDEX.md) · [검증 프로토콜](docs/research/v0.3/2026-11-26_phase4_benchmark_protocol_KO.md) |
| **AI 보조와 기여 기록** | Codex가 초기 ROI·길이·에지 지지 선별 및 비교 기록 코드를 작성했고, 후속 실험 계획과 카메라 비교 도구, 재생기 오류 재현·수정 및 회귀 사례 작성을 보조했다. 이 README의 자료 대조와 집필에도 Codex를 사용했다. ChatGPT 등 도구별 브레인스토밍 내역과 팀원별 업무 비율은 남은 자료로 특정하기 어렵다. [초기 코드 기여](docs/research/v0.1/2026-11-26_canny_lsd_comparison_KO.md) · [실험 계획 기여](docs/research/v0.4/2026-11-28_next_multicamera_KO.md) · [재생·검증 기여](docs/research/v0.4/2026-11-28_four_slot_multiview_replay_KO.md) |

## IX. Installation, Demonstration and Reproducibility

### 설치와 라이브 시연

1. Windows와 Python 3.10 이상을 준비한다. ZIP 배포본은 쓰기 가능한 폴더에 푼 뒤 `Setup_Project.cmd`를 실행한다. 기존 `.venv`를 재사용하고 이전 배포명 `team7-plate-tracking`을 `quadpose`로 교체한다. 최초 패키지 설치에는 인터넷이 필요하다. [설치기](Setup_Project.cmd)
2. `QuadPose_Studio.cmd`를 연다. 터미널에서는 저장소 루트에서 `.\.venv\Scripts\python.exe -m studio.server`를 실행한다. 배포본에 프론트엔드 빌드가 들어 있다. 프론트엔드를 변경한 개발 환경에서는 `studio/frontend/`에서 `npm ci`와 `npm run build`를 실행한다. [Studio 실행기](QuadPose_Studio.cmd)
3. **실시간 추적**에서 슬롯별 장치·해상도·요청 FPS를 선택한다. Windows는 DirectShow와 MSMF를 지원한다. 같은 장치·배치·영상 모드면 저장된 보정을 불러온다. 새로 보정할 때는 내부 교점 8×6, 한 칸 25 mm인 체커보드를 세 카메라에 함께 보이며 위치·기울기를 바꾼다. [보정 UI](studio/frontend/src/views/StereoControls.tsx) · [배치 가이드](docs/guide/09_CAMERA_LAYOUT.md)
4. 시편에 따라 **기존 직육면체 실험**, **계단형 물체 · STEP 모델**, **영상에서 자동 복원**을 고른다. 시편을 공통 시야에 잠시 정지시키고 **물체 인식 · 추적 시작**을 누른다. 직육면체는 **보조 융합**을 선택할 수 있다. CAD의 특징점 보조에는 동봉 가중치와 로딩 가능한 PyTorch·torchvision이 필요하며, 로딩 실패 시 일반 CAD 경로와 원인이 상태에 표시된다. [CAD 체크포인트](models/cad_keypoints_resnet18.pt) · [상태 처리](rig/cad_keypoint_assist.py)
5. **원본만 녹화** 또는 추적 중 **영상·좌표 녹화**를 누르고 **녹화 종료**로 세션을 마친다. 기본 `recordings/` 아래 `session.json`, 카메라별 AVI와 수신 시각 CSV가 저장된다. 자세 세션에는 `calibration.json`과 `motion_pose.csv`가 함께 있다. **고급 도구 → 녹화 영상 분할**을 쓰려면 `Setup_Project.cmd --sam`을 실행하고, 영상 구간 및 포함·제외 프롬프트를 지정해 마스크를 확인한다. CPU에서는 짧은 구간으로 시작한다. [녹화 UI](studio/frontend/src/views/CameraStudioView.tsx) · [SAM 연동](perception/segmentation/sam_session.py)

### 촬영 결과와 분석 방식

**촬영 결과 → 촬영 세션 → 분석 방식** 순서로 선택한다. 원본이 영상만 있는 세션이면 **촬영 원본 영상**, 자세가 있으면 **촬영 당시 추적 결과**를 연다. 재계산에는 완료된 세 카메라 원본·타임스탬프·보정이 필요하다. **미계산** 방식을 고르고 **계산 실행**을 눌러 진행률을 확인한다. **저장됨**은 기존 결과를 곧바로 연다. 결과 목록은 `recordings/`와 기존 `outputs/motion_takes/`를 읽고, 재분석은 `outputs/studio/variants/`에 따로 저장한다. [분석 UI](studio/frontend/src/views/MotionAnalysisView.tsx) · [재분석 조건·저장](studio/algorithm_variants.py)

| UI 그룹 | 선택지와 의미 |
|---|---|
| 촬영 기록 | **촬영 당시 추적 결과**. 당시 게시한 주 추정·보조·위치 전용·공백을 확인한다. |
| 직육면체 자세 추정 | **기본 기하 추정**(Stock Online), **개선된 실시간 추정**(Hardware-aware Online, 직육면체 운영 기준), **오프라인 궤적 재구성**(Offline Mocap) |
| 부분 가림 대응 실험 | **관측 근접성 기반 융합**(Proximity), **기하 일관성 기반 융합**(Geometric), **기하·영상 외관 기반 융합**(Photometric) |
| 일반 강체 자세 추정 | **CAD 모델 기반 추정**(계단형 STEP), **영상 기반 형상 복원 및 추정**(Vision) |

같은 세션에서 분석 방식을 바꾸면 재생 시점을 유지한다. 결과 영역에서 **← / →** 는 이전·다음 측정 샘플, **Shift + ← / →** 는 1초 이동, **Space**는 재생·정지, **Home / End**는 처음·끝이다. 영상·그래프·3D 장면의 같은 시점을 비교할 수 있다. 기본 **누적 축별 회전량**은 연속 구간의 FRD 고정축 회전 증분 합이다. **연속 Euler 각**, 시작 자세에 대한 **상대 회전각**(최단 0–180°), **Quaternion · 고급**도 선택할 수 있다. 점선은 회전 이력 단절을 뜻한다. 파생 FRD CSV는 네 표현을 담고 PNG·분석 MP4는 기본 누적 표시를 사용한다. [회전 분석과 데이터 형식](docs/guide/13_IMPLEMENTATION_GUIDE.md#회전-분석과-데이터-형식)

### 결과 재현과 자료 위치

다음은 저장소 루트 PowerShell에서 기존 녹화와 계산 결과를 내보내는 예다. `$take`에는 보유한 완료 세션을 지정한다. 별도 결과 폴더의 `motion_pose.csv`를 MP4로 만들 때는 `--take`로 카메라 원본을 연결한다.

```powershell
$take = '.\recordings\20261203_153653_de0375'
.\.venv\Scripts\python.exe -m tools.motion_replay $take
.\.venv\Scripts\python.exe -m tools.reconstruct_offline_mocap $take --output .\outputs\153653_offline.csv
# 저장된 online_hw 변형이 있는 경우
.\.venv\Scripts\python.exe -m tools.motion_replay .\outputs\studio\variants\20261203_153653_de0375\online_hw --take $take
```

- **공개 원자료**는 [합성 자세 benchmark](evaluation/pose_benchmark/results/), [부분 융합 시행·재생 결과](docs/data/partial_observation/), [실물 판독점·평가 그림](docs/figures/)에 있다. 녹화 원본은 팀 로컬 `recordings/<세션 ID>/`에, 일부 평가 JSON과 원시 계측은 `outputs/`에 보관한다. 예를 들어 `153653`의 촬영 당시 값은 `recordings/20261203_153653_de0375/motion_pose.csv`, `142509` 형상 채점은 `outputs/diagnostics/20261203_142509_9228b6/vision-step-grade.json`이다. Track B의 당시 평가기는 `outputs/track_b/evaluation_results.json`에 실물 집계를 썼으며 이 파일은 공개 트리에 포함되지 않았다. 공개 자료가 결과표만 포함하는 실험은 표에 당시 보고서와 평가 방법을 연결했다. 원본 영상 사본이 있어야 해당 재생을 반복할 수 있다.
- **과거 실험**은 각 보고서의 고정 시드·설정·커밋을 따른다. 정리된 초기 CLI와 생성물에는 해당 시점의 스냅샷을 사용한다. Studio **고급 도구 → 오프라인 분석·검증**의 자세 benchmark는 합성 기하 시험이다. [실험별 재현 안내](docs/INDEX.md) · [연구 재현 가이드](docs/guide/13_IMPLEMENTATION_GUIDE.md) · [Tracking Core 이관 기록](docs/development/v0.9/2026-12-05_v0.9.2_tracking_core_KO.md)
- **전체 회귀 명령**은 `.\.venv\Scripts\python.exe -B -m unittest discover -s . -p "test_*.py" -v`다. 구현 변경 이력은 [CHANGELOG](CHANGELOG.md)에 있다.

### 라이선스와 제3자 자산

Pretendard v1.3.9의 공식 미수정 배포본을 사용한다. Studio는 `studio/frontend/public/fonts/`의 Pretendard Variable WOFF2를 빌드해 `dist/fonts/`에서 로컬로 제공한다. Matplotlib과 Pillow는 `tools/assets/`의 Pretendard Regular TTF를 사용한다. 각 배포 위치에 글꼴 저작권과 SIL Open Font License 1.1이 포함되며 이 고지는 Pretendard 자산에 적용된다. [공식 릴리스](https://github.com/orioncactus/pretendard/releases/tag/v1.3.9) · [Pretendard 라이선스](tools/assets/OFL-Pretendard.txt)

선택 설치하는 SAM 2.1은 해당 프로젝트의 고지와 배포 조건을 따른다. [Meta SAM 2 공식 저장소](https://github.com/facebookresearch/sam2) · [프로젝트에서 사용한 소스 명세](models/sam2_source.json)
