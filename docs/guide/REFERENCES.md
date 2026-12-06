# 참고문헌 및 자료 출처

QuadPose 연구와 구현 과정에서 참고한 문헌, 라이브러리, 공식 문서를 성격별로 정리했다. 각 기술 가이드와 연구 보고서에서는 이 문서를 통합 참고문헌으로 참조한다.

---

## 1. 직접 사용한 공개 라이브러리 및 자산

- **OpenCV (`calib3d`, `video`, `imgproc`)** — 카메라 intrinsic/extrinsic calibration, 렌즈 왜곡 투영(`projectPoints`), PnP(`solvePnP`, `solvePnPRansac`), 피라미드 Lucas–Kanade 광류(`calcOpticalFlowPyrLK`), Canny edge, LSD(`LineSegmentDetector`) 구현에 직접 사용했다.
  - [Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [PnP 정의](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · [Object Tracking / Optical Flow](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)
- **NumPy / SciPy** — 선형대수(SVD, 최소제곱), 회전 표현 변환(`scipy.spatial.transform.Rotation.as_euler`), 선형합 할당 문제 정의 참고에 사용했다.
  - [SciPy `Rotation.as_euler`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_euler.html) · [SciPy `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
- **PyTorch / torchvision** — CAD 시편의 물리 특징점 재획득(Track B) 검출기 백본(ResNet-18) 학습 및 추론에 사용했다. [검출기 코드](../../learning/detector.py)
- **Meta SAM 2.1 (Hiera Tiny)** — 선택형 녹화 영상 분할 앞단으로 공식 predictor와 가중치를 사용했다. 팀 구현은 프롬프트 UI, 결과 저장, 관측 추출, 다중 시점 기하 융합에 있다. [공식 저장소](https://github.com/facebookresearch/sam2) · [사용 버전 명세](../../models/sam2_source.json)
- **Pretendard v1.3.9** — Studio UI(WOFF2) 및 결과 그래프·MP4 출력(TTF)의 로컬 글꼴 자산이다(SIL Open Font License 1.1). [공식 릴리스](https://github.com/orioncactus/pretendard/releases/tag/v1.3.9) · [라이선스](../../tools/assets/OFL-Pretendard.txt)

---

## 2. 연구·개발 당시 실제 참고한 문헌 및 자료

### 다중 시점 기하 및 보정
- **Hartley & Zisserman**, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004. 투영 모델, Epipolar geometry, 삼각측량, 직선 역투영 및 기하학적 퇴화 분석의 기본 참고서다. [저자 자료](https://www.robots.ox.ac.uk/~vgg/hzbook/)
- **Liu et al.**, *3D Line Mapping Revisited*, CVPR 2023. 3D 선분 삼각측량의 퇴화 조건과 다중 시점 선분 지지 개념을 참고했다. 정적 장면 매핑 연구이므로 동적 강체에는 동시점·강체 제약을 별도로 결합했다. [논문](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_3D_Line_Mapping_Revisited_CVPR_2023_paper.html) · [LIMAP](https://github.com/cvg/limap)
- **Eggert, Lorusso & Fisher**, *Estimating 3-D Rigid Body Transformations: A Comparison of Four Major Algorithms*, Machine Vision and Applications, 1997. 대응이 주어진 3D 점 집합의 SVD 기반 강체 정합과 퇴화 조건의 근거다. [논문](https://graphics.stanford.edu/~smr/ICP/comparison/eggert_comparison_mva97.pdf)
- **Oth et al.**, *Rolling Shutter Camera Calibration*, CVPR 2013. 롤링 셔터 행 판독 시간(line readout time)이 움직이는 물체의 투영 잔차에 미치는 영향을 분석할 때 참고했다. [논문](https://openaccess.thecvf.com/content_cvpr_2013/html/Oth_Rolling_Shutter_Camera_2013_CVPR_paper.html)

### 회전 운동학 및 관측 가능성
- **Joan Solà**, *Quaternion Kinematics for the Error-State Kalman Filter*, arXiv:1711.02508, 2017. Global/body angular velocity의 정의와 회전 증분의 좌곱·우곱(left/right perturbation) 관계를 정리할 때 참고했다. Error-State Kalman Filter(MEKF) 자체는 검토 대상이었으며 최종 추정기에 직접 도입하지 않았다. [arXiv](https://arxiv.org/abs/1711.02508)
- **Lynch & Park (Modern Robotics)**, *Section 3.2.2 Angular Velocities*. 공간(space) 각속도와 물체(body) 각속도의 변환 관계($\omega_s = R\omega_b$) 및 왜대칭 행렬 표현을 참고했다. [온라인 자료](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-2-2-angular-velocities/)

### 영상 처리, 형상 복원 및 대칭성
- **Lucas & Kanade**, *An Iterative Image Registration Technique with an Application to Stereo Vision*, IJCAI 1981. 국소 패치 정합 및 피라미드 KLT 표면점 추적의 이론적 근거다. [논문](https://publications.ri.cmu.edu/an-iterative-image-registration-technique-with-an-application-to-stereo-vision-ijcai)
- **Hodaň et al.**, *EPOS: Estimating 6D Pose of Objects With Symmetries*, CVPR 2020. 대칭 직육면체에서 여러 물리 방향이 동일한 외곽을 만드는 문제와 대칭 고려 오차(BOP 정의)를 참고했다. [논문](https://openaccess.thecvf.com/content_CVPR_2020/html/Hodan_EPOS_Estimating_6D_Pose_of_Objects_With_Symmetries_CVPR_2020_paper.html) · [BOP Challenge](https://bop.felk.cvut.cz/challenges/bop-challenge-2019/)
- **Laurentini**, *The Visual Hull Concept for Silhouette-Based Image Understanding*, IEEE TPAMI, 1994. 다중 시점 전경 마스크 교집합(Visual Hull)으로 복원한 형상의 기하학적 한계(오목부 과대 복원)를 설명할 때 인용했다. [DOI](https://doi.org/10.1109/34.273735)
- **OpenCV**, *Hough Line Transform Tutorial*. LSD, Probabilistic Hough, Line RANSAC 비교 실험에서 Hough 선분 검출 기준을 확인할 때 참고했다. [공식 튜토리얼 (4.x)](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)
- **OpenCV**, *Detection of ArUco Boards / Markers*. 물리 방향 식별 및 인공 마커 기반 기준 자세 대안을 검토할 때 참고했다. [ArUco Board (4.x)](https://docs.opencv.org/4.x/db/da9/tutorial_aruco_board_detection.html) · [ArUco Markers (4.x)](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)

### 성능 및 카메라 입력 구현 참고
- **OpenCV Python Bindings (`cv2_util.hpp`, v5.1.0)** — OpenCV Python 호출 시 GIL 해제 및 멀티스레드 동작을 확인할 때 참고했다. [GitHub](https://github.com/opencv/opencv/blob/5.1.0/modules/python/src2/cv2_util.hpp)
- **OpenCV MSMF Capture (`cap_msmf.cpp`, v5.1.0)** — Windows Media Foundation 백엔드의 프레임 수신 및 버퍼 동작을 진단할 때 참고했다. [GitHub](https://raw.githubusercontent.com/opencv/opencv/5.1.0/modules/videoio/src/cap_msmf.cpp)
- **Python 3.12 `threading` 공식 문서** — 카메라 수신 워커와 추적 스레드 간 동기화·잠금 설계에 참고했다. [공식 문서](https://docs.python.org/3.12/library/threading.html#threading)

### 강의 자료 및 개발 세션 기록
- **강의 자료 `L07_CV_Image Correspondence.pptx`** — Harris corner(8–10쪽), ORB(20쪽), Lucas–Kanade(44–46쪽), RANSAC(48–55쪽), Hough Transform(63쪽) 개념을 프로젝트의 특징 대응·선분 검출·PnP 검증과 연결할 때 참고했다. (배포 권한 미확인으로 저장소에 포함하지 않음)
- **팀 개발 세션 원본 기록 (Notion)**
  - [Pull 이후 변경 사항 정리](https://app.notion.com/p/42e0bea261f780a4902cea3be9fc417e)
  - [복합 축 이동 추적 로그 확인](https://app.notion.com/p/42e0bea261f780228868d5f926bcf220)
  - [세션 기반 연구 의사결정 기록](https://app.notion.com/p/42e0bea261f78116a04fd44fac702b84)

---

## 3. 검토했으나 최종 추정기에 채택하지 않은 방법·선행 연구

- **MEKF (Multiplicative / Error-State Kalman Filter, Solà 2017)** — 복합 회전 구간에서 단기 예측 안정화를 위해 검토했으나, 현재 시스템의 주 병목이 필터링보다 보정 편향과 물리 방향 오대응에 있다고 판단해 후순위로 보류했다.
- **DeepAC** (Wang et al., ICCV 2023) & **M3T** (DLR) — 모델 윤곽 및 다중 관측 기반 6DoF 추적의 비교 맥락으로 검토했다. 본 저장소에서 동일 실물 녹화로 직접 비교 실행한 기록은 없다. [DeepAC](https://zju3dv.github.io/deep_ac/) · [M3T](https://github.com/DLR-RM/3DObjectTracking/blob/master/M3T/readme.md)
- **Deep Sets** (Zaheer et al., NeurIPS 2017) & **Attention** (Vaswani et al., NeurIPS 2017) — 카메라별 관측 신뢰도를 집합 단위로 학습하는 후속 후보 구조로 검토했으나 실제 운영 경로에는 도입하지 않았다. [Deep Sets](https://arxiv.org/abs/1703.06114) · [Attention](https://arxiv.org/abs/1706.03762)
- **ArUco Board / 인공 마커 기반 추적** — 무마커 RGB 강체 추적이라는 프로젝트 목표와 구분하여 기준 비교용 대안으로만 검토했다.
- **Rust OpenCV Bindings (`opencv` crate)** — Python 기반 카메라 입력 및 연산 병목의 네이티브 대체 후보 중 하나로 문서를 검토했으나, 현재 구현에는 채택하지 않았다. [docs.rs](https://docs.rs/opencv/latest/opencv/)

---

## 4. 사후 보완한 이론적 원전

문서의 이론 설명을 명확히 하기 위해 정리 단계에서 원전을 대조해 보완한 문헌이다.

- **Huber**, *Robust Estimation of a Location Parameter*, Annals of Mathematical Statistics, 1964. IRLS 기반 강건 최소제곱에서 큰 잔차의 영향을 선형으로 제한하는 Huber loss의 원전이다. [DOI](https://doi.org/10.1214/aoms/1177703732)
- **He et al.**, *Deep Residual Learning for Image Recognition*, CVPR 2016. Track B 특징점 검출기에 사용한 ResNet-18 구조의 원전이다. [CVF](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
- **Crouse**, *On Implementing 2D Rectangular Assignment Algorithms*, IEEE TAES, 2016. 선형합 할당(Hungarian algorithm)의 구현 배경이다.
