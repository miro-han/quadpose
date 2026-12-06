# 05. 영상 처리와 기하 관측 추출

카메라에서 들어온 원본 RGB 영상에서 6DoF 추정에 쓸 수 있는 기하 관측(edge, 표면점, 전경 마스크)을 뽑는 과정은 크게 **실시간 Studio 운영 경로**와 **오프라인 SAM 2.1 + LSD 관측 파이프라인**으로 나뉜다.

---

## 1. Studio 실시간 운영 경로의 관측 추출

실시간 3-카메라 추적에서는 매 프레임 전체 영상에 무거운 분할 모델이나 전역 LSD를 돌리기 어렵다. 대신 시편 유형에 따라 빠르고 국소적인 관측을 사용한다.

- **직육면체 — 모서리 법선 Canny/Sobel 서브픽셀 에지** ([rig/silhouette_pose.py](../../rig/silhouette_pose.py), [rig/frame_detector.py](../../rig/frame_detector.py))
  이전 자세(또는 외곽 초기 시드)로 가시 모델 모서리를 원본 영상에 투영한 뒤, 모서리 내부 11개 표본점에서 모서리 법선 방향을 따라 Canny와 Sobel gradient 응답을 탐색한다. 서브픽셀 경로는 이웃 3개 픽셀의 gradient 크기로 포물선 보간을 수행해 1 px 미만의 정밀도로 경계 위치를 읽는다.
- **직육면체 — 피라미드 KLT 표면점 추적** ([rig/frame_flow.py](../../rig/frame_flow.py))
  대칭 상자의 물리 방향(8개 대칭 중 어느 축인지)을 유지하기 위해, 카메라별 최근 프레임 이력을 따라 피라미드 Lucas–Kanade 광류(`calcOpticalFlowPyrLK`)로 표면점을 추적한다. 순방향–역방향 왕복 오차(forward-backward error)가 축소 영상 기준 1.5 px 미만인 점만 유효 대응으로 남긴다.
- **CAD / Vision — 전경 마스크와 부호 거리장** ([rig/vision_shape.py](../../rig/vision_shape.py), [rig/cad_motion.py](../../rig/cad_motion.py))
  초기 정지 구간에서 배경 대비 전경 마스크를 추출하고, CAD 경로는 마스크의 내부·외부 distance transform으로 signed distance field(SDF)와 gradient를 계산해 메시 가시 경계의 잔차에 사용한다.
- **CAD 재획득(Track B) — 학습 기반 물리 꼭짓점 히트맵** ([learning/detector.py](../../learning/detector.py))
  국소 실루엣 추적이 실패할 때만 ROI(192×192)에서 ResNet-18 기반 검출기로 계단형 시편의 20개 물리 꼭짓점 좌표와 가시성 점수를 예측한다.

---

## 2. 오프라인 SAM 2.1 분할과 LSD 관측 어댑터

초기 연구(`v0.1`–`v0.2`)와 Studio의 **고급 도구 → 녹화 영상 분할**에서는 녹화된 영상에서 대상 물체 영역을 먼저 분리한 뒤 선분과 교점을 추출한다.

1. **SAM 2.1 마스크 전파** ([perception/segmentation/sam_session.py](../../perception/segmentation/sam_session.py))
   시작 프레임에 박스나 포함/제외 클릭 프롬프트를 주면 공식 SAM 2.1 Hiera Tiny 비디오 예측기가 지정 구간에 마스크를 전파한다. 다만 상자의 윗면과 앞면이 하나의 마스크로 합쳐지므로, 두 면 사이의 내부 물리 모서리는 마스크 외곽만으로 분리되지 않는다.
2. **마스크 제한 Canny·LSD 선별** ([perception/edges/check_segments.py](../../perception/edges/check_segments.py), [perception/observations/adapter.py](../../perception/observations/adapter.py))
   원본 영상 좌표에서 마스크를 소폭 팽창(dilation)한 영역 안에 LSD 선분 표본이 얼마나 들어가는지, Canny 에지가 해당 선분을 얼마나 지지하는지 검사한다. 거의 평행하거나 과도하게 연장해야 만나는 선분 쌍의 교점은 제외한다.

**실제 영상 진단 사례 (11번 프레임)**: 원본 영상에서 검출된 LSD 선분 97개 중 마스크·에지 지지를 통과한 선분 37개와 교점 7개가 남았다. 가정한 초점거리와 치수로 모델을 투영했을 때 5개 점과 8개 선분에 물리 ID가 붙었으나, 한 코너의 잔차는 약 36.9 px였다. 한 모서리가 여러 조각으로 끊기거나 손 경계가 함께 남을 수 있으므로, 이 관측들을 모두 독립 증거로 취급하면 한 면의 정보량을 과대평가하게 된다. [원본 관측 JSON](../../perception/observations/sample11/observations.json) · [대응 진단 JSON](../../perception/observations/illustrative11/frame/observations.json)

---

## 3. Canny 기준 실험 CLI 재현

초기 단일 영상 Canny 임계값 비교 실험은 저장소 루트에서 다음 명령으로 재현할 수 있다.

```powershell
# 기본 임계값 실행
.\.venv\Scripts\python.exe perception/edges/check_edges.py

# 민감 임계값(15/45) 및 별도 출력 폴더 지정
.\.venv\Scripts\python.exe perception/edges/check_edges.py --low 15 --high 45 --output outputs/edges_sensitive

# 다른 영상 지정
.\.venv\Scripts\python.exe perception/edges/check_edges.py --video "영상경로.mp4"
```

출력 폴더에는 원본·에지·중첩 비교 영상(`edge_preview.mp4`), 6개 시점의 3종 임계값 비교 이미지(`threshold_comparison.jpg`), 실행 메타데이터(`run_info.json`)가 생성된다. 원본 영상은 수정하지 않는다.
