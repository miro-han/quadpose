# 기존 4슬롯 다중 카메라 오프라인 재생

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:51:46+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `3cc84872c6832492131f6bffb31e95fc23401f4a`
- **first_committed_at** · 2026-11-28T20:58:14+09:00

이 문서는 최초 복제본 `0c514ee` 이후 추가한 **4슬롯 녹화 세션의 오프라인 3D 재생**을 다룬다. 점멸로 검증한 시각과 최소 세 시점의 관측을 사용한다. 두 카메라로 상자를 실시간 측정하거나 촬영 결과를 MP4로 보려면 통합 UI 실행 가이드를 따른다. [최초 복제본](https://github.com/miro-han/quadpose/tree/0c514ee1c26b0165de798f3789ebf46be608b556) · [두 카메라 촬영·재생](../../guide/13_IMPLEMENTATION_GUIDE.md)

## 현재 어디까지 되는가

| 단계 | 확인한 내용 | 근거 |
|---|---|---|
| 영상에서 물체 선택 | 카메라별로 같은 실물을 SAM 2.1로 지정한다. 각 영상에서 마스크와 선택 영역 내 Canny 경계를 저장한다. | [SAM 세션](../../../perception/segmentation/sam_session.py) |
| 영상에서 선과 코너 추출 | LSD는 회색조 영상에서 유한 선분을 검출한다. 어댑터가 마스크와 Canny의 지지를 검사하고 선분 교점에서 코너를 만든다. 단안 실영상 11번 프레임의 저장 결과는 후보 97개 중 채택 37개, 코너 7개다. 이 기록에는 보정값과 물리 ID가 없다. | [검출기](../../../perception/edges/check_segments.py) · [어댑터](../../../perception/observations/adapter.py) · [원본 관측 JSON](../../../perception/observations/sample11/observations.json) |
| 물리 모서리 ID와 자세 | 팀 코드는 실측 직육면체의 보이는 꼭짓점과 모서리를 영상에 투영해 대응을 찾고, 하나의 회전·이동을 추정한다. 네 시점 전체 적합과 네 가지 3시점 후보를 지원한다. | [모델과 자세 적합](../../../pose/fusion.py) · [후보 선택](../../../pose/hypotheses.py) · [대응 재검사](../../../pose/refinement.py) |
| 시간축 | 기존 복구 추정기는 이전 측정과 시간 간격으로 다음 자세를 예측하고, 조건에 따라 영상 코너에서 평면 PnP 재초기화를 시도한다. | [RecoveryTracker](../../../pose/recovery.py) |
| 이번 로컬 통합 | 점멸로 검증한 그룹을 시각순으로 읽어 기존 추정기에 전달한다. 3개 이상 시점이 자세를 지지할 때만 측정으로 기록한다. 8개 세계 좌표, 12개 변의 연결 관계, 시점별 대응 ID, 중심 변위, 회전 및 재생 GIF를 저장한다. | [오프라인 추적·재생](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/replay_pose_3d.py) · [파일 입력 회귀 테스트](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/test_replay_pose_3d.py) |
| 현장 성능 | 이 복제본에는 같은 시각에 실제 카메라 3~4대로 촬영한 원본 세션, 해당 리그 실측 보정, 독립 지그 정답이 없다. 단안 실영상의 관측과 합성 다중 시점 성능은 각각 별도의 증거다. | [실물 검증 기록 범위](../../guide/15_PHYSICAL_VALIDATION.md) · [합성 벤치마크](../v0.3/2026-11-26_phase4_benchmark_protocol_KO.md) |

제안서의 대상은 무늬 없는 얇은 직사각형 판이다. 현재 코드의 기하 모델은 두께가 있는 직육면체다. 첫 실험은 가로·세로·두께를 실측한 상자로 진행하기 쉽다. 최종 대상이 판이면 촬영 거리에서 앞뒤 모서리가 분리되는지 확인하고, 두께가 해상도 아래라면 별도의 평면 네 꼭짓점 모델과 IPPE 후보 평가를 사용한다. 현재 직육면체 구현에 두께 0을 입력하면 꼭짓점과 모서리가 겹친다.

## 한 공간에 모서리를 놓는 방법

1. **공간을 먼저 고정한다.** 작업대의 보정 지그에 원점을 표시한다. 정면 카메라에서 볼 때 오른쪽을 세계 +X, 작업대 안쪽을 +Y, 위쪽을 +Z로 둔다. 이 방향은 기존 리그 규약과 맞는다. 체커보드에 같은 원점과 X·Y 방향을 표시하고 보드 좌표에서 세계 좌표로 가는 실측 변환을 지정한다. 상자 자체는 중심을 원점, 세 변을 물체 X·Y·Z축으로 둔다. 실측 길이와 이동의 내부 단위는 m다. [좌표 규약](../../../rig/common.py) · [보드 배치 방법](../v0.2/2026-11-26_phase2_calibration_and_sync_KO.md)
2. **네 영상에 같은 공간과 시간을 부여한다.** 각 카메라의 내부행렬 K, 렌즈 왜곡, 세계→카메라 변환 `T_camera_world`를 구한다. 공통 보드를 직접 볼 수 없는 카메라는 겹치는 시점의 보드로 연결한다. 동일 세션에서 공통 점멸을 촬영해 시각을 맞추고, 동기화 설정의 `min_views`를 3으로 둔다. 서로 다른 USB 카메라의 프레임 번호가 같아도 촬영 시각은 어긋날 수 있다. 예컨대 목표가 3 mm이고 병진 속도가 0.25 m/s라면 12 ms 어긋남만으로 그 오차를 소진할 수 있다. 회전 중인 모서리에는 각속도와 중심에서의 거리도 영향을 준다. [보정](../../../rig/calibrate.py) · [시간 정렬](../../../rig/synchronize.py)
3. **3D 모서리의 이름을 모델에 붙인다.** 초기 자세는 치수를 잰 지그에 상자를 놓고 정한다. 다음 프레임부터 직전 측정과 운동 예측으로 8개 꼭짓점과 12개 모서리를 각 영상에 투영한다. 영상 위치·방향·겹침 구간·가시성이 맞는 후보에 모델 ID를 대응시킨다. 앞 카메라에서 하나의 긴 선으로, 옆 카메라에서 손에 가려 짧은 조각으로 보이는 동일 모서리도 같은 ID를 받을 수 있다. 서로 다른 모서리가 보이는 카메라도 같은 강체 자세를 제약한다. [기하 대응](../../../pose/fusion.py) · [선분 겹침과 검증](../../../pose/refinement.py)
4. **모든 영상이 공유하는 R과 t를 구한다.** 모델 꼭짓점 X의 예측 세계 위치는 `R @ X + t`다. 카메라 i에서는 해당 세계점을 `T_camera_world[i]`로 변환해 K로 투영한다. 어댑터의 보정된 픽셀 좌표와 비교한다. 코너에는 두 픽셀 좌표의 차이, 선분에는 투영한 모델 모서리 양끝과 검출 직선 사이의 수직거리를 쓴다. 이렇게 하면 가림으로 짧아진 LSD 선분의 끝점을 상자의 꼭짓점으로 가정할 필요가 없다. Huber 손실은 큰 잔차의 영향을 줄인다. 해를 정할 만큼 독립적인 제약이 있는지도 검사한다. [잔차와 최적화](../../../pose/fusion.py) · [가설별 rank 검사](../../../pose/hypotheses.py)
5. **와이어프레임과 이동을 읽는다.** 같은 R과 t를 여덟 꼭짓점에 적용하고 모델의 변 순서대로 잇는다. 재생 화면에서 실선은 적어도 한 시점에 채택된 대응이 있는 변, 점선은 자세와 치수로만 위치를 채운 변이다. 실선도 모델에 적합한 3D 위치이며, 시점별 대응이 정확했는지는 실물 표본에서 따로 검사한다. 세계 좌표의 중심 변위는 `t_k − t_0`다. 두 시점의 방향 차이는 `R_0.T @ R_k`의 회전각으로 계산한다. 화면 표시·수치 보고에는 `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` 규약의 roll, pitch, yaw(도)를 사용한다. pitch가 ±90°이면 roll과 yaw를 따로 정할 수 없어 해당 성분을 비운다. [재생 및 좌표 변환](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/replay_pose_3d.py)

무늬 없는 직사각형은 180° 돌렸을 때 같은 윤곽을 만들 수 있다. 정사각형에는 평면 내 90° 대칭도 있다. 초기 지그와 느린 연속 움직임은 한 방향을 일관되게 따라가는 데 도움이 된다. 완전히 가려졌다가 대칭 자세로 돌아오면 절대 방향을 영상만으로 보장할 수 없다. 마커리스 조건에서는 외관상 동등한 회전 집합 S를 정의해 `min_S angle(R_gt.T @ R_est @ S)`와 뒤집힘 횟수를 함께 보고한다. 앞·뒤·상·하의 절대 구별이 목표라면 물체에 원래 있는 글자나 비대칭 형상처럼 영상에 나타나는 방향 단서가 필요하다. [대칭 물체 자세 연구](https://openaccess.thecvf.com/content_CVPR_2020/html/Hodan_EPOS_Estimating_6D_Pose_of_Objects_With_Symmetries_CVPR_2020_paper.html)

## 네 대로 추정할지 세 대와 검증 한 대로 나눌지

서로 다른 위치에서 찍은 두 보정 카메라도 대응점과 충분한 시차가 있으면 한 점을 삼각측량할 수 있다. 알려진 모델과 충분한 2D–3D 대응이 있으면 한 대로도 PnP 자세 후보를 구할 수 있다. **최소 세 유효 시점은 이번 실험의 측정 채택 조건**이다. 시점 수와 함께 가려진 범위, 여러 방향의 모서리가 보이는지, 카메라 사이 시차가 있는지를 본다. [다중 시점 기하](https://www.robots.ox.ac.uk/~vgg/hzbook/) · [OpenCV PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

운영 기준은 네 대 모두 촬영하고 매 프레임 검증 카메라를 바꾸는 `cross_verify`로 둔다. 123·124·134·234에서 각각 자세를 적합하고 빠진 시점에 재투영한다. 구현은 적합 시점의 지지 수, 잔차, 기하 조건, 직전 자세와의 차이 등을 점수에 반영한다. 빠진 시점이 동의하면 보너스를 주며, 그 시점이 가려져도 좋은 세 시점으로 측정할 수 있다. 기본 정책의 최종 재적합에는 선택된 세 대가 들어간다. 네 번째 시점까지 최종 적합에 넣는 실험은 별도 조건으로 기록해야 한다. 검증에 쓴 같은 픽셀을 최종 적합에 포함시키면 그 픽셀의 최종 잔차는 독립 검증값으로 쓸 수 없다. [정책 구현](../../../pose/hypotheses.py)

| 저장소의 합성 독립 시험 · 전체 1,620프레임 | 성공 / 전체 | 오답 / 측정 출력 |
|---|---:|---:|
| 네 시점 전체 적합 `phase2_all` | 1,392 / 1,620 (85.93%) | 150 / 1,542 (9.73%) |
| 세 시점 적합과 교차 검증 `cross_verify` | 1,146 / 1,620 (70.74%) | 0 / 1,146 (0%) |

팀이 저장한 합성 벤치마크에서 성공은 위치 오차 20 mm 이하이면서 회전 오차 8° 이하인 측정이다. 성공률과 출력 중 오답률의 분모가 다르다. 현재 비교 도구는 같은 관측과 초기 자세에서 고정 단안, 고정 세 대의 네 조합, 가용 시점 전체 적합, 적응형 `cross_verify`를 실행한다. 단안 조건도 같은 모델 적합기를 쓴다. 관측 품질로 매번 최적 단안을 고르는 방법은 후속 비교 후보다. 실물에서는 지그로 정지·알려진 거리 병진·알려진 각도 회전을 반복하고 손 가림을 넣는다. 위치 mm, 회전 °, 정지 흔들림, 성공률, 오답률, 재획득 시간과 누락을 기록한다. 튜닝 세션과 평가 세션을 분리한다. [조건별 비교 코드](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/compare_camera_views.py) · [원자료 CSV](../../../evaluation/pose_benchmark/results/primary/summary.csv) · [합성 시험 판정 기준](../../../evaluation/pose_benchmark/benchmark_config.json)

## Visual Studio에서 실행

**파일 → 열기 → 폴더**에서 바탕화면의 `quadpose`를 선택한다. Python 환경은 폴더 안 `.venv\Scripts\python.exe`다. 여기에는 자세 계산과 재생용 패키지를 설치했다. SAM 2.1의 PyTorch 실행 환경과 외부 모델 파일을 새 PC에 준비할 때에는 원저장소의 `Setup_Project.cmd --sam` 절차를 사용한다. [원저장소 안내](../../../README.md) · [Visual Studio 폴더 열기](https://learn.microsoft.com/en-us/visualstudio/python/quickstart-05-python-visual-studio-open-folder?view=vs-2022)

다른 Python 환경에서는 프로젝트 폴더에서 `python -m pip install -e ".[replay]"`로 재생 의존성을 설치한다. 합성 예제를 다시 생성할 때에는 새 출력 폴더명을 사용한다.

아래 연구 명령은 [v0.9.1 Git 스냅샷](https://github.com/miro-han/quadpose/tree/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb)에서 실행한다.

```powershell
.\.venv\Scripts\python.exe -m tools.replay_pose_3d --demo --output outputs\demo_second_run
```

이번에 생성한 3D 재생 GIF (`outputs/multiview_demo/replay.gif`)와 시각별 좌표와 자세 JSON (`outputs/multiview_demo/trajectory.json`)은 합성 2D 관측으로 실행한 결과다. 190 × 120 × 85 mm 모델, 알려진 첫 자세, 픽셀 잡음 표준편차 0.35, 50 ms 간격을 사용했다. 네 시점 13개와 세 시점 8개 그룹에서 자세를 측정했고, 두 시점 3개 그룹에서는 단기 예측만 남겼다. 실제 촬영의 시간은 JSON에 보존된다. GIF는 최대 80개 그룹을 균등 추출한 저속 미리보기다. 예측값은 궤적의 측정 구간에 포함하지 않는다.

가림 이후에는 초기값도 중요했다. 같은 합성 시퀀스에 직전 측정 자세만 그대로 넣은 초기 비교에서는 15/24 그룹을 채택했고, 20번 그룹을 참값에서 77.5 mm·24.2° 벗어난 위치에서 측정으로 잘못 채택했다. 현재 예제는 기존 복구기의 시간 기반 예측과 PnP 재초기화 경로를 사용한다. 이 시퀀스에서는 짧은 가림 뒤 속도 예측으로 측정을 재개했다. 직전 측정만 사용한 비교 출력 (`outputs/synthetic_pose_replay/trajectory.json`) · 현재 출력 (`outputs/multiview_demo/trajectory.json`)

**실촬영 입력**은 아래 순서로 준비한다.

1. 카메라 네 대의 장치·해상도·거치 위치를 고정하고 `rig.calibrate`로 `rig.json`을 만든다. 첫 자세를 재현할 지그와 상자 치수 `size_m`를 측정해 `prior.json`에 4×4 `T_world_object`와 함께 기록한다.
2. 같은 Recorder 세션에서 점멸과 동작을 촬영하고 `rig.synchronize flash`, `rig.synchronize align`을 실행한다. `alignment.json`이 원본 녹화 폴더와 장치 경로를 가리켜야 한다. [입력 형식과 명령](../v0.2/2026-11-26_phase2_calibration_and_sync_KO.md)
3. 각 영상에서 같은 실물을 SAM으로 지정한다. 카메라별 LSD 출력과 SAM 세션을 해당 영상에 맞춘 뒤, 사용할 각 원본 프레임에 `perception.observations.adapter --rig ... --camera-id ...`를 실행한다. 카메라별 SAM 세션·마스크·선분 경로는 서로 다르다. 아래 예시는 `observations/front/000042/observations.json` 같은 경로를 사용한다. [영상·세션·LSD 인수](../v0.2/2026-11-26_recorded_frame_observations_KO.md)
4. `sequence.json`을 작성한다. 아래 네 ID는 예시이며 리그의 실제 ID와 일치해야 한다. 경로는 이 설정 파일의 위치를 기준으로 해석한다.

```json
{
  "rig": "rig.json",
  "alignment": "alignment.json",
  "prior": "prior.json",
  "camera_order": ["front", "side", "top", "diagonal"],
  "observation_pattern": "observations/{camera}/{frame:06d}/observations.json"
}
```

아래 연구 명령은 [v0.9.1 Git 스냅샷](https://github.com/miro-han/quadpose/tree/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb)에서 실행한다.

```powershell
.\.venv\Scripts\python.exe -m tools.replay_pose_3d --session sequence.json --output outputs\recording_01
```

재생기는 네 보정 슬롯을 유지하면서 매 그룹에 실제 존재하는 관측만 사용한다. 첫 자세와 모서리 대응이 맞는지 네 영상에 모델을 겹쳐 보고, 지그를 세계 +X로 100 mm 이동한 뒤 `displacement_world_mm`의 X가 약 +100이고 Y·Z 변화가 작은지 확인한다. 이어서 지그의 +Z축으로 30° 회전해 중심 이동과 상대 회전각을 각각 확인한다. 같은 세션에서 한 카메라만 가렸다가 다시 드러내고, 모서리 ID별 지지 시점과 재획득 시각을 확인한다. 이 수치는 실험 입력 예시다.

## 출처와 기여 기록

| 자료 | 프로젝트에서 쓰인 부분 | 확인할 원출처 |
|---|---|---|
| 과제 지침과 팀 제안서 | 과제 지침 PDF의 실제 파일 페이지 7·11·13·16은 참고 자료, 실데이터 평가, AI 공개, 최종 제출물을 다룬다. Team 7 제안서의 §2–5는 판 모델, 기준 지그, 비교와 참고문헌을 정한다. | 제공 파일 `TP_CV_Term Project.pdf` · `Computer_Vision_Term_Project_Proposal_Team7.docx` |
| Canny / LSD | 알고리즘 원리의 인용은 원논문, 실제 호출 구현은 OpenCV로 표기한다. | [Canny 1986](https://doi.org/10.1109/TPAMI.1986.4767851) · [Grompone von Gioi 외, LSD](https://www.ipol.im/pub/art/2012/gjmr-lsd/) · [OpenCV 영상 특징 함수](https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html) |
| SAM 2.1 | Meta의 영상 predictor와 Hiera Tiny 사전학습 체크포인트를 사용하도록 팀 코드가 설정돼 있다. 팀의 프롬프트·마스크 저장·관측 연결 코드와 분리해 인용한다. | [SAM 2 논문](https://arxiv.org/abs/2408.00714) · [Meta 공식 코드](https://github.com/facebookresearch/sam2) · [사용 커밋·다운로드 URL·SHA-256](../../../models/sam2_source.json) |
| 보정·PnP·IPPE | OpenCV로 내부·외부 보정을 계산하고 평면 후보를 구한다. IPPE는 제안서 참고문헌이며 실제 보정 및 재초기화 코드에도 호출이 있다. 다중 시점 투영·삼각측량의 이론 배경은 별도다. | [OpenCV calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [OpenCV PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · [Collins & Bartoli](https://doi.org/10.1007/s11263-014-0725-5) · [Hartley & Zisserman](https://www.robots.ox.ac.uk/~vgg/hzbook/) |
| 팀 저장소 | 물리 모서리 대응, 강체 적합, 후보 비교·복구, 합성 실험 집계를 추적할 수 있다. 개인 기여는 팀원별 실제 작업 기록과 대조한다. 별도 학습 연구는 Git의 `origin/research/neural-network`에 있다. | [팀 코드 기준 버전](https://github.com/miro-han/quadpose/tree/0c514ee1c26b0165de798f3789ebf46be608b556) · [기존 출처표](../../guide/REFERENCES.md) |
| 이번 AI 보조 작업 | Codex가 로컬에서 세 시점 JSON 오류를 재현했다. 검증 시점이 없을 때의 잔차를 null로 저장하도록 수정하고 팀의 입력 검증·복구 추정기를 연결해 3D 재생기와 회귀 사례를 작성했다. 합성 재생은 저장소의 관측 생성기, 시각화는 Matplotlib와 Pillow를 사용했다. | [재생 코드](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/replay_pose_3d.py) · [회귀 테스트](https://github.com/miro-han/quadpose/blob/6ae1d74aa24a61b85aae662a3e17b8dac11bffbb/tools/test_replay_pose_3d.py) · [합성 관측 생성기](../../../evaluation/pose_benchmark/bench_recovery.py) |
| 실촬영 데이터 | 촬영 날짜·장소, 세션 키, 리그 보정 ID, 실측 치수, 독립 기준 지그와 가림 조건을 세션별로 기록한다. 각 결과표와 영상에 해당 세션 키를 붙인다. | Recorder의 `session.json`, `rig.json`, `alignment.json`, 카메라별 원본과 주석, `trajectory.json` |

다음에 외부 알고리즘이나 모델을 추가할 때는 같은 표에 **자료명 / 실제 호출 파일·함수 / 원출처 URL / 버전·체크포인트 / 팀이 변경한 부분 / 검증 세션**을 한 줄로 남긴다. 기존 코드의 합성 수치와 팀이 새로 측정한 현장 수치는 결과표에서도 출처를 각각 표시한다.
