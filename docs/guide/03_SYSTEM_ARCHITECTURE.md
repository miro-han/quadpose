# QuadPose 시스템 구조와 측정 흐름

- **Created** · 최초 작성 일시 미확인
- **Updated** · 2026-12-04T20:34:08+09:00
- **Type** · guide
- **Status** · active
- **Related commit** · `1f8d65d4abe5f528d4320c46fdf8aa24a52e1357`
- **first_committed_at** · 2026-11-26T12:52:58+09:00

QuadPose Studio의 실시간 화면은 RPC로 장치 연결, 보정과 추적을 제어한다. `capture/live_board.py`는 수신 시각이 가까운 프레임을 고른다. `studio/stereo.py`는 모드에 맞는 추적기를 호출하고 필요하면 두 카메라 조합을 사용한다. 녹화 시 원본 프레임을 저장한 뒤 수신 시각을 기준으로 자세를 연결한다. [Studio RPC](../../studio/server.py) · [실시간 추적](../../studio/stereo.py) · [녹화 결합](../../capture/motion_take.py)

촬영 결과 화면은 원본 AVI와 타임스탬프 및 CSV에서 영상과 자세를 함께 재생한다. 재계산은 별도 경로에 결과를 쓰고 MP4 내보내기는 원본 영상과 선택한 알고리즘의 자세를 합성한다. 분할 화면은 SAM 세션을 호출하며 오프라인 분석·검증은 별도의 분석 단계를 실행한다. [촬영 결과](../../studio/motion_library.py) · [MP4 내보내기](../../tools/motion_replay.py) · [SAM 세션](../../perception/segmentation/sam_session.py)

실시간과 촬영 결과의 회전 분석은 CAM 01 FRD에서 같은 시계열 계산을 사용한다. 원본 자세를 3D에 전달하고 분석 필드는 그래프와 수치, 파생 CSV에 전달한다. PNG와 MP4에는 축별 누적과 구간 경계를 표시한다. [회전 시계열 구현](../../rig/rotation_history.py) · [분석 필드 규약](13_IMPLEMENTATION_GUIDE.md#회전-분석과-데이터-형식)

아래는 **네 카메라 오프라인 분석의 개념도**다. 화살표는 녹화 이후 점멸 정렬, 시점별 관측, 자세 추정 사이의 데이터 의존 관계를 표시한다. 네 대 실시간 운용은 별도 현장 검증 항목이다.

```mermaid
flowchart LR
  A["4개 RGB AVI + 수신 시각 CSV"] --> B["점멸 오프셋 및 동기 그룹"]
  A --> C["카메라별 마스크 · 선분 · 교점"]
  K["내부 · 외부 보정"] --> D["왜곡 보정 픽셀 관측"]
  C --> D
  D --> F["가시 모델 특징과 할당"]
  B --> F
  M["실측 상자 + 이전 자세"] --> F
  F --> H["네 시점 또는 3대 가설로 자세 적합"]
  H --> J["잔차 · 모서리 ID · 관측 가능성"]
  J --> R["재할당 및 재적합 후보"]
  R --> J
  J --> V["측정 자세 또는 실패 상태"]
```

한 시점의 입력에는 카메라 ID, 원본 프레임 번호, 픽셀 좌표계, 보정 버전과 유효 시간이 필요하다. 동일 번호 프레임이라도 실제 촬영 시각이 다를 수 있다. group에서 카메라 하나가 누락되면 해당 슬롯을 비워 두고 동기화되지 않은 프레임으로 채우지 않는다. 신뢰할 만한 출력에는 자세와 함께 **언제, 어떤 시점, 어떤 특징에서 계산했는지**를 남긴다. [프레임 정렬](../../rig/synchronize.py) · [녹화 그룹용 어댑터](../../perception/observations/fuse_group.py)

**오프라인 연구 경로.** 합성 생성기는 보정·치수·픽셀 관측을 추정기로 전달하고 정답 자세와 물리 ID는 별도 평가 경로로 보낸다. Oracle 실험만 명시적으로 ID를 받는다. 실제 영상 경로는 마스크와 LSD 산출물에서 후보를 만든다. Phase IV의 실험용 추정기는 독립 모듈에서 비교하므로 Hardware-aware Online을 기본으로 운용하고 부분 관측 융합은 명시적으로 선택해 비교한다. [입력 분리 감사](../../evaluation/audit/2026-11-26_phase1_independent_audit_KO.md) · [Phase IV 실행](../../evaluation/pose_benchmark/BENCHMARK_PROTOCOL.md)
