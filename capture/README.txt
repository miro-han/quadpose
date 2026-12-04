QuadPose Studio에서 촬영하기

저장소 루트에서 Setup_Project.cmd를 실행한 뒤 QuadPose_Studio.cmd를 엽니다.
실시간 추적 화면의 카메라 설정에서 장치 슬롯, 해상도, 요청 FPS를 선택합니다.
카메라를 연결하고 보정을 불러오거나 체커보드로 새로 보정합니다.
원본만 녹화하거나 추적을 시작한 뒤 영상과 좌표를 함께 녹화할 수 있습니다.

기본 저장 위치는 recordings/입니다. 세션에는 session.json, 카메라별 원본 AVI와
타임스탬프 CSV가 저장됩니다. 자세를 함께 기록한 세션에서는 calibration.json,
motion_pose.csv와 motion_result.png도 사용할 수 있습니다. 촬영 결과 화면은
recordings/와 기존 outputs/motion_takes/에서 완료된 자세 측정 세션을 읽습니다.

camera_core.py는 장치 탐색, 프레임 수신과 녹화를 담당합니다.
live_board.py와 calibration_video.py는 프레임 선택과 체커보드 관측을 처리합니다.
motion_take.py는 저장된 프레임과 추적 결과를 연결합니다.

카메라 없이 AVI 및 타임스탬프 저장을 검사하려면 루트에서 다음을 실행합니다.
  .\.venv\Scripts\python.exe -m capture.verify_recorder

4분할 독립 녹화기는 연구 초기 도구이며 소스는 리팩토링 이전 커밋 1c2e25f에 있습니다.
