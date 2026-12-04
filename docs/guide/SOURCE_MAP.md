# 원본 자료에서 읽고 싶은 부분 찾기

| 단계 | 당시 기록과 읽는 법 |
|---|---|
| 과제와 초기 합의 | [과제 지침](<../source/TP_CV_Term Project.pdf>) · [Team 7 제안서](../source/10-Computer_Vision_Term_Project_Proposal_Team7-1-.docx) · [원 인계문](../source/Team7_Codex_Handoff.md). 제출 기준·초기 목표와 이후 사용자 결정을 비교하는 출발점이다. |
| 현재 실행 | [Studio 설치 및 시작](../../README.md#7-빠른-시작-및-studio-실행-안내) · [Studio 사용과 연구 재현](13_IMPLEMENTATION_GUIDE.md) · [촬영 모듈](../../capture/README.txt) · [SAM 사용](../../perception/segmentation/README.txt) |
| 최초 실행·인계 | [처음 실행](../../00_README_FIRST.txt) · [전체 패키지](../FULL_PACKAGE_START_HERE.txt) · [폴더 정책](../FILE_ORGANIZATION.txt) · [당시 프로젝트 상태](../PROJECT_CONTEXT.txt) · [초기 팀 요약](../NOTION_SUMMARY.txt) · [연구 노트](../RESEARCH_NOTES.txt) · [보정 후 계획](../CALIBRATED_TRACKING_PLAN.txt). 당시 완료·예정 시제를 그대로 읽는다. |
| 앞단 관측 도구 | [Canny](../../perception/edges/README.txt) · [LSD 후보](../../perception/edges/SEGMENTS_GUIDE.txt). 설치·클릭·출력 파일을 확인한다. |
| Phase I | [환경](../ENVIRONMENT_REPORT.md) · [코드 감사](../CODEBASE_AUDIT.md) · [융합 수식 연구](../FEATURE_FUSION_RESEARCH.md) · [6개 방법 비교](../ALGORITHM_COMPARISON.md) · [제안 구조](../PROPOSED_ARCHITECTURE.md) · [문헌](../REFERENCES.md) · [합성 PoC](../../experiments/fusion/README.md) · [마운트 가림](../../experiments/mount_occlusion/README.md). |
| Phase II | [전체 실행](../../docs/archive/phase2_README.md) · [비교 결과](../../docs/archive/phase2_RESULTS.md) · [누출 감사](../../evaluation/audit/README.md) · [실영상 어댑터](../../perception/observations/README.md) · [리그](../../rig/README.md) · [시간](../../evaluation/timing/README.md) · [융합](../../pose/README.md) · [프로파일](../../evaluation/profiling/README.md) · [토큰과 라벨](../../pose/NEURAL_CONTRACTS.md). |
| Phase III | [전체](../../docs/archive/phase3_README.md) · [설치 비교](../../evaluation/LAYOUT_COMPARISON.md) · [현장 체크](../../rig/MOUNT_VALIDATION.md) · [기하 가시성](../../evaluation/layout_geometry/README.md) · [자세 실험](../../evaluation/layout_pose/README.md) · [선 ID](../../evaluation/edge_identity/README.md) · [자원 격리](../../evaluation/RESOURCE_ISOLATION.md) · [보류한 AMD 실험](../../experiments/amd/opencl/README.md) · [기존 실제 장치 기록](../../experiments/amd/opencl/observations/README.md). |
| Phase IV | [재현](../../evaluation/pose_benchmark/README.md) · [알고리즘 설계](../../evaluation/pose_benchmark/ALGORITHM_DESIGN.md) · [독립 시험](../../evaluation/pose_benchmark/ABLATION_STUDY.md) · [절제 실험](../../evaluation/pose_benchmark/ABLATION_STUDY.md) · [실패 분석](../../evaluation/pose_benchmark/FAILURE_ANALYSIS.md). |
| 보존 증거 | [전달 파일 목록·SHA-256](../../FULL_PACKAGE_MANIFEST.json) · [IV 시작 시점 목록](../../evaluation/pose_benchmark/provenance/before.json) · [기존 루트 README 사본](../../evaluation/pose_benchmark/provenance/README.before.md). |

설계의 출처는 [개발 이력](14_DEVELOPMENT_HISTORY.md), 팀원에게 필요한 당일 촬영 준비는 [현장 검증](15_PHYSICAL_VALIDATION.md)에서 찾는다.
