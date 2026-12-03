# EDL Advanced Solo

- 이 저장소는 한 사람이 12주차 원본 코드부터 Advanced 시뮬레이션·학습·현장 연동을 순서대로 수행하는 작업본이다. 시작 절차는 `LAB_RUNBOOK.md`를 따른다.
- `starter/week12/`의 원본 파일은 수정하지 않는다. `scripts/verify_starter.py`와 `starter/source_manifest.json`으로 크기·SHA-256을 검사한다.
- 현재 26D 관측/6D 행동은 시뮬레이션 시제품이다. cube XYZ/yaw는 시뮬레이터 상태이며 실제 카메라 추정과 ROS/모터 경로는 구현·검증 전이다.
- scripted 물리 성공과 학습 정책 평가를 별도로 기록한다. smoke 정책을 최종 성능으로 보고하지 않는다.
- PC별 `.venv`를 만들고 그 Python으로 `python -m unittest discover -s tests -v`를 실행한다. Jetson의 기존 NVIDIA/ROS 설치를 PC용 torch 명령으로 덮어쓰지 않는다.
- 장기 학습은 일반 터미널에서 `scripts/run_experiment.py`로 실행한다. 기존 run을 덮어쓰지 않고 복구는 새 이름으로 시작하며 중단 에피소드가 초기화됨을 기록한다.
- `runs/`, `.venv/`, 모델·영상·로그·장비 비밀값을 일반 Git 커밋에 넣지 않는다.
- 실측을 받으면 좌표·단위·주기·IK·성공 판정의 변경 전후와 정책/재학습 영향을 문서에 적는다. 모터 없는 검사 다음에 제한된 실제 제어를 진행한다.
