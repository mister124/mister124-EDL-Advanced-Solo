# 실제 연결 전 오프라인 규격 점검

OS별 설치·셸 선택은 [1인 실행 순서](../LAB_RUNBOOK.md)를 따른다. Windows는 PowerShell, Ubuntu/macOS는 Bash 블록 중 하나만 실행한다. ROS·드라이버 명령은 Ubuntu/Jetson에서 실행하며 PC용 torch 설치를 Jetson에 적용하지 않는다.

`edl_advanced/contract_replay.py`와 `scripts/check_contract_replay.py`는 아직 없는 ROS/모터 코드와 분리된 입력·출력 대조 도구다. [수업 근거표](course_contract_evidence.md)의 관절 이름·rad·절대 JointState와 현재 [26D/6D 규격](contract.md)을 코드로 대조한다. 기존 학습·평가·환경 버전은 바꾸지 않는다.

## 지금 실행 가능한 검사

PowerShell, 저장소 최상위에서:

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts/check_contract_replay.py --demo
.\.venv\Scripts\python.exe scripts/check_contract_replay.py --demo --candidate-ik
```

**Ubuntu / macOS Bash·zsh** — Jetson은 확인된 프로젝트 Python 사용, PC용 설치 제외

```bash
./.venv/bin/python scripts/check_contract_replay.py --demo
./.venv/bin/python scripts/check_contract_replay.py --demo --candidate-ik
```

`--demo`는 시뮬레이터로 생성한 **합성 입력**이다. 카메라·Jetson·실제 정책 성공의 증거가 아니다. 물리 step도 진행하지 않는다. 출력에는 `offline_only=true`, `hardware_verified=false`, `motor_commands_sent=false`, `source=synthetic_simulator_fixture`에 해당하는 출처가 남는다.

외부 입력 JSON을 준비한 뒤:

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts/check_contract_replay.py --input .tooling/record.json --output runs/contract_replay_새이름/report.json
```

**Ubuntu / macOS Bash·zsh** — Jetson은 확인된 프로젝트 Python 사용, PC용 설치 제외

```bash
./.venv/bin/python scripts/check_contract_replay.py --input .tooling/record.json --output runs/contract_replay_새이름/report.json
```

출력 경로는 매번 새 이름을 사용한다. 기존 파일은 덮어쓰지 않으며 검사가 거부되면 종료 코드 2와 원인을 출력한다. 입력·상세 로그는 일반 Git 커밋에서 제외한다.

## 입력 형식

아래 숫자는 형식 설명용 예시이며 실물 측정값이 아니다. 카메라 UV를 `xyz_m`에 복사하지 않는다.

```json
{
  "source": "format_example_not_hardware_measurement",
  "now_s": 100.0,
  "elapsed_s": 0.0,
  "joint_state": {
    "name": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
    "position": [0.0, -0.767110505, 1.51528516, 0.0, 0.0, 0.6],
    "angle_unit": "rad",
    "stamp_s": 100.0
  },
  "cube": {
    "detected": true,
    "xyz_m": [0.30, 0.0, 0.0125],
    "yaw_rad": 0.0,
    "frame_id": "base_link",
    "position_unit": "m",
    "angle_unit": "rad",
    "stamp_s": 100.0
  },
  "previous_action": [0, 0, 0, 0, 0, 0],
  "action": [0, 0, 0, 0, 0, 1]
}
```

- `joint_state`는 6관절 모두를 포함한다. `name`과 `position`의 배열 순서는 자유이며 이름을 기준으로 A의 순서에 맞춘다.
- 관절 단위는 rad이며 중복·누락·알 수 없는 이름·비유한 값·모델 한계 밖 관절값은 거부한다. 이 모델 한계는 실물 충돌 안전성의 보증이 아니다.
- cube는 검출된 base_link 기준 XYZ(m)와 yaw(rad)가 모두 필요하다. yaw·Z 누락 시 0이나 바닥 높이로 자동 대체하지 않는다. 물체 작업영역 밖 입력도 거부한다.
- `now_s`와 두 `stamp_s`는 **같은 시계 기준의 초**다. ROS 시각과 `monotonic()`을 섞지 않는다. 시계 동기화는 이 도구에서 수행하지 않는다.
- `--max-age-s`의 기본 0.25초는 오프라인 입력 거부 기준이며 합의된 실제 센서 지연·서보 주기가 아니다. 미래 시각과 기준을 넘는 오래된 관절/물체 관측은 거부한다.
- `elapsed_s`는 trial 시작 이후 경과 시간이고 0 이상 30 미만이어야 한다. 30초부터 새 동작을 해석하지 않는다. 실제 노드의 정지·hold 명령은 별도 구현 대상이다.
- `previous_action`은 이전 정책 Action 6개다. 이전 관절 목표 6개가 아니다. 시작 시 0, 이후 실제 정책 실행 경로와 동일하게 갱신한다. 이 도구는 기록을 재생할 뿐 이전 행동/목표를 누적하지 않는다.
- `action`과 `previous_action`은 모두 유한한 6개 값, 범위 [-1,1]이어야 한다.

## 출력의 의미

| 출력 | 의미 |
| --- | --- |
| `observation` | 현재 `observation.build()`를 그대로 사용한 정규화 26D float32 값 |
| `eef_base_xyz_m` | 측정 관절각을 현재 MuJoCo 모델에 넣어 FK한 gripperframe 위치. 물리 step이나 수업 Pose quaternion을 복사하지 않음 |
| `action_intent.eef_target_xyz_m` | 측정 FK에서 XYZ에 8/8/6mm 스케일을 적용하고 현재 작업영역으로 제한한 절대 위치 요청 |
| `action_intent.wrist_target_rad` | 측정 wrist_flex/roll에 각 최대 0.1rad 증분을 적용한 목표 |
| `action_intent.gripper_target_rad` | Action[-1]의 절대 매핑 −1→−0.05rad, +1→0.60rad. 실물 그리퍼 보정값 아님 |
| `reference_interface_signature` | 정규화/기본 행동 해석을 대조할 현재 시뮬레이션 규격. 실물 호환 승인 서명이 아님 |

`action_intent`는 `/joint_targets`에 그대로 보낼 수 있는 6관절 명령이 아니다.

`--candidate-ik`를 명시하면 별도 bounded IK/FK 후보로 **명령 미리보기**를 계산한다. 후보 서명은 기본 환경과 다르다. 최종 관절 제한을 적용한 명령의 FK와 수락된 목표의 오차를 함께 출력한다. 실패 시 내부 solver가 그리퍼 목표를 반환하더라도 외부 `joint_target_preview`는 null이다. 전체 trial 성공이나 실제 제어 안전성은 검사하지 않으며, 하드웨어 속도 제한도 적용하지 않는다. 기존 정책이 후보와 호환된다는 뜻이 아니다.

## C와 B가 이어받을 지점

- C: 선택한 driver의 JointState와 보정된 cube 관측을 위 형식으로 기록. 현재 픽셀 검출만 있는 경우 먼저 XYZ/yaw 추정·보정 구현이 필요하다. 검출 False와 timestamp를 함께 전달한다.
- C: IK 미리보기를 모터 송신에 연결하기 전에 드라이버별 속도·timeout·토크 API와 그리퍼 실물 목표를 검증한다. 본 도구에는 ROS/serial import나 발행 경로가 없다.
- B: 실제 정책·정규화·학습 환경 서명을 대조한다. 본 도구는 모델을 읽거나 추론하지 않는다. 후보 채택과 재학습 결정은 별도 검토한다.

검사: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
