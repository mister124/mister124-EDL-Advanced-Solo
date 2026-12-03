# 수업 자료·기존 실습 보고서로 복원한 공통 규격

검토: A 박진성, 2026-12-03. 사용자가 PC·Jetson 환경을 계속 동일하게 사용했다고 확인한 전제에서, 2·3·4·5·7·9·10·11·12주차 보고서 9개와 저장된 1~5주차 슬라이드, 7·9~13주차 배포 ZIP의 슬라이드·설명·설정·관련 코드를 대조했다. 배포 ZIP 안의 문서 주차와 실제 보고서 주차가 다르므로 아래는 **보고서 주차**를 우선한다.

이는 기존 팀 저장소의 과거 수행 기록과 배포 코드 분석이며 현재 실습실 설치본 확인을 대신하지 않는다. starter 원본은 수정하지 않았다. [현재 정책 규격](contract.md)과 [현장 확인 순서](../LAB_RUNBOOK.md)를 함께 본다.

## 근거의 구분

- **과거 실행 확인:** 보고서의 결과에 성공 동작이 명시됨. 오늘 장비에 접속해 다시 측정한 결과는 아님.
- **배포 코드 확인:** 수업 설정·구현에서 값을 확인함. 학생 계정 설치본과의 완전한 일치는 추가 대조 대상.
- **환경 연속성에 따른 유력한 기준:** 사용자 설명과 여러 주차 자료가 일치함. 설치 버전·IP·보정값을 새로 측정한 것으로 쓰지 않음.
- **추가 구현/실측 필요:** 자료에서 제공하지 않거나 현재 Advanced 연결에 별도 변환이 필요함.

## 1. 재사용 가능한 환경과 인터페이스

| 항목 | 복원한 값 | 근거와 상태 |
| --- | --- | --- |
| PC 수업 환경 | Windows의 WSL2 Ubuntu 22.04, ROS 2 Humble; ROS 연동 Python 3.10 | 2주차 슬라이드 6, 2주차 배포 `practice.md`; 10주차 보고서 1쪽·배포 `practice.md`의 Python 3.10 절차. OS/Python 숫자는 배포 기준, 보고서는 WSL 사용 확인 |
| Jetson ROS 경로 | `~/ros2_base/install/setup.bash` | 4주차 보고서 2쪽. PC는 `/opt/ros/humble/setup.bash`; 경로가 서로 달라도 정상 |
| 네트워크 | Ethernet 직접 연결, 같은 IPv4 서브넷, 마스크 `255.255.255.0`, WSL mirrored networking | 4주차 보고서 1·3쪽의 준비 및 통신 성공. 고정 IP 숫자는 자료로 복원하지 못함 |
| ROS 환경 | `ROS_DOMAIN_ID=6`, `ROS_LOCALHOST_ONLY=0`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` | 4주차 보고서 1·3~5쪽. Domain/QoS 변경 및 복구까지 과거 실행 확인 |
| 관절 이름·기준 순서 | `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` | 3·4·5·7·10주차 `joints.yaml`의 순서 동일. 보고서의 실제 6관절 수신 기록과 일치. 수신 시에는 여전히 `name`으로 정렬 |
| 서보 연결 | ID 1~6, `/dev/ttyACM0`, 1,000,000 baud, 4096 ticks/rev, center 2048 | 4주차 보고서 2쪽 및 모든 해당 설정. STS3215는 배포 YAML의 모델 명칭 |
| 관절 단위·변환 | rad; `q = sign × (tick−2048) × 2π/4096 + zero_offset_rad` | 배포 `hardware_interface.py`; 3·4·5주차 보고서의 rad 출력/제어 확인. YAML은 전 관절 sign=+1, offset=0; 실물 영점·축의 정확성까지 측정한 기록은 아님 |
| 관절 목표 | `/joint_targets`, `sensor_msgs/msg/JointState`, `name`과 절대 관절각 `position` | 5주차 보고서 2~4쪽의 실제 단일·다중 관절 제어, 7·10주차에서 재사용. XYZ 증분이나 정규화 Action을 직접 받는 토픽이 아님 |
| EEF 위치 | `/ee_pose`, `geometry_msgs/msg/PoseStamped`, `base_link` 기준 m | 7주차 보고서 1~3쪽에서 FK 동작 확인; 메시지 타입·frame은 `fk_solver.py`로 확인. 좌표계 자세 차이는 아래 참조 |
| EEF 목표 | `/target_pose`, `PoseStamped`의 절대 XYZ와 pitch; `/gripper_open`은 Bool | 7주차 보고서와 `joystick_to_pose.py`, `ik_solver.py`. XYZ/pitch→IK 구현이 이미 존재함 |
| 비전 모델·실행 | `~/week7`, `week07_vision_control`, `object_detection.launch.py`; `vision_pose_best.pt`와 `.vision.json` | 9주차 보고서 1~4쪽. Jetson GPU 학습·실시간 추론·ROS 출력까지 과거 실행 확인. 학습 완료 가중치 자체는 배포 자료에 포함되지 않음 |
| 비전 출력 | `/vision/{cube1,cube2,tip}/pixel`: PointStamped의 픽셀 x/y; `/detected`: Bool | 9주차 보고서 3쪽과 `yolo_object_detector.py`. frame=`top_camera_pixel`; z는 깊이로 채우지 않음. 미검출 때 detected=False, 새 pixel은 미발행 |
| 카메라 배포 기준 | CSI sensor 0, `nvarguscamerasrc`/GStreamer, 입력 1920×1080@30, 출력 640×480, 발행 설정 20Hz; `/top_cam`: Image | `vision.yaml`, `vision_common.py`, `top_camera_publisher.py`. 보고서는 상단 카메라 사용 확인; 실제 센서 모델명·실측 FPS는 미기재 |
| Jetson GPU 배포 기준 | NVIDIA torch 2.4 / CUDA 12.2 유지, torchvision 0.19.0 CUDA 빌드, Ultralytics 8.3.253 | 비전 배포 `practice.md`. 9주차 보고서는 CUDA 및 torchvision 연산 성공 확인. 정확한 설치 빌드·JetPack·Jetson OS 버전은 출력 수집 필요. PC용 torch 2.9.1 CPU 환경을 Jetson에 덮어쓰지 않음 |

## 2. 같은 장비여도 주차별로 달라진 값

| 보고서 주차 / 프로그램 | 관절 상태 | 토크 제어 | 상태 / 제어 설정 주기 | 속도·단절 처리 |
| --- | --- | --- | --- | --- |
| 3주차 publisher | `/joint_states` JointState | 읽기 전용 | 20Hz / 없음 | 보고서에서 약 20Hz 측정 |
| 4주차 publisher | `/joint_states` JointState | 읽기 전용 | 로더 기본 50Hz / 없음 | YAML에 publish_hz 없음. 50Hz는 설정이며 실측 아님 |
| 5주차 joint_controller | `/joint_states` JointState | `/safety/torque_enable` Bool 토픽 | 20 / 30Hz | max_vel `[.35,.35,.35,.45,.55,.60]` rad/s; 10Hz heartbeat |
| 7주차 arm_driver | `/joint_states` JointState | 같은 Bool 토픽 | 50 / 100Hz | max_vel `[1,1,1,1.5,2,2]` rad/s; 300ms 미수신 시 마지막 **명령 위치** hold; 10Hz heartbeat |
| 10주차 arm_io | `/real/joint_states` JointState | `/robot/set_torque` SetBool 서비스 | 20 / 30Hz | max_vel은 5주차와 동일; 10Hz heartbeat. 배포 arm_io에는 7주차의 명령 수신 timeout이 없음 |

7주차 상위 노드는 조이스틱 목표 갱신 25Hz, IK 60Hz이다. `/joy` 0.5초 미수신 → 목표 발행 중단, 목표 0.25초 경과 → IK 명령 발행 중단, driver 300ms 미수신 → hold가 보고서 4쪽에 기록돼 있다. 이 기능을 10주차 `arm_io`의 특성으로 옮겨 적으면 안 된다. 모든 주기는 명시된 실측 외에는 설정값이다.

따라서 20Hz를 '수업 장비 전체의 고정 제어 주기'로 확정하지 않는다. 재사용할 드라이버를 정하고 상태 수신·정책 추론·명령 송신·서보 내부 루프의 주기를 따로 정해야 한다. 토크 토픽과 토크 서비스도 동시에 쓰는 단일 규격이 아니다.

## 3. 관절 제한과 그리퍼

5·7·10주차 배포 설정에서 아래 관절 제한은 같다. 현재 MuJoCo joint/actuator 교집합 한계와도 반올림 수준에서 일치한다. 실제 장비의 충돌 없는 작업영역이나 현재 영점까지 보증하지는 않는다.

| 관절 | lower ~ upper (rad) |
| --- | --- |
| shoulder_pan | −1.91986 ~ 1.91986 |
| shoulder_lift | −1.74533 ~ 1.74533 |
| elbow_flex | −1.69 ~ 1.69 |
| wrist_flex | −1.65806 ~ 1.65806 |
| wrist_roll | −2.74385 ~ 2.84121 |
| gripper | −0.174533 ~ 1.74533 |

7주차 `ik_solver.py:35~36`은 open=0.80rad, closed=0.00rad이다. 현재 시뮬레이션 scripted 검사는 open=0.60rad, 파지 약 0.08rad을 쓴다(`scripts/test_grasp.py`, `test_pick_place.py`). **큰 각도 쪽이 열림이라는 방향은 일치하나 목표각은 다르다.** 정책 Action의 −1/+1은 닫힘/열림 상태 라벨이 아니라 `[-0.05, 0.6]`의 절대 관절각으로 변환된다. 실물 그리퍼의 접촉·파지 각도는 실제 큐브를 사용해 확인한다.

## 4. FK를 재사용할 수 있는 범위

7주차 `kinematics.py`에는 5개 arm 관절과 고정 gripper frame의 변환이 있다. gripper 모터 관절은 arm FK에서 제외한다. 이 코드를 수정하지 않고 현재 `AdvancedEnv`의 `gripperframe` site와 직접 비교했다.

- 실행 환경: 프로젝트 `.venv`, MuJoCo 정운동학만 수행. 실제 로봇 실행 아님.
- 입력: 영각 자세 1개 + `default_rng(1203)`로 수업 관절 한계에서 뽑은 20개, 총 21개 자세.
- 최대 XYZ 차이: `3.3001213569205037e-06 m` (약 0.0033mm). 모델상의 제어점 위치는 일치함.
- 회전행렬은 같지 않음: 수업 마지막 고정 연결 rpy=`[0,π,0]`, MuJoCo site quat≈`[.707107,0,.707107,0]`. 영각과 별도 자세 `[.3,-.7,1.2,.1,-.4]`에서 `R_course.T @ R_sim`은 약 `Ry(-π/2)`, 상대 회전 약 90도. 링크 상수 반올림에 따른 작은 차이도 있음.

위치는 기존 FK를 바탕으로 연결할 수 있지만 Pose quaternion/pitch/도구 축은 그대로 같다고 가정하지 않는다. 9주차의 검출 tip은 고정 손끝, 이전 SAC의 손끝 관측은 `moving_fingertip`, 현재 Advanced의 EEF는 `gripperframe`이다. 세 점을 같은 것으로 간주하지 않는다. 과거 실물 FK 동작 확인과 모델 수치 비교는 물리 장착 오차·하중 변형의 측정이 아니다.

## 5. 평가안으로 이미 정해진 공통 조건

`TERM_PROJECT.pdf` 1~4쪽은 팀 제안이 아닌 수업 공통 조건이다. 같은 실제 장비를 쓴다는 사용자 설명과도 일치한다.

- 수업 로봇·작업판·한 변 25mm 큐브, 체커 한 칸 60mm.
- base_link 원점은 빨간 인쇄점이 아님. 빨간 점은 `(0.270, 0.000)m`; 탑뷰 위쪽 +X, 왼쪽 +Y.
- Advanced 초기 중심 X `[0.270,0.330]`, Y `[-0.060,0.060]`m, yaw `[-π,π]`; 시작 배치 오차 각 축 ±5mm 이내.
- 목표 중심 `(0.390,0.000)m`, 50×50mm 정사각형. 전체 밑면이 들어가야 함.
- 빈 그리퍼·비접촉 시작, 파지→상승→운반→놓기→완전 해제→2초 유지, 유지까지 30초 이내.

따라서 큐브 크기·목표·시간을 다시 자유롭게 합의할 필요는 없다. 실물에서 이 좌표를 관측·제어·판정하는 방법을 구현하고 대조할 필요가 있다. 작업판 기준점과 알려진 간격은 픽셀→평면 XY 보정에 활용할 수 있는 근거지만, 현재 보정행렬이 제공됐다는 뜻은 아니다.

## 6. 남은 실물 연결과 담당 확인

| 남은 항목 | 자료로 해결되지 않는 부분 / 다음 작업 |
| --- | --- |
| 실행본 선택 | C가 7주차 arm_driver 또는 10주차 arm_io 등 현재 사용할 설치본·설정 경로를 명시. 이에 맞춰 상태 토픽·토크 인터페이스·timeout 선택 |
| 카메라→base_link XY | 작업판 기준점으로 보정하고 실제 알려진 위치에서 오차 확인. 영상 크기·crop·카메라 위치가 바뀌면 재검사 |
| 높이 Z·회전 yaw | 기존 검출은 cube bbox 중심 픽셀이고 yaw/깊이를 내지 않음. 바닥 평면 보정만으로 들어 올린 큐브의 Z를 측정할 수 없음. 추정 방법 또는 관측 설계 변경 필요 |
| 26D 관측 구성 | 관절/FK/상대위치/이전 행동/시간은 기존 코드로 준비 가능. cube XYZ/yaw와 현재 EEF 기준을 먼저 맞춰야 전체 26D가 성립 |
| 6D 행동 변환 | XYZ 증분→수락된 EEF 목표→IK→절대 JointState, 손목 증분 및 연속 그리퍼 목표 처리. 7주차 IK는 pitch 제어·wrist_roll 유지·그리퍼 Bool이라 현재 6D를 그대로 지원하지 않음 |
| 유실·지연 | detected=False와 pixel timestamp를 함께 확인해 오래된 좌표 재사용 차단. 관측 유실→정책 중단→선택 driver의 hold/정지 연결을 점검 |
| 정책 호환 | 11주차 보고서 6D/3D, 12주차 보고서 15D/3D, 현재 26D/6D는 서로 다름. 이전 밀기 SAC의 성공/가중치는 Advanced 성능·재사용 근거가 아님. B의 실제 정책·정규화·버전 확인 필요 |

원인이 확인된 규격 차이는 A/B/C 검토 후 연결 코드에 반영한다. 이번 정리는 현재 환경 버전·학습 규격·보상·제어 상수를 변경하지 않는다.

## 원본 위치 찾기

배포 자료는 Git에 넣지 않는다. 로컬 `course_materials/extracted/`에서 다음 파일명을 찾으면 된다.

| 근거 | 원본 위치 |
| --- | --- |
| PC 기본 환경 | `2주차제공파일/**/practice.md`, `week2_ROS2_basic1.pptx` |
| 통신 | `4주차 제공파일/**/source_code/`, `week4_ROS2_pc_jetson_comm.pptx` |
| 5주차 관절 제어 | `제공 파일/source_code/{joints.yaml,hardware_interface.py,joint_controller.py}` |
| 7주차 IK/FK·driver | `7주차 수업자료-20261202/source_code/` |
| 9주차 비전 | `9주차 수업 자료-20261202/**/source_code/week07_vision_control/`, 같은 배포 폴더의 `practice.md` |
| 10주차 arm_io | `10주차 수업 자료-20261202/**/source_code/{arm_io.py,hardware_interface.py,joints.yaml}` |
| 11~13주차 RL 자료 | `11주차 수업 자료-20261202/`, `12주차 수업 자료-20261202/`, `13주차 수업자료-20261202/` |
| 공통 평가 조건 | `course_materials/TERM_PROJECT.pdf` 1~4쪽 |

실습 보고서 근거는 사용자가 제공한 6조 PDF 원본의 해당 주차·쪽수다. 배포 설명의 주차가 보고서보다 1~2주 작게 표시된 경우 패키지 이름과 실제 기능을 함께 대조했다.
