# 한 사람이 처음부터 이어가는 실습 순서

각 단계의 출력과 사용한 Git 커밋을 같은 실습 기록에 적는다. 다음 단계로 넘어가는 조건을 충족하지 못하면 해당 명령의 오류와 생성 파일을 보존한다. 시뮬레이션, 학습 정책, 실제 로봇 결과를 분리해 기록한다. 기존 실험 디렉터리를 덮어쓰지 않는다.

## 0. 기기와 저장소 확인

운영체제·아키텍처·Python을 확인하고 이 저장소 루트에서 시작한다. ROS와 로봇 driver는 실제로 확인된 Ubuntu/Jetson 환경에서만 실행한다.

**Windows PowerShell**

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture
py -0p
git status --short --branch
git rev-parse HEAD
```

**Ubuntu/macOS Bash·zsh**

```bash
uname -srm
python3.10 --version
git status --short --branch
git rev-parse HEAD
```

**다음 단계:** 실행 기기·OS·아키텍처·커밋이 확인되고 작업 트리의 기존 변경을 기록했다. **실패 시:** `.git`이 있는 저장소 루트로 이동한다. 실행 중인 학습/제어를 종료하거나 작업 폴더를 덮어쓰지 않는다.

## 1. 원본과 모델 확인

원본 12주차 파일의 크기·SHA-256을 확인한다. 현재 설치된 Python이 없다면 먼저 2단계에서 `.venv`를 만든 뒤 이 단계를 실행한다.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts/verify_starter.py
.\.venv\Scripts\python.exe scripts/check_simulation.py
```

**Ubuntu/macOS Bash·zsh**

```bash
./.venv/bin/python scripts/verify_starter.py
./.venv/bin/python scripts/check_simulation.py
```

**다음 단계:** `Starter provenance passed`, `model_check_passed`, `model_loaded: true`를 확인한다. **실패 시:** 빠진 자산·해시 불일치를 기록하고 원본을 임의로 수정하지 않는다. 모델 로드 실패는 라이브러리 버전과 기기를 함께 기록한다.

## 2. PC 가상환경과 전체 검사

새 PC에만 `.venv`를 만든다. 기존 `.venv`가 있으면 보존하고 버전부터 확인한다. 아래 PC용 설치 명령을 Jetson의 기존 NVIDIA/CUDA 환경에 적용하지 않는다.

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Ubuntu x86_64/macOS Bash·zsh**

```bash
python3.10 -m venv .venv
./.venv/bin/python -m pip install -r requirements-training.txt
./.venv/bin/python -m pip check
./.venv/bin/python -m unittest discover -s tests -v
```

**다음 단계:** `pip check`가 오류 없이 끝나고 `Ran ... tests`가 0보다 크며 마지막이 `OK`다. **실패 시:** OS·아키텍처·Python·실패한 패키지와 검사명을 기록한다. 설치 명령을 Jetson으로 복사하지 않는다.

## 3. 26D/6D와 물리 과제 검사

합성 관측의 형식과 bounded 제어의 중앙 물리 과제를 짧게 확인한다. 출력 파일 이름은 매번 새로 만든다.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts/check_contract_replay.py --demo --candidate-ik
$check = "runs/checks/solo_central_$(Get-Date -Format yyyyMMdd-HHmmss).json"
.\.venv\Scripts\python.exe scripts/check_bounded_mission.py --episodes 1 --seed-start 12400 --output $check
```

**Ubuntu/macOS Bash·zsh**

```bash
./.venv/bin/python scripts/check_contract_replay.py --demo --candidate-ik
check="runs/checks/solo_central_$(date +%Y%m%d-%H%M%S).json"
./.venv/bin/python scripts/check_bounded_mission.py --episodes 1 --seed-start 12400 --output "$check"
```

**다음 단계:** 오프라인 결과가 `observation_dtype: float32`, 관측 26개, `motor_commands_sent: false`이고 물리 결과가 `success=True`, `grasped=True`, `lifted=True`다. **실패 시:** JSON·trial 로그·서명·seed를 보존해 환경/IK/접촉 단계를 진단한다. scripted 성공은 RL 성공률이 아니다.

## 4. SAC 연결 검사

일반 터미널에서 새 이름의 bounded smoke run을 실행한다. 이는 저장·재로딩과 짧은 환경 연결 검사다.

**Windows PowerShell**

```powershell
$smoke = "solo_smoke_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts/run_experiment.py --run-name $smoke --controller bounded --smoke --steps 200 --seed 42
```

**Ubuntu/macOS Bash·zsh**

```bash
smoke="solo_smoke_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$smoke" --controller bounded --smoke --steps 200 --seed 42
```

**다음 단계:** `runs/<이름>/run_config.json`, 정책 ZIP, 복구 기록과 `runs/process_logs/<이름>.json`의 종료 코드 0을 확인한다. **실패 시:** 같은 run 이름으로 재시작하지 않고 원본 로그를 확인한다. smoke 정책은 최종 평가에 사용할 수 없다.

## 5. 새 baseline과 improved 학습

제어·설정·커밋·seed·예산을 기록하고 두 변형을 같은 조건으로 학습한다. 긴 실험은 관리 채팅 세션이 아닌 **계속 열어 둘 일반 터미널**에서 실행한다. 아래 명령은 120,000 step 예시이며 완료 전 결과를 성공률로 보고하지 않는다.

**Windows PowerShell**

```powershell
$baseline = "solo_baseline_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts/run_experiment.py --run-name $baseline --controller bounded --reward baseline --steps 120000 --seed 42
$improved = "solo_improved_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts/run_experiment.py --run-name $improved --controller bounded --reward improved --steps 120000 --seed 42
```

**Ubuntu/macOS Bash·zsh**

```bash
baseline="solo_baseline_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$baseline" --controller bounded --reward baseline --steps 120000 --seed 42
improved="solo_improved_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$improved" --controller bounded --reward improved --steps 120000 --seed 42
```

**다음 단계:** 각 run의 종료 코드 0, `policy_final.zip`, `run_config.json`, 소스 해시, 학습량을 확인한다. **실패 시:** 복구 스냅샷을 보존하고 `--resume-from <기존 run>/resume/latest.json`을 **새 run 이름**에 사용한다. 중단된 에피소드는 재개 시 초기화된다. 원래 run 폴더를 덮어쓰지 않는다.

## 6. 정책 평가·실패 단계 분석

두 run의 실제 이름을 지정해 같은 검증 seed로 평가한다. `--run-dir`은 5단계에서 완료된 폴더다.

**Windows PowerShell**

```powershell
$run = "runs/<완료된-run-이름>"
.\.venv\Scripts\python.exe -m edl_advanced.evaluate --run-dir $run --episodes 10 --seed-start 20000
$trace = "runs/checks/solo_trace_$(Get-Date -Format yyyyMMdd-HHmmss).jsonl"
.\.venv\Scripts\python.exe scripts/diagnose_policy.py --run-dir $run --episodes 3 --seed-start 20010 --output $trace
```

**Ubuntu/macOS Bash·zsh**

```bash
run='runs/<완료된-run-이름>'
./.venv/bin/python -m edl_advanced.evaluate --run-dir "$run" --episodes 10 --seed-start 20000
trace="runs/checks/solo_trace_$(date +%Y%m%d-%H%M%S).jsonl"
./.venv/bin/python scripts/diagnose_policy.py --run-dir "$run" --episodes 3 --seed-start 20010 --output "$trace"
```

**다음 단계:** 정책 해시·controller·서명·성공률과 grasp/lift/종료 원인을 두 변형에서 같은 seed로 비교한다. **실패 시:** 평가의 소스/서명 거부를 우회하지 않는다. trace의 물리 내부 상태는 진단 전용이며 정책 입력이 아니다.

## 7. 최종 시뮬레이션 평가

선정 정책의 코드·설정·모델 SHA-256을 고정한 뒤 최종 seed 0~9를 한 번 평가한다. 영상 기록 도구는 현재 구현되지 않았으므로 필요하면 먼저 구현·검사한다.

**Windows PowerShell**

```powershell
$run = "runs/<선정된-run-이름>"
.\.venv\Scripts\python.exe -m edl_advanced.evaluate --run-dir $run --final
```

**Ubuntu/macOS Bash·zsh**

```bash
run='runs/<선정된-run-이름>'
./.venv/bin/python -m edl_advanced.evaluate --run-dir "$run" --final
```

**다음 단계:** `evaluation_final.json`의 `final_seed_evaluation: true`, `episodes: 10`, seed 0~9와 성공/실패를 확인한다. **실패 시:** 모델·서명·소스가 다른 이유를 고친 뒤 새 평가 경로를 사용한다. 평가가 0/10이어도 완료된 시험 기록으로 보존하고 성공으로 바꾸지 않는다.

## 8. 실습실 하드웨어 연결 — 현재 자료와 구현 필요

이 단계는 이 저장소만 clone해서 바로 실행할 수 없다. 현재 실제 카메라→base_link cube XYZ/yaw, ROS JointState/driver 연결, 6D 행동→실제 관절 명령, 모터 송신 없는 정책 추론, 속도·timeout 처리, 영상 기록이 구현·검증되지 않았다. 특정 ROS node나 모터 명령을 추측해 실행하지 않는다.

실습실에서 한 사람이 다음 순서로 실제 설치본과 측정값을 확보하고, 그 결과에 맞는 코드를 추가·검사한다.

1. Jetson/PC의 OS·ROS·Python·장치·driver 소스/버전·실행/종료 명령·토픽/타입을 확인한다. Jetson의 NVIDIA torch 환경을 PC용 설치로 바꾸지 않는다.
2. 모터 송신 없이 timestamp가 있는 관절 6개와 검출 결과를 수집한다. 관절 이름·rad·영점/부호·시계 기준을 검증한다.
3. 카메라 XY 보정과 Z/yaw 추정을 구현하고 기준 물체의 base_link 실측 오차, 가림·미검출·오래된 입력 거부를 확인한다. 픽셀값을 XYZ로 대체하지 않는다.
4. [docs/contract.md](docs/contract.md)와 [docs/contract_replay.md](docs/contract_replay.md)의 26D 입력·6D 행동/IK를 완전한 실제 측정 JSON에 적용한다. 선정한 bounded run의 정책 해시·서명·추론 결과를 기록하되 모터에는 보내지 않는다. 먼저 합성 입력으로 명령 연결을 검사한다.

   **Windows PowerShell**

   ```powershell
   $dry = "runs/checks/dry_run_$(Get-Date -Format yyyyMMdd-HHmmss).json"
   .\.venv\Scripts\python.exe scripts/dry_run_policy.py --run-dir runs/<선정된-run-이름> --demo --output $dry
   # 실측 JSON을 확보한 뒤 --demo 대신 --input <실측-JSON-경로> 사용
   ```

   **Ubuntu/macOS Bash·zsh**

   ```bash
   dry="runs/checks/dry_run_$(date +%Y%m%d-%H%M%S).json"
   ./.venv/bin/python scripts/dry_run_policy.py --run-dir 'runs/<선정된-run-이름>' --demo --output "$dry"
   # 실측 JSON을 확보한 뒤 --demo 대신 --input '<실측-JSON-경로>' 사용
   ```

   **다음 단계:** 출력의 `motor_commands_sent: false`, 정책/IK 서명 일치, `candidate_ik.accepted`와 값의 범위를 확인한다. **실패 시:** stale/미검출/좌표·단위 오류를 고치기 전까지 모터 명령으로 전환하지 않는다. 합성 demo는 실물 호환 증거가 아니다. 차원이 같아도 좌표·의미가 바뀌면 재학습 영향을 검토한다.
5. 실제 driver 제한·그리퍼 각도·주기·속도·timeout/단절을 측정한 뒤 제한된 명령부터 시험한다. 마지막에 파지→상승→운반→완전 해제→영역 내 2초 유지의 전체 10회 시험과 영상/로그를 기록한다.

**다음 단계:** 각 단계의 코드 위치, 실행 명령, 사용 기기, 원본 출력과 오차/지연을 확인한 뒤에만 다음 단계로 간다. **실패 시:** 명령 송신을 중단하고 장비 상태·로그를 보존한다. 이 문서의 순서 자체는 실물 검증 결과가 아니다.
