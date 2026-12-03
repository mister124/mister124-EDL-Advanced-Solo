# EDL Advanced 현장 실습 순서

팀 역할을 나누지 않고 한 사람이 PC와 Jetson을 오가며 진행하는 순서다. 각 작업은 기기, 프로젝트 폴더, Codex/Cowork 프롬프트, 직접 명령, 기대 출력, 다음 단계 게이트, 실패 처리를 갖는다.

## 공통 규칙

- clone한 저장소 루트 자체를 Codex 또는 Cowork의 프로젝트 폴더로 연다.
- `starter/week12/`는 원본이므로 수정하지 않는다. `.venv/`, `runs/`, 모델·영상·로그는 Git에 넣지 않는다.
- scripted 물리 성공, RL 정책 성공, 실제 로봇 성공을 별도 기록한다.
- Jetson에 PC용 CPU PyTorch를 설치하지 않는다. 확인되지 않은 ROS/driver 명령은 추측하지 않는다.

## 0. 저장소 받기와 프로젝트 폴더 설정

기기: 인터넷이 되는 PC. 받은 자료 폴더: clone한 저장소 루트.

### Codex/Cowork 프롬프트

```text
이 폴더는 EDL Advanced 1인 실습 저장소 루트다. README.md, practice.md, AGENTS.md를 먼저 읽어줘.
OS·CPU 아키텍처·Python·Git 상태를 실제 명령으로 확인하고, 현재 폴더 밖과 실행 중인 학습/제어를 건드리지 마.
원본 starter/week12 파일은 수정하지 말고, 실행하지 않은 검사를 통과로 표시하지 마.
명령, 기대 출력, 실패 원인, 다음 단계 게이트를 기록해줘.
```

### 사용자 직접 실행

Windows PowerShell:

```powershell
git clone https://github.com/mister124/mister124-EDL-Advanced-Solo.git
Set-Location .\mister124-EDL-Advanced-Solo
git status --short --branch
git rev-parse HEAD
```

Ubuntu/macOS Bash·zsh:

```bash
git clone https://github.com/mister124/mister124-EDL-Advanced-Solo.git
cd mister124-EDL-Advanced-Solo
git status --short --branch
git rev-parse HEAD
```

기대 출력: 깨끗한 `main`과 HEAD SHA. 게이트는 이 루트를 프로젝트 폴더로 연 것이다. 실패하면 clone 경로와 오류를 보존한다.

## 1. 원본과 모델 검사

기기: 학습 의존성이 있는 PC. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 1번을 수행해줘. 프로젝트 .venv의 Python으로
scripts/verify_starter.py와 scripts/check_simulation.py를 실행하고,
starter/source_manifest.json의 원본 해시, model_check_passed, model_loaded를 확인해줘.
원본을 고치거나 자산을 추측으로 채우지 말고 실제 출력과 다음 게이트를 기록해줘.
```

### 사용자 직접 실행

Windows:

```powershell
.\.venv\Scripts\python.exe scripts\verify_starter.py
.\.venv\Scripts\python.exe scripts\check_simulation.py
```

Ubuntu/macOS:

```bash
./.venv/bin/python scripts/verify_starter.py
./.venv/bin/python scripts/check_simulation.py
```

기대 출력: `Starter provenance passed`, `model_check_passed`, `model_loaded: true`. 게이트는 해시와 모델 로드가 모두 통과하는 것이다. 실패하면 원본과 오류를 보존한다.

## 2. PC 가상환경과 전체 검사

기기: Windows 또는 Ubuntu/macOS PC. Jetson에서는 PC 설치를 하지 않는다.

### Codex/Cowork 프롬프트

```text
practice.md 2번을 진행해줘. OS·Python을 확인하고 PC용 .venv를 만들거나 기존 것을 보존해줘.
requirements-training.txt 설치, pip check, unittest discover를 실제 실행해줘.
Jetson에 PC용 torch를 설치하지 말고 Ran ... tests와 마지막 OK를 기록해줘.
```

### 사용자 직접 실행

Windows:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ubuntu/macOS:

```bash
python3.10 -m venv .venv
./.venv/bin/python -m pip install -r requirements-training.txt
./.venv/bin/python -m pip check
./.venv/bin/python -m unittest discover -s tests -v
```

기대 출력: `pip check` 오류 없음, `Ran ... tests`, 마지막 `OK`. 게이트는 테스트 수가 0보다 큰 것이다. 실패하면 설치 로그를 보존한다.

## 3. 26D/6D와 scripted 물리

기기: PC. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 3번을 실행해줘. 합성 contract replay와 bounded IK 미리보기,
새 이름의 중앙 scripted mission 1회를 실행해줘.
26D float32, motor_commands_sent, physics_steps, success/grasped/lifted/hold를 확인하고
이 결과를 RL 또는 실물 성공으로 표현하지 마.
```

### 사용자 직접 실행

Windows:

```powershell
.\.venv\Scripts\python.exe scripts\check_contract_replay.py --demo --candidate-ik
$check = "runs\checks\solo_central_$(Get-Date -Format yyyyMMdd-HHmmss).json"
.\.venv\Scripts\python.exe scripts\check_bounded_mission.py --episodes 1 --seed-start 12400 --output $check
```

Ubuntu/macOS:

```bash
./.venv/bin/python scripts/check_contract_replay.py --demo --candidate-ik
check="runs/checks/solo_central_$(date +%Y%m%d-%H%M%S).json"
./.venv/bin/python scripts/check_bounded_mission.py --episodes 1 --seed-start 12400 --output "$check"
```

기대 출력: replay는 26D float32, `motor_commands_sent: false`, `physics_steps: 0`; mission은 `success=True`, `grasped=True`, `lifted=True`. 실패하면 JSON과 trial 로그를 보존하고 멈춘다.

## 4. bounded SAC smoke와 모터 없는 추론

기기: 일반 터미널을 유지할 PC. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 4번을 진행해줘. 새 run 이름으로 bounded SAC smoke를 실행하고 저장·재로딩·1회 평가를 확인해줘.
scripts/dry_run_policy.py --demo도 실행해 motor_commands_sent=false와 정책/IK signature 일치를 확인해줘.
smoke 결과를 최종 RL 성능으로 표시하지 말고 기존 runs를 덮어쓰지 마.
```

### 사용자 직접 실행

Windows:

```powershell
$smoke = "solo_smoke_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts\run_experiment.py --run-name $smoke --controller bounded --smoke --steps 200 --seed 42
.\.venv\Scripts\python.exe -m edl_advanced.evaluate --run-dir "runs\$smoke" --episodes 1 --seed-start 20000
$dry = "runs\checks\solo_dry_$(Get-Date -Format yyyyMMdd-HHmmss).json"
.\.venv\Scripts\python.exe scripts\dry_run_policy.py --run-dir "runs\$smoke" --demo --output $dry
```

Ubuntu/macOS:

```bash
smoke="solo_smoke_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$smoke" --controller bounded --smoke --steps 200 --seed 42
./.venv/bin/python -m edl_advanced.evaluate --run-dir "runs/$smoke" --episodes 1 --seed-start 20000
dry="runs/checks/solo_dry_$(date +%Y%m%d-%H%M%S).json"
./.venv/bin/python scripts/dry_run_policy.py --run-dir "runs/$smoke" --demo --output "$dry"
```

기대 출력: run 종료 코드 0, `policy_saved_and_reloaded: true`, 평가 JSON, dry-run의 `motor_commands_sent: false`. 실패하면 run 폴더와 로그를 보존하고 같은 이름을 재사용하지 않는다.

## 5. baseline/improved 장기 학습과 평가

기기: 장시간 유지 가능한 PC 일반 터미널. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 5번을 진행해줘. baseline과 improved를 같은 controller, seed, step 예산으로 새 run 이름에 실행해줘.
완료 후 policy_final.zip, run_config.json, source/model SHA-256, 평가 JSON을 대조해줘.
장기 실행을 대신 완료했다고 주장하지 말고 중단 시 새 이름 복구 명령을 준비해줘.
```

### 사용자 직접 실행

Windows:

```powershell
$baseline = "solo_baseline_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts\run_experiment.py --run-name $baseline --controller bounded --reward baseline --steps 120000 --seed 42
$improved = "solo_improved_$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe scripts\run_experiment.py --run-name $improved --controller bounded --reward improved --steps 120000 --seed 42
```

Ubuntu/macOS:

```bash
baseline="solo_baseline_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$baseline" --controller bounded --reward baseline --steps 120000 --seed 42
improved="solo_improved_$(date +%Y%m%d-%H%M%S)"
./.venv/bin/python scripts/run_experiment.py --run-name "$improved" --controller bounded --reward improved --steps 120000 --seed 42
```

기대 출력: 각 run 종료 코드 0, 정책 ZIP, run config, source/model SHA-256. 중단 시 기존 run의 resume snapshot에서 새 이름으로 재개하고 기존 run은 덮어쓰지 않는다.

## 6. 최종 정책 평가와 실패 분석

기기: 학습 결과가 있는 PC. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 6번을 진행해줘. 선정 run의 source, controller, interface signature를 먼저 검증해줘.
validation 평가와 3 episode trace를 실행한 뒤, 최종 정책을 정하면 --final로 seed 0..9를 실행해줘.
0/10도 실제 결과로 남기고 smoke 정책은 final 평가에 사용하지 마.
```

### 사용자 직접 실행

Windows:

```powershell
$run = "runs\<선정된-run-이름>"
.\.venv\Scripts\python.exe -m edl_advanced.evaluate --run-dir $run --episodes 10 --seed-start 20000
$trace = "runs\checks\trace_$(Get-Date -Format yyyyMMdd-HHmmss).jsonl"
.\.venv\Scripts\python.exe scripts\diagnose_policy.py --run-dir $run --episodes 3 --seed-start 20010 --output $trace
.\.venv\Scripts\python.exe -m edl_advanced.evaluate --run-dir $run --final
```

Ubuntu/macOS:

```bash
run='runs/<선정된-run-이름>'
./.venv/bin/python -m edl_advanced.evaluate --run-dir "$run" --episodes 10 --seed-start 20000
trace="runs/checks/trace_$(date +%Y%m%d-%H%M%S).jsonl"
./.venv/bin/python scripts/diagnose_policy.py --run-dir "$run" --episodes 3 --seed-start 20010 --output "$trace"
./.venv/bin/python -m edl_advanced.evaluate --run-dir "$run" --final
```

기대 출력: validation JSON, trace JSONL, final JSON의 `final_seed_evaluation: true`, `episodes: 10`, seed 0~9. 결과가 0/10이어도 삭제하지 않는다.

## 7. Jetson/PC 현장 자료 확인

기기: Jetson은 장비 확인, PC는 저장소·분석. 두 기기는 동일 커밋을 사용한다.

### Codex/Cowork 프롬프트

```text
practice.md 7번을 진행해줘. Jetson과 PC의 OS/아키텍처/Python/ROS/JetPack,
camera와 motor device, driver 소스·버전·실행/종료 명령·토픽/메시지 타입을 실제 명령으로 확인해줘.
추측한 ROS node나 모터 명령을 만들지 말고 확인된 출력만 lab_hardware_inventory.md에 기록해줘.
이 단계는 설치본 확인이며 실제 제어 성공이 아니다. PC용 torch를 Jetson에 설치하지 마.
```

### 사용자 직접 실행

PC:

```powershell
git fetch origin main
git status --short --branch
git rev-parse HEAD
```

Jetson:

```bash
git fetch origin main
git status --short --branch
git rev-parse HEAD
uname -a
python3 --version
printenv ROS_DISTRO
ros2 topic list
```

기대 출력: 두 기기의 커밋 SHA, Jetson의 실제 ROS 배포판과 topic 목록. 게이트는 driver/토픽/메시지 타입/종료 방법이 실제 출력으로 확인된 것이다. 실패하면 장비 접근·권한·케이블 상태를 기록한다.

## 8. 실제 관측 JSON과 모터 없는 정책 추론

기기: Jetson에서 관측 수집, PC에서 정책 추론. 두 기기는 동일 커밋을 사용한다.

### Codex/Cowork 프롬프트

```text
practice.md 8번을 진행해줘. 실제 JointState와 검출 결과를 같은 시계의 완전한 JSON으로 준비해줘.
관절 이름/rad, cube base_link XYZ/yaw, detected, timestamp, previous_action을 확인해줘.
scripts/dry_run_policy.py --input으로 모터 송신 없는 추론을 실행하고 motor_commands_sent=false와 stale/missing rejection을 확인해줘.
픽셀을 XYZ로 바꾸거나 빈 값을 0으로 채우지 마.
```

### 사용자 직접 실행

Windows:

```powershell
$dry = "runs\checks\hardware_dry_$(Get-Date -Format yyyyMMdd-HHmmss).json"
.\.venv\Scripts\python.exe scripts\dry_run_policy.py --run-dir runs\<선정된-run-이름> --input <실측-json-경로> --output $dry
```

Ubuntu/macOS:

```bash
dry="runs/checks/hardware_dry_$(date +%Y%m%d-%H%M%S).json"
./.venv/bin/python scripts/dry_run_policy.py --run-dir 'runs/<선정된-run-이름>' --input '<실측-json-경로>' --output "$dry"
```

기대 출력: 성공 시 `motor_commands_sent: false`, `hardware_verified: false`, 정책/IK signature 일치, 6D action. stale·미검출·픽셀·단위 오류는 exit code 2이고 출력 파일이 없어야 한다. 게이트는 모터 명령 없이 실제 입력이 유효한 것이다.

## 9. 제한된 실제 명령과 전체 과제

기기: 실제 driver가 확인된 Jetson, PC는 정책 실행·기록. 동일 커밋을 사용한다.

### Codex/Cowork 프롬프트

```text
practice.md 9번을 진행해줘. 7번에서 확인된 실제 driver와 안전 제한만 사용해 제한된 명령 절차를 작성해줘.
먼저 모터 송신 없는 결과와 velocity/position/timeout/stop 동작을 확인하고 확인되지 않은 node나 명령을 만들지 마.
제한된 접근·그리퍼·상승 시험 후에만 pick→lift→transport→release→2초 hold를 반복해줘.
각 회차의 관측·action·joint timestamp·오류·영상 경로를 기록하고 실제 10회 성공은 RL 결과와 별도로 표시해줘.
```

### 사용자 직접 실행

실제 ROS/driver 명령은 7번에서 확인한 설치본의 명령으로만 실행한다. 이 저장소는 확인되지 않은 모터 명령을 제공하지 않는다.

PC 기록:

```powershell
git rev-parse HEAD
Get-Date -Format o
Test-Path <관측-json-경로>
```

Jetson 실행 전:

```bash
git rev-parse HEAD
date --iso-8601=seconds
test -f '<관측-json-경로>' && echo observation_file_ready
```

기대 출력: 사용 커밋·시각·관측 파일이 기록된다. 게이트는 driver의 제한/정지/timeout을 확인한 뒤 제한 동작만 실행하는 것이다. 실패하면 모터 명령을 중단하고 로그·영상·장비 상태를 보존한다.

## 10. 실습 종료·게시

기기: PC. 프로젝트 폴더: clone 루트.

### Codex/Cowork 프롬프트

```text
practice.md 10번을 진행해줘. 사용한 커밋, OS/기기, 명령, 결과 파일, 실패/복구 이력과
시뮬레이션·RL·실제 로봇 결과를 분리한 실습 기록을 작성해줘.
runs, 모델, 영상, 비밀값은 Git에 넣지 말고 git diff --check와 전체 unittest를 실행해줘.
```

### 사용자 직접 실행

Windows:

```powershell
git status --short --branch
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
git diff --check
git add README.md practice.md docs
git commit -m "docs: record field practice results"
git pull --rebase origin main
git push origin main
```

Ubuntu/macOS:

```bash
git status --short --branch
./.venv/bin/python -m unittest discover -s tests -v
git diff --check
git add README.md practice.md docs
git commit -m "docs: record field practice results"
git pull --rebase origin main
git push origin main
```

기대 출력: 테스트 마지막 `OK`, diff check 무출력, push 성공. 게이트는 `git status --short --branch`가 원격 main과 일치하는 것이다. 실패하면 force push하지 않는다.
