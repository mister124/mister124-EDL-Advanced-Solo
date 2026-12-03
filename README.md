# EDL Advanced — 1인 실습실 실행본

12주차 수업코드처럼 **모델 → 환경/학습 코드 → 설정 → 실행 → 평가** 순서로 찾을 수 있는 독립 저장소다. 원본 실습 파일은 `starter/week12/`에 바이트 그대로 보존했다. Advanced 환경은 원본 `week12_sac`을 덮어쓰지 않고 `edl_advanced/`에 구현했다.

| 12주차 형식 | 이 저장소의 Advanced 대응 |
| --- | --- |
| `models/`, `week12_sac/` | `starter/week12/models/` 원본 모델, `edl_advanced/` 단일 큐브 환경·보상·SAC·평가 |
| `config.yaml` | `configs/advanced.json` (26D 관측/6D 행동·30초 과제) |
| `run_on_cpu.py` | `scripts/run_experiment.py` (CPU 학습·로그·복구), `edl_advanced.evaluate` |
| 실습 README | [practice.md](practice.md)의 단계별 1인 순서와 `LAB_RUNBOOK.md` |

이 저장소는 기존 팀 저장소의 코드 출발점이다. **현재 가능한 것은 시뮬레이션 검사, scripted 물리 과제, SAC 학습·평가, 완전한 외부 JSON의 오프라인 변환과 모터 없는 정책 추론까지다.** 26D 관측의 학습용 cube XYZ/yaw는 시뮬레이터 상태에서 온다. 카메라의 XYZ/yaw 추정, 현재 설치된 ROS/driver에 대한 변환, 모터 제어, 실물 성공 판정은 아직 구현·검증되지 않았다. 그 단계가 완료된 것처럼 실행하지 않는다.

## 폴더

```text
starter/week12/       원본 config.yaml, models/, week12_sac/, run_on_cpu.py
starter/source_manifest.json  원본 파일별 크기·SHA-256
configs/advanced.json  Advanced 시뮬레이션·학습 설정
edl_advanced/         환경·관측·IK 후보·보상·SAC·평가·복구
scripts/              원본 확인·시뮬레이션·물리·학습·진단 명령
tests/                코드 회귀검사
docs/                 26D/6D 규격과 수업 근거
LAB_RUNBOOK.md         한 사람이 처음부터 현장까지 진행하는 순서
```

## 시작

저장소 루트에서 [practice.md](practice.md)의 0단계부터 실행한다. 각 단계에 기기, 프로젝트 폴더 설정, Codex/Cowork 프롬프트, 사용자 명령, 기대 출력, 다음 단계 게이트와 실패 처리가 있다. 세부 복구·하드웨어 주의사항은 [LAB_RUNBOOK.md](LAB_RUNBOOK.md)를 함께 본다.

## 검증 기준

- `scripts/verify_starter.py`: 원본 파일 전부의 크기와 SHA-256 일치.
- `scripts/check_simulation.py`: `model_check_passed`와 `model_loaded: true`.
- `.venv` 전체 unittest: 0개보다 많은 검사와 마지막 `OK`.
- `scripts/check_bounded_mission.py`: **oracle scripted 시뮬레이션**의 물리 가능성 검사. 학습된 정책의 성능으로 집계하지 않는다.
- `edl_advanced.evaluate`: 학습 run의 저장된 controller·서명·소스를 확인한 **RL 정책 평가**. 최종 seed 0~9는 `--final`로 별도 실행한다.
- `scripts/dry_run_policy.py`: 완전한 외부 JSON과 저장된 bounded 정책으로 26D 관측→행동→IK 미리보기를 계산한다. `motor_commands_sent: false`이며 ROS·실물 호환의 증거는 아니다.
- 실제 로봇 단계: 설치본·보정·모터 없는 추론·제한된 명령·전체 과제의 순서로 현장에서 실측해야 한다.

출처 및 원본 해시는 [starter/source_manifest.json](starter/source_manifest.json)을 따른다. 기존 팀 저장소 기준 커밋은 `4edd0ee32779dc4d47de0c21a6bad455595b29b9`다. 이 저장소에서 원본과 다른 Advanced 파일을 바꾸면 기존 정책 소스/서명 검사 및 재학습 필요성을 먼저 확인한다.
