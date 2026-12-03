# 최신 수업 제공 코드 — 원본 보존

출처: 다운로드 폴더의 `13주차 수업자료-20261202.zip` →
`12주차 제공 파일.zip` → `source_code/`.

원본 `source_code`의 파일은 수정하지 않고 복사했다. 이 README는 프로젝트에서 추가했다.
상위 `source_manifest.json`에 원본 파일별 크기와 SHA-256을 기록했다.

## 용도와 제한

`week12_sac.env.MovingJawContactEnv` (`PushEnv` 별칭)는 두 큐브 밀기·접촉 실습이다.
6조의 Advanced Pick-and-place 완성 코드가 아니다.
`reward.py`, `train.py`, `evaluate.py`에 TODO 1~6이 남아 있다.
원본 실행은 TODO에서 중단될 수 있으며, 원본의 접촉 성공을 Advanced 성공으로 보고하지 않는다.

## 보존한 구성

- `config.yaml`: 실습 Task, 학습, 평가 설정.
- `requirements.txt`: 수업에서 지정한 버전. 설치·호환성을 이 세션에서 검증하지 않았다.
- `models/`: MuJoCo XML, 메시·텍스처 자산.
- `week12_sac/`: 환경, 관측, 보상, SAC 학습·평가·시각화 코드.
- `run_on_cpu.py`: Windows에서 허용된 논리 CPU 하나에 실행을 고정하는 보조 도구.

Advanced 구현은 별도 패키지에서 진행하고 필요한 모델·IK·학습 구조를 재사용한다.
원본의 120,000 Step·100회 시나리오 평가 규정은 해당 주차 실습용이다.
텀프로젝트는 TERM_PROJECT의 30초 제한과 최종 Seed 0~9 시험을 따른다.
