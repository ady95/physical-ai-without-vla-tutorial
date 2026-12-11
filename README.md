# physical-ai-without-vla-tutorial

위키독스 책 「Agentic Physical AI 따라하기 (VLA 대신 Robot Agent Harness로 구현하는 추론 기반 로봇 제어)」의 예제 코드 저장소입니다.

- 책: https://wikidocs.net/book/22532

별도로 학습된 로봇 특화 VLA 없이, 범용 멀티모달 모델(VLM)과 AI 에이전트로 로봇의 행동을 생성하는 Robot Agent Harness(RAH, 가칭)를 장을 거치며 점진적으로 완성합니다.

## 상태

책의 02~10장 실습 코드와, 실측에서 기록한 모델 응답(`chNN/replay/*.jsonl`)이 모두 들어 있습니다. 실측 기준은 Isaac Sim 6.2.0 · gpt-6.2-astra(OpenAI Responses API)이며, 8장만 RoboLab 요구 사항에 맞춰 Isaac Sim 6.0.1 / Isaac Lab 3.0 beta 2를 씁니다.

## 구조

```text
models/      # Model Adapter: openai_adapter(Responses API), chat_adapter(OpenAI 호환 로컬 서버), replay(Record & Replay)
robots/      # Robot Control API, 입력 검증, Franka 신체 정보, FK/IK
backends/    # isaac_sim, http(로봇 서버 원격 호출), fake(가짜 로봇), ros2(MoveIt 2), 공통 장면 배치
harness/     # agent, context_manager, observation, safety_guard, task_evaluator, code_sandbox,
             # memory, skill_registry, ontology, motion_planner
ch02/ ~ ch10/  # 장별 실습 스크립트와 replay/ 기록 파일
tools/       # 4분할 실습 영상 녹화 (record_lab.py)
```

## 실습 모드

| 모드 | 구성 | 필요한 것 |
|---|---|---|
| Free Mode | 기록된 모델 응답 재생 + 가짜 로봇 (`--mode replay`) | Python, requirements.txt |
| Low-cost Mode | 일부 seed만 실측, 또는 로컬 모델 (`--mode record --seeds ...`, 09-3의 `--api chat`) | Isaac Sim이 도는 NVIDIA RTX GPU |
| Research Mode | 프런티어 모델로 전체 실측 (`--mode record --backend http`) | Isaac Sim + API 키 |

```bash
pip install -r requirements.txt
python ch06/agentic_policy.py --mode replay        # API 키·GPU 없이
```

장별 replay 명령과 실험별 토큰 규모는 책의 부록 A에 정리되어 있습니다. Free Mode는 흐름을 따라 하는 용도이고, 가짜 로봇은 물리가 단순하므로 성공률은 책의 Isaac Sim 실측표를 보세요.

## 주의

API 키는 저장소에 커밋하지 말고 `.env`(git 제외)에 두세요. `OPENAI_API_KEY`가 필요하고, 다른 OpenAI 호환 엔드포인트를 쓸 때만 `OPENAI_BASE_URL`을 지정합니다.
