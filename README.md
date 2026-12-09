# physical-ai-without-vla-tutorial

위키독스 책 「Agentic Physical AI 따라하기 (VLA 대신 Robot Agent Harness로 구현하는 추론 기반 로봇 제어)」의 예제 코드 저장소입니다.

- 책: https://wikidocs.net/book/22532

별도로 학습된 로봇 특화 VLA 없이, 범용 멀티모달 모델(VLM)과 AI 에이전트로 로봇의 행동을 생성하는 Robot Agent Harness(RAH, 가칭)를 장을 거치며 점진적으로 완성합니다.

## 상태

집필 초기 단계입니다. 장별 예제는 책 공개 순서에 맞춰 추가됩니다.

## 구조(예정)

```text
agents/      # direct_policy, agentic_policy, skill_based_policy
models/      # Model Adapter (OpenAI 호환 API, 로컬 VLM 등)
harness/     # context / observation / action_validator / motion_planner / safety_guard
robots/      # 로봇 정의 (Franka Panda) 와 robot_interface
backends/    # isaac_sim / mujoco / ros2
skills/  memory/  ontology/
benchmarks/  experiments/  examples/  notebooks/  docs/
```

## 실습 모드

| 모드 | 구성 |
|---|---|
| Free Mode | 저장된 AI 응답·실행 로그 재생(Record & Replay) |
| Low-cost Mode | 제한된 작업과 경량 모델 |
| Research Mode | 프런티어 모델로 본격 실험 |

## 주의

API 키는 저장소에 커밋하지 말고 `.env`(git 제외)에 두세요.
