"""07장. 같은 장면·같은 교란에서 Agentic Policy에 Memory·Skill·Ontology를 더했을 때를 비교한다 (lab07-1~3).

    python ch07/compare.py --mode replay                                                  # 기록된 응답 + 가짜 로봇
    python ch07/compare.py --mode record --backend http --conditions agentic --seeds 10-19
    python ch07/compare.py --mode record --backend http --conditions memory --scenarios normal,obstacle

조건
  agentic : 06장의 Agentic Policy 그대로 (기준선)
  memory  : + Memory Manager가 찾아 준 비슷한 과거 경험 (07-1)
  skill   : + 검증을 통과한 Skill을 부르는 run_skill 도구 (07-2)
  prompt  : + 지식 전체(제약 전부 + 성공 경험 전부)를 지시문에 그대로 (07-3)
  ontology: + 온톨로지에서 이 과제에 필요한 것만 꺼낸 지식 (07-3)
  hybrid  : ontology + skill (07-3)

06장과 겹치지 않도록 seed 10~19를 쓴다 (06장의 seed 0~9는 경험과 Skill을 만드는 데 썼다).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from ch06.agentic_policy import SCENARIOS, make_backend, run_agentic  # noqa: E402
from harness.context_manager import CONDITIONS, build  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

COLORS = {"red_block": "빨간", "green_block": "초록", "yellow_block": "노란"}


def task_text(obj: str) -> str:
    return f"{COLORS[obj]} 블록을 파란 트레이에 넣어."


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(",")]


def episode(cond, robot, backend, model, scenario, seed, obj, max_calls, clock, memory=None, registry=None,
            key_prefix="lab07", on_call=None):
    """한 에피소드를 실행하고 결과 레코드를 돌려준다. memory·registry는 조건에 따라 쓴다."""
    task = task_text(obj)
    extra, tools, retrieved = {}, [], []
    if cond in ("memory", "memskill") and memory is not None:  # memskill: 07-4 축적 에이전트 (memory + skill)
        retrieved = memory.search(task, obj=obj, k=3)
        if retrieved:
            extra["experience"] = memory.format_for_prompt(retrieved)
    elif cond == "prompt":
        from harness.ontology import build_graph, prompt_dump
        extra["experience"] = prompt_dump(build_graph(None, memory), memory)
    elif cond in ("ontology", "hybrid"):
        from harness.ontology import build_graph, format_context, task_context
        ctx = task_context(build_graph(registry, memory), obj, memory=memory, with_skills=False)
        extra["experience"] = format_context(ctx)
        retrieved = ctx.get("experience_records", [])
    names = CONDITIONS["E"] + (["experience"] if "experience" in extra else [])
    instructions = build(names, extra)
    runner = None
    if cond in ("skill", "hybrid", "memskill") and registry is not None and registry.approved():
        runner = registry.runner(robot, backend)
        tools = [runner.tool()]
        instructions += "\n" + registry.describe()
    backend.reset(seed=seed)
    st = backend.get_state()
    t0, sim0 = time.perf_counter(), st.sim_time_s
    rec = run_agentic(robot, backend, model, scenario, seed, instructions, max_calls, clock, task=task, obj=obj,
                      key=f"{key_prefix}/{cond}/{obj}/{scenario}/seed{seed}", extra_tools=tools,
                      on_runner=runner, on_call=on_call)  # on_call: 영상 녹화용 (tools/record_lab.py)
    end = backend.get_state()
    ev = evaluate_block(asdict(end), obj)
    return {"condition": cond, "scenario": scenario, "seed": seed, "object": obj, "task": task,
            "success": bool(ev["on_tray"]) and not end.holding, "obj_end_m": end.objects[obj],
            "wall_s": round(time.perf_counter() - t0, 2), "sim_s": round(end.sim_time_s - sim0, 2),
            "retrieved": [r["id"] for r in retrieved], "instructions_chars": len(instructions), "skill_calls": runner.calls if runner else 0,
            "skill_log": runner.log if runner else [], **rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--conditions", default="agentic,memory,skill,hybrid")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--seeds", default="10-19")
    ap.add_argument("--obj", default="red_block")
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--memory", default=str(ROOT / "ch07" / "memory" / "experiences.jsonl"))
    ap.add_argument("--skills", default=str(ROOT / "ch07" / "skills" / "http"))  # Isaac Sim에서 승인된 Skill
    ap.add_argument("--log", default=str(ROOT / "ch07" / "replay" / "lab07.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab07_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = make_backend(args.backend, args.url)
    if args.backend == "http":
        backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab07_{args.backend}_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    conds = args.conditions.split(",")
    memory = registry = None
    if any(c in ("memory", "prompt", "ontology", "hybrid") for c in conds):
        from harness.memory import MemoryManager
        memory = MemoryManager(args.memory)
    if any(c in ("skill", "hybrid") for c in conds):
        from harness.skill_registry import SkillRegistry
        registry = SkillRegistry(args.skills)
    out = Path(args.out)
    for scenario in args.scenarios.split(","):
        for cond in conds:
            for seed in parse_seeds(args.seeds):
                rec = episode(cond, robot, backend, model, scenario, seed, args.obj, args.max_calls, clock,
                              memory, registry)
                with out.open("a", encoding="utf-8") as f:
                    print(json.dumps(rec, ensure_ascii=False), file=f)
                print(f"[{cond} {scenario} {args.obj} seed={seed}] {'성공' if rec['success'] else '실패'} | "
                      f"교란 {'있음' if rec['disturbance'] else '없음'} | 모델 {rec['model_calls']}회 "
                      f"토큰 {rec['input_tokens']}/{rec['output_tokens']} | Skill {rec['skill_calls']}회 | "
                      f"가드 거절 {rec['guard_rejections']} | 실제 {rec['wall_s']}s", flush=True)
                backend.home()


if __name__ == "__main__":
    main()
