"""07-2. 성공 경험으로 Skill 후보 코드를 만들고, 시뮬레이션에서 검증한 뒤 등록한다 (lab07-2).

    python ch07/make_skill.py --mode replay                          # 기록된 응답 + 가짜 로봇 검증
    python ch07/make_skill.py --mode record --backend http           # 실제 모델 + Isaac Sim 검증

절차
  1. Memory에서 서로 다른 상황의 성공 경험을 고른다 (교란 없음·옮겨짐·떨어짐·장애물)
  2. 모델에게 경험과 API 설명을 주고 Skill 코드 한 개를 받는다 (구조화 출력)
  3. 정적 검사 (03-3과 같은 규칙 + robot·guard 메서드 제한)
  4. 시뮬레이션 검증: 06장과 같은 네 시나리오 × 검증 seed. 모델 호출 없이 Skill만 실행한다
  5. 전부 성공하면 approved. 실패하면 실패 내용을 붙여 다시 만들게 한다 (최대 --rounds번)
검증 seed(기본 0~2)는 Skill을 만든 경험의 seed와 같은 범위다. 평가에는 겹치지 않는 seed 10~19를 쓴다 (compare.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ch06.agentic_policy import SCENARIOS, Disturber, make_backend  # noqa: E402
from harness.memory import MemoryManager, describe  # noqa: E402
from harness.skill_registry import SkillRegistry, check_skill, run_skill_code  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

TRAY_ARGS = {"x": 0.55, "y": 0.20, "surface_z": 0.01}  # 트레이 중심과 윗면 높이 (06장 상태의 blue_tray와 같은 값)


class SkillDraft(BaseModel):
    name: str = Field(description="snake_case skill name")
    description: str = Field(description="one or two sentences for the agent: what it does, arguments, limits")
    code: str = Field(description="python source defining def skill(robot, guard, obj, x, y, surface_z)")


SPEC = """Write ONE reusable robot skill as Python code.

Signature (exactly):
    def skill(robot, guard, obj, x, y, surface_z):
        ...
        return {"ok": True or False, "message": "short explanation"}

Goal: pick up the cube named obj (5 cm cube) and place it so it rests at the center (x, y) of a surface whose top is
at height surface_z (meters, robot base frame). Return ok=True only if, after releasing, the state shows the object
resting near (x, y) on the surface and the gripper not holding it.

Code rules (checked before running): only `import math`; no global/nonlocal (use a dict for shared counters);
no open/exec/eval/getattr/type; no attribute names starting with "_"; only the methods below on robot and guard.

Available objects (nothing else):
- robot.get_state() -> dict with keys: tcp_position_m [x,y,z], tcp_yaw_deg, holding (bool: something is between
  the fingers), gripper_width_m,
  objects {name: [x,y,z]} (cube centers), objects_yaw_deg {name: deg}, obstacles {name: {"center_m": [..],
  "size_m": [..]}} (axis-aligned boxes; may appear at any time)
- robot.move_to(x, y, z, yaw_deg) -> dict: ok, message, state (the new state). Moves the TCP (between fingertips)
  in a straight line, gripper pointing down. A safety guard checks every move first; if rejected the result has
  ok=False, rejected_by_safety_guard=True, violations [{rule, message}], suggestion (text). The robot did not move.
  A move can also end with ok=False and a message like "stopped 1.2cm from the target".
- robot.grasp() -> dict: ok (False if nothing ended up between the fingers), message, state
- robot.release() -> dict: ok, message, state
- guard.check_move(x, y, z, yaw_deg) -> dict: ok, violations [{rule, message}], suggestion,
  info: may contain q2_rad, suggested_z (a height at the same x, y that avoids the singular pose, or None),
  clearance_z (height that clears all known obstacles while moving). The robot does not move.

Facts: the cube rests with its center at z=0.025 on the floor; grasp the cube with the TCP at its center height;
the cube is symmetric every 90 degrees so use its yaw folded to [-45, 45]. Workspace z is 0.0..0.6 m.
The scene can change while the skill runs: the object may be moved before you grasp, may slip out after you lift,
and an obstacle may appear after you grasp. Re-read the state from each result and handle these. Keep the number of
robot calls small (hard limit 60) and give up with ok=False and a clear message instead of looping forever."""


def build_prompt(exps: list[dict], feedback: str | None) -> str:
    parts = [SPEC, "\nSuccessful episodes by an agent that called these primitives one by one (scene layouts "
             "differ). Generalize from them; do not copy their coordinates:\n" + "\n".join(describe(e) for e in exps)]
    if feedback:
        parts.append("\nYour previous version failed validation. Fix it.\n" + feedback)
    return "\n".join(parts)


def pick_experiences(mem: MemoryManager) -> list[dict]:
    """시나리오마다 도구를 하나씩 불러 성공한 경험 하나씩 (호출이 가장 적은 것). Direct·Skill 실행과 우연한 성공은 뺀다."""
    out = []
    for sc in SCENARIOS:
        c = [e for e in mem.all() if e["policy"] in ("agentic", "memory") and e["success"] and f"/{sc}/" in e["id"]
             and "run_skill" not in e["plan"] and not any(v["type"] == "object_dropped_over_target" for v in e["events"])]
        if c:
            out.append(min(c, key=lambda e: (e["model_calls"], e["id"])))
    return out


def validate(code: str, backend, robot, seeds: list[int], obj="red_block", cases=None) -> list[dict]:
    """cases: [(시나리오, seed, 물체)]. 없으면 네 시나리오 × seeds × obj."""
    results = []
    cases = cases or [(sc, sd, obj) for sc in SCENARIOS for sd in seeds]
    for scenario, seed, obj in cases:
        backend.reset(seed=seed)
        dist = Disturber(backend, scenario, obj)
        res = run_skill_code(code, robot, {"object": obj, **TRAY_ARGS}, after_action=dist)
        end = backend.get_state()
        ok = bool(evaluate_block(asdict(end), obj)["on_tray"]) and not end.holding
        results.append({"scenario": scenario, "seed": seed, "object": obj, "success": ok, "claimed": res["ok"],
                        "message": res["message"], "robot_calls": res["robot_calls"],
                        "disturbance": dist.event, "events": res["events"], "wall_s": res["wall_s"]})
        print(f"  검증 [{scenario} {obj} seed={seed}] {'성공' if ok else '실패'} | Skill 주장 {res['ok']} | "
              f"robot 호출 {res['robot_calls']} | {res['message'][:80]}", flush=True)
        backend.home()
    return results


def feedback_text(results: list[dict]) -> str:
    bad = [r for r in results if not r["success"]]
    lines = [f"- scenario {r['scenario']} seed {r['seed']}: evaluator=FAILED, skill returned ok={r['claimed']} "
             f"message={r['message']!r}; problems: {[e['message'] for e in r['events']][:4]}" for r in bad]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--val-seeds", default="0,1,2")
    ap.add_argument("--memory", default=str(ROOT / "ch07" / "memory" / "experiences.jsonl"))
    ap.add_argument("--skills", default=str(ROOT / "ch07" / "skills"))
    ap.add_argument("--log", default=str(ROOT / "ch07" / "replay" / "lab07_skillgen.jsonl"))
    ap.add_argument("--trace", default=str(ROOT / "ch07" / "skills" / "http" / "registry.json"),
                    help="replay 모드에서 승인 판정에 쓸 실측 Registry")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = make_backend(args.backend, args.url)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab07-2_{args.backend}_actions.jsonl")
    mem = MemoryManager(args.memory)
    reg = SkillRegistry(Path(args.skills) / args.backend)
    exps = pick_experiences(mem)
    print("Skill을 만들 경험:", [e["id"] for e in exps])
    seeds = [int(s) for s in args.val_seeds.split(",")]
    feedback = None
    # replay 모드: 가짜 로봇은 목표 앞 정지(06-5)가 없어 검증 결과가 실측과 다르다.
    # 판정과 실패 내용은 실측 Registry를 따라야 다음 라운드의 프롬프트가 기록과 같아진다
    trace = None
    if args.mode == "replay" and args.backend == "fake" and Path(args.trace).exists():
        trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
        print("replay: 승인 판정에 실측 Registry를 씁니다")
    for k in range(args.rounds):
        resp = model.generate(ModelRequest(instructions="You write small, robust robot skills in Python.",
                                           prompt=build_prompt(exps, feedback), output_schema=SkillDraft,
                                           replay_key=f"lab07/skillgen/round{k}"))
        d = resp.parsed
        meta = {"created_by": "gpt-6.2-astra", "round": k, "source_experiences": [e["id"] for e in exps],
                "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "latency_s": resp.latency_s}
        entry = reg.add_candidate(d.name, d.code, d.description, meta)
        key = f"{d.name}_v{entry['version']}"
        print(f"[round {k}] 후보 {key}: {len(d.code.splitlines())}줄, 토큰 {resp.input_tokens}/{resp.output_tokens}, "
              f"{resp.latency_s:.1f}s")
        problems = check_skill(d.code)
        if problems:
            print("  정적 검사 실패:", problems)
            reg.set_status(key, "rejected", [{"static_check": problems}])
            feedback = "Static check failed: " + "; ".join(problems)
            continue
        results = validate(d.code, backend, robot, seeds)
        if trace is not None and key in trace:
            results = trace[key]["validation"]
        n_ok = sum(r["success"] for r in results)
        print(f"  검증 {n_ok}/{len(results)}")
        if n_ok == len(results):
            reg.set_status(key, "approved", results)
            print(f"승인: {key}")
            return
        reg.set_status(key, "rejected", results)
        feedback = feedback_text(results)
    print("승인된 Skill 없음")


if __name__ == "__main__":
    main()
