"""09장. 지금까지 만든 제어 방식을 같은 장면·같은 seed·같은 교란에서 한 번에 비교한다 (lab09-2, lab09-3, lab09-5).

    python ch09/compare_all.py --mode replay                                   # 기록된 응답 + 가짜 로봇
    python ch09/compare_all.py --mode record --backend http                    # 실제 모델 + Isaac Sim (09-2)
    python ch09/compare_all.py --mode record --backend http --methods direct,agentic \\
        --api chat --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.5-4B   # 로컬 모델 (09-3)
    python ch09/compare_all.py --mode record --backend http --task stack       # 새로운 작업 (09-5)

방식 (--methods)
  traditional : 03-2 규칙 기반 프로그램. AI 호출 0
  cap         : 03-4 Code as Policy. 지시마다 모델이 프로그램을 한 번 만들고 바로 실행
  direct      : 06장 Direct Policy. 처음 한 번 행동 목록(EE Action Chunk)을 받고 끝까지 실행
  agentic     : 06장 Agentic Policy. 도구 호출 루프 + Safety Guard
  skill       : 07-2 Agentic Policy + 검증된 Skill(run_skill 도구)
VLA는 이 책의 실험 환경에서 직접 돌리지 않았다 (09-2 본문 참고).

과제 (--task)
  tray  : 빨간 블록을 파란 트레이에 넣어. (3~8장의 기본 과제)
  stack : 빨간 블록을 초록 블록 위에 쌓아. (09-5 새로운 작업. traditional은 이 과제의 프로그램이 없다)

물체 좌표는 모두 시뮬레이터의 정확한 값(GT)이다. 서버의 물리 엔진은 모델이 추론하는 동안에도 흐른다 (idle physics on).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from backends.scene_spec import TRAY  # noqa: E402
from ch03.code_as_policy import INSTRUCTIONS as CAP_INSTRUCTIONS  # noqa: E402
from ch03.code_as_policy import SPEC, PolicyCode, check_stack  # noqa: E402
from ch03.pick_place import pick_and_place  # noqa: E402
from ch05.ablation import ACTIONS as CHUNK_ACTIONS  # noqa: E402
from ch06.agentic_policy import Disturber, make_backend, run_agentic, run_direct  # noqa: E402
from harness.code_sandbox import check_code, run_code  # noqa: E402
from harness.context_manager import CONDITIONS, CRITERIA, build  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ChatAdapter, ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

TASKS = {
    "tray": "빨간 블록을 파란 트레이에 넣어.",
    "stack": "빨간 블록을 초록 블록 위에 쌓아.",
}
METHODS = ("traditional", "cap", "direct", "agentic", "skill")


def judge(task: str, start: dict, end: dict) -> tuple[bool, str]:
    """Task Evaluator: 끝난 뒤의 시뮬레이터 상태로만 판정한다."""
    if task == "tray":
        ev = evaluate_block(end, "red_block")
        ok = bool(ev["on_tray"]) and not end["holding"]
        d = math.dist(end["objects"]["red_block"][:2], TRAY["position"][:2])
        return ok, f"트레이 중심 거리 {d * 100:.1f}cm"
    ok, note = check_stack(start, end)
    return bool(ok) and not end["holding"], note


class Watch:
    """RobotAPI를 감싸 행동 수·실패 수를 세고, 행동이 끝날 때마다 교란기를 부른다 (traditional용)."""

    def __init__(self, robot, after=None):
        self.robot, self.after, self.actions, self.failed = robot, after, 0, 0

    def __getattr__(self, name):
        fn = getattr(self.robot, name)
        if name not in ("move_to", "grasp", "release", "home"):
            return fn

        def wrapped(*a, **k):
            r = fn(*a, **k)
            self.actions += 1
            self.failed += int(not r.get("ok", True))
            if self.after and name != "home":
                self.after(name, r)
            return r
        return wrapped


def run_traditional(robot, backend, scenario):
    dist = Disturber(backend, scenario)
    w = Watch(robot, dist)
    notes = []
    err = pick_and_place(w, "red_block", notes)
    return {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "model_latency_s": 0.0,
            "actions": w.actions, "failed_actions": w.failed, "guard_rejections": 0, "notes": notes + ([err] if err else []),
            "disturbance": dist.event}


def run_cap(model, scenario, seed, task_text, url, backend_kind, key):
    res = model.generate(ModelRequest(instructions=CAP_INSTRUCTIONS, prompt=f"{SPEC}\n\n# Instruction\n{task_text}",
                                      output_schema=PolicyCode, replay_key=key))
    rec = {"model_calls": 1, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
           "cached_input_tokens": res.cached_input_tokens or 0, "model_latency_s": res.latency_s,
           "guard_rejections": 0, "code_lines": len(res.parsed.code.splitlines()), "code": res.parsed.code}
    problems = check_code(res.parsed.code)
    if problems:
        return {**rec, "stage": "rejected", "error": "; ".join(problems), "actions": 0, "failed_actions": 0,
                "disturbance": None, "end": None}
    r = run_code(res.parsed.code, backend_kind, seed, url=url, timeout_s=600, scenario=scenario,
                 log_path=str(ROOT / "logs" / f"lab09_cap_{backend_kind}_actions.jsonl"))
    return {**rec, "stage": "executed", "error": r.get("error"), "actions": r.get("api_calls"),
            "failed_actions": len(r.get("failures", [])), "disturbance": r.get("disturbance"),
            "sandbox_sim_s": r.get("sim_s"), "end": r.get("end")}


def make_model(args):
    if args.mode == "replay":
        return ReplayAdapter(None, args.log, mode="replay", model=args.model)
    if args.api == "chat":
        extra = {"chat_template_kwargs": {"enable_thinking": args.thinking == "on"}, **json.loads(args.extra_body)}
        inner = ChatAdapter(args.model, base_url=args.base_url, extra_body=extra, temperature=args.temperature)
    else:
        inner = OpenAIAdapter(model=args.model, reasoning_effort=args.effort)
    return ReplayAdapter(inner, args.log, mode=args.mode, model=args.model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--scenarios", default="normal,drop")
    ap.add_argument("--task", choices=list(TASKS), default="tray")
    ap.add_argument("--seeds", default="30-39")
    ap.add_argument("--repeat", type=int, default=1, help="같은 seed를 몇 번 반복할지 (09-5 재현성)")
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--api", choices=["responses", "chat"], default="responses")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="--api chat일 때 서버 주소")
    ap.add_argument("--thinking", choices=["on", "off"], default="off", help="--api chat: Qwen 계열 생각 모드")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--extra-body", default="{}", help='--api chat: 서버별 추가 옵션(JSON). 예) \'{"top_k": 20}\'')
    ap.add_argument("--label", default=None, help="결과 파일에 남길 조건 이름 (예: q4+lora)")
    ap.add_argument("--history-window", type=int, default=None, help="agentic: 최근 도구 결과 N개만 그대로 보냄 (09-4)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None, help="--api responses: 추론 강도 (09-4)")
    ap.add_argument("--skills", default=str(ROOT / "ch07" / "skills" / "http"))
    ap.add_argument("--log", default=str(ROOT / "ch09" / "replay" / "lab09.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab09_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    model = make_model(args)
    backend = make_backend(args.backend, args.url)
    if args.backend == "http":
        backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab09_{args.backend}_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    task_text = TASKS[args.task]
    instructions = build(CONDITIONS["E"], {"task_criteria": CRITERIA[args.task]})
    registry = None
    if "skill" in args.methods:
        from harness.skill_registry import SkillRegistry
        registry = SkillRegistry(args.skills)
    a, b = (int(v) for v in args.seeds.split("-")) if "-" in args.seeds else (int(args.seeds), int(args.seeds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for scenario in args.scenarios.split(","):
        for method in args.methods.split(","):
            if method == "traditional" and args.task != "tray":
                print(f"[traditional {args.task}] 이 과제의 규칙 프로그램이 없어 건너뜀")
                continue
            for seed in range(a, b + 1):
                for rep in range(args.repeat):
                    key = f"lab09/{args.task}/{method}/{scenario}/seed{seed}" + (f"/rep{rep}" if args.repeat > 1 else "")
                    backend.reset(seed=seed)
                    start = backend.get_state()
                    t0, sim0 = time.perf_counter(), start.sim_time_s
                    if method == "traditional":
                        rec = run_traditional(robot, backend, scenario)
                    elif method == "cap":
                        rec = run_cap(model, scenario, seed, task_text, args.url, args.backend, key)
                    elif method == "direct":
                        rec = run_direct(robot, backend, model, scenario, seed, instructions + "\n" + CHUNK_ACTIONS,
                                         key=key, task=task_text)
                        rec["failed_actions"] = sum(" ok=False" in h for h in rec["history"])
                    else:
                        instr, tools, runner = instructions, [], None
                        if method == "skill" and registry is not None and registry.approved():
                            runner = registry.runner(robot, backend)
                            tools = [runner.tool()]
                            instr = instructions + "\n" + registry.describe()
                        rec = run_agentic(robot, backend, model, scenario, seed, instr, args.max_calls, clock,
                                          task=task_text, key=key, extra_tools=tools, on_runner=runner,
                                          history_window=args.history_window)
                        rec["failed_actions"] = sum(s["tool"] in ("move_to", "grasp", "release") and s["ok"] is False
                                                    and not s["rejected"] for s in rec["steps"])
                        if runner is not None:
                            rec["skill_calls"], rec["skill_log"] = runner.calls, runner.log
                    end = backend.get_state()
                    end_d = asdict(end)
                    if method == "cap" and rec.get("end"):  # 생성 코드는 별도 프로세스에서 돈다. 그쪽이 읽은 끝 상태로 판정
                        e = rec["end"]
                        end_d = {**end_d, "objects": e["objects"], "objects_yaw_deg": e["yaws"], "holding": e["holding"]}
                    if method in ("agentic", "skill"):
                        rec["actions"] = rec["primitive_actions"]  # Skill 안에서 실행된 행동까지 센다
                    ok, note = judge(args.task, asdict(start), end_d)
                    target = {"tray": ["red_block"], "stack": ["red_block"]}[args.task]
                    others = {n: round(math.dist(start.objects[n][:2], end_d["objects"][n][:2]), 4)
                              for n in start.objects if n not in target}
                    rec = {"method": method, "task": args.task, "scenario": scenario, "seed": seed, "rep": rep,
                           "model": None if method == "traditional" else args.model, "effort": args.effort,
                           "history_window": args.history_window, "label": args.label,
                           "thinking": args.thinking if args.api == "chat" else None, "success": ok, "judge_note": note,
                           "red_end_m": end_d["objects"]["red_block"],
                           "others_moved_m": others, "objects_start": start.objects, "objects_end": end_d["objects"], "wall_s": round(time.perf_counter() - t0, 2),
                           "sim_s": round(end.sim_time_s - sim0, 2), **rec}
                    with out.open("a", encoding="utf-8") as f:
                        print(json.dumps(rec, ensure_ascii=False), file=f)
                    print(f"[{method} {args.task} {scenario} seed={seed}{f' rep={rep}' if args.repeat > 1 else ''}] "
                          f"{'성공' if ok else '실패'} | {note} | 교란 {'있음' if rec.get('disturbance') else '없음'} | "
                          f"모델 {rec['model_calls']}회 토큰 {rec['input_tokens']}/{rec['output_tokens']} | "
                          f"행동 {rec.get('actions')} 실패 {rec.get('failed_actions')} 거절 {rec['guard_rejections']} | "
                          f"실제 {rec['wall_s']}s 시뮬 {rec['sim_s']}s"
                          + (f" | {rec['error']}" if rec.get("error") else ""), flush=True)
                    backend.home()


if __name__ == "__main__":
    main()
