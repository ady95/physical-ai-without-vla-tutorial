"""07-4. 경험을 쌓는 에이전트: 작업을 이어서 하면서 경험을 저장하고, 충분히 쌓이면 Skill을 만들어 다시 쓴다 (lab07-4).

    python ch07/accumulate.py --mode replay                       # 기록된 응답 + 가짜 로봇
    python ch07/accumulate.py --mode record --backend http        # 실제 모델 + Isaac Sim

같은 작업 흐름(24개)을 두 에이전트가 처음부터 수행한다.
  static       : 06장의 Agentic Policy. 아무것도 쌓지 않는다
  accumulating : 빈 Memory·빈 Skill Registry로 시작한다.
                 - 에피소드가 끝날 때마다 경험을 Memory에 저장하고, 다음 에피소드에서 비슷한 경험을 찾아 준다
                 - 도구를 하나씩 불러 성공한 경험이 --min-success개 이상 쌓이면 Skill 후보를 만들고,
                   이미 겪은 장면(실패한 장면 포함)에서 검증한다. 모두 통과해야 등록된다
                   (실패하면 --retry-gap 에피소드 뒤에 실패 내용을 붙여 다시)
                 - 등록된 뒤에는 run_skill 도구를 함께 준다. 쓸지 말지는 모델이 정한다

작업 흐름: i번째 작업은 시나리오 SCENARIOS[i % 4], 물체 OBJECTS[(i // 4) % 3], seed 20 + i
(12개마다 모든 (시나리오, 물체) 조합이 한 번씩 나온다). seed 20~43은 06장·07-1~3과 겹치지 않는다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from ch06.agentic_policy import SCENARIOS, make_backend  # noqa: E402
from ch07.compare import episode  # noqa: E402
from ch07.make_skill import SkillDraft, build_prompt, feedback_text, pick_experiences, validate  # noqa: E402
from harness.memory import MemoryManager, to_experience  # noqa: E402
from harness.skill_registry import SkillRegistry, check_skill  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

OBJECTS = ["red_block", "green_block", "yellow_block"]


def stream(n: int, seed0: int = 20):
    return [(i, SCENARIOS[i % 4], OBJECTS[(i // 4) % 3], seed0 + i) for i in range(n)]


def try_make_skill(model, mem, reg, backend, robot, attempt, feedback, done_cases, recorded=None):
    """Skill 후보를 하나 만들고 검증한다. 반환: (승인 여부, 기록, 다음 피드백).

    recorded: replay 모드에서 Isaac Sim 실측 때의 Registry. 가짜 로봇의 검증 결과 대신 실측 판정과
    실측 실패 내용을 써야, 다음 시도의 프롬프트가 기록과 같아져 응답을 재생할 수 있다."""
    exps = pick_experiences(mem)
    resp = model.generate(ModelRequest(instructions="You write small, robust robot skills in Python.",
                                       prompt=build_prompt(exps, feedback), output_schema=SkillDraft,
                                       replay_key=f"lab07-4/skillgen/attempt{attempt}"))
    d = resp.parsed
    entry = reg.add_candidate(d.name, d.code, d.description,
                              {"created_by": "gpt-6.2-astra", "attempt": attempt,
                               "source_experiences": [e["id"] for e in exps], "input_tokens": resp.input_tokens,
                               "output_tokens": resp.output_tokens, "latency_s": resp.latency_s})
    key = f"{d.name}_v{entry['version']}"
    log = {"attempt": attempt, "skill": key, "source_experiences": [e["id"] for e in exps],
           "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "latency_s": resp.latency_s}
    problems = check_skill(d.code)
    if problems:
        reg.set_status(key, "rejected", [{"static_check": problems}])
        log.update(approved=False, static_check=problems)
        return False, log, "Static check failed: " + "; ".join(problems)
    # 검증: 이미 겪은 장면들 (에이전트가 실패한 장면 포함, 시나리오마다 최대 2개)
    cases, per = [], {}
    for sc, sd, ob in done_cases:
        if per.get(sc, 0) < 2:
            cases.append((sc, sd, ob))
            per[sc] = per.get(sc, 0) + 1
    results = validate(d.code, backend, robot, [], cases=cases)
    if recorded is not None and key in recorded:
        results = recorded[key]["validation"]
    ok = all(r["success"] for r in results)
    reg.set_status(key, "approved" if ok else "rejected", results)
    log.update(approved=ok, validation=[{k: r[k] for k in ("scenario", "seed", "object", "success", "robot_calls")}
                                        for r in results],
               validation_sim_wall_s=round(sum(r["wall_s"] for r in results), 1))
    return ok, log, (None if ok else feedback_text(results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--agents", default="accumulating,static")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--min-success", type=int, default=4)
    ap.add_argument("--retry-gap", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--log", default=str(ROOT / "ch07" / "replay" / "lab07-4.jsonl"))
    ap.add_argument("--work", default=str(ROOT / "logs" / "lab07-4"))
    ap.add_argument("--trace", default=str(ROOT / "ch07" / "replay" / "lab07-4_trace"),
                    help="replay 모드에서 쓸 실측 기록 (에피소드 결과와 Registry)")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = make_backend(args.backend, args.url)
    if args.backend == "http":
        backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab07-4_{args.backend}_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    for agent in args.agents.split(","):
        out = work / f"{agent}_episodes.jsonl"
        out.unlink(missing_ok=True)
        mem = MemoryManager(":memory:")
        skill_dir = work / f"{agent}_skills"
        shutil.rmtree(skill_dir, ignore_errors=True)
        reg = SkillRegistry(skill_dir)
        attempts, last_attempt, feedback, done_cases, gen_logs = 0, -99, None, [], []
        # replay 모드: 가짜 로봇의 결과는 Isaac Sim과 다르므로, Memory와 Skill 판정은 실측 기록을 따른다
        trace_eps, trace_reg = None, None
        trace = Path(args.trace)
        if args.mode == "replay" and (trace / f"{agent}_episodes.jsonl").exists():
            trace_eps = [json.loads(x) for x in (trace / f"{agent}_episodes.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            if (trace / f"{agent}_registry.json").exists():
                trace_reg = json.loads((trace / f"{agent}_registry.json").read_text(encoding="utf-8"))
            print(f"[{agent}] replay: Memory와 Skill 판정에 실측 기록({trace.name})을 씁니다", flush=True)
        for i, scenario, obj, seed in stream(args.episodes):
            if agent == "static":
                cond = "agentic"
            else:
                cond = "memskill" if reg.approved() else "memory"
            rec = episode(cond, robot, backend, model, scenario, seed, obj, args.max_calls, clock,
                          memory=mem if agent != "static" else None, registry=reg if agent != "static" else None,
                          key_prefix=f"lab07-4/{agent}")
            backend.home()
            rec.update(agent=agent, episode=i, skill_available=bool(reg.approved()), memory_size=len(mem))
            with out.open("a", encoding="utf-8") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            print(f"[{agent} ep{i:02d} {scenario} {obj} seed={seed}] {'성공' if rec['success'] else '실패'} | "
                  f"모델 {rec['model_calls']}회 토큰 {rec['input_tokens']} | Skill {rec['skill_calls']}회 | "
                  f"경험 {len(mem)}건 | 실제 {rec['wall_s']}s", flush=True)
            if agent == "static":
                continue
            if trace_eps is not None:
                rec = trace_eps[i]
            mem.add(to_experience(rec, source="lab07-4"))
            if rec["skill_calls"] == 0:  # 이미 겪은 장면은 실패한 것도 검증에 쓴다
                done_cases.append((scenario, seed, obj))
            n_ok = len(pick_experiences(mem))  # 시나리오마다 하나씩 고를 수 있는 성공 경험 수
            stepwise_ok = sum(1 for e in mem.all() if e["success"] and "run_skill" not in e["plan"])
            if (not reg.approved() and attempts < args.max_attempts and stepwise_ok >= args.min_success
                    and i - last_attempt >= args.retry_gap):
                print(f"  Skill 만들기 시도 {attempts + 1} (성공 경험 {stepwise_ok}건, 시나리오 {n_ok}종)", flush=True)
                ok, log, feedback = try_make_skill(model, mem, reg, backend, robot, attempts, feedback, done_cases,
                                                 recorded=trace_reg)
                log.update(after_episode=i)
                gen_logs.append(log)
                attempts, last_attempt = attempts + 1, i
                print(f"  → {'승인' if ok else '거절'} {log['skill']}", flush=True)
                backend.home()
        (work / f"{agent}_skillgen.json").write_text(json.dumps(gen_logs, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
