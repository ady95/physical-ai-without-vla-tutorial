"""03-3. 코딩 에이전트로 로봇 프로그램 개발 — 모델이 03-2와 같은 Pick & Place 프로그램을 짠다.

    python ch03/coding_agent.py --mode replay                       # API 키·GPU 없이: 기록된 응답 + 가짜 로봇
    python ch03/coding_agent.py --mode record --isaac --trials 3    # 실제 모델 + Isaac Sim (robot_server.py 필요)

흐름 (개발 단계에서 한 번 하는 일. 실행 중에는 모델을 부르지 않는다)
  1. API 문서(robot_api_spec.md)와 작업 설명을 주고 프로그램 전체를 받는다
  2. 제약 검사(AST) → 가짜 로봇에서 seed 0~2로 테스트 → 실패하면 결과를 보여 주고 다시 받는다 (최대 4회)
  3. 통과한 코드를 Isaac Sim에서 seed 0~9로 측정한다 (03-2 사람 코드와 같은 배치)
  4. Isaac에서 실패가 있으면 그 기록을 한 번 보여 주고 고친 코드를 다시 측정한다
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from harness.code_sandbox import check_code, run_code  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402

SPEC = (Path(__file__).parent / "robot_api_spec.md").read_text(encoding="utf-8")
DEV_SEEDS = [0, 1, 2]  # 개발 중 테스트 (가짜 로봇)
EVAL_SEEDS = list(range(10))  # 측정 (Isaac Sim, 03-2와 같은 seed)
MAX_DEV_ROUNDS = 4

INSTRUCTIONS = """You are a robotics software engineer. Write a complete Python program for the task, using only the
documented robot API and modules. Return JSON with `plan` (a few sentences on your approach) and `code`
(the full program source, defining run_episode(robot)). When test results are given, fix the program and return
the full corrected source."""

TASK = """Task: move red_block, green_block and yellow_block into their target cells on the tray, one by one.
Evaluation after the episode, from the simulator only: each block must lie fully on the tray (center within
0.075 m of the tray center in x and y) at a height between 0.025 and 0.05 m. Distance to the cell center is also
measured. The program will be evaluated on 10 random layouts in a physics simulator, so make it robust."""


class AgentProgram(BaseModel):
    plan: str = Field(description="approach in a few sentences")
    code: str = Field(description="full Python source defining run_episode(robot)")


def summarize(results: list[dict], with_detail: bool) -> str:
    """테스트 결과를 모델에 보여 줄 짧은 글로 만든다."""
    lines = []
    for r in results:
        head = f"seed {r.get('seed')}: placed {r.get('placed', 0)}/3"
        if r.get("eval"):
            head += " | cell error mm " + ", ".join(f"{n.split('_')[0]} {e['slot_error_m'] * 1000:.1f}"
                                                  + ("" if e["on_tray"] else " (NOT on tray)")
                                                  for n, e in r["eval"].items())
        if r.get("error"):
            head += f" | exception: {r['error']}"
        lines.append(head)
        for f in r.get("failures", [])[:4]:
            item = f"  failed {f['action']}({f.get('args')}): {f['message']}"
            if with_detail:
                item += f" | detail {f.get('detail')} | tcp {f.get('tcp')} | joints {f.get('joints')}"
            lines.append(item)
        lines += [f"  print: {p}" for p in r.get("printed", [])[-3:]]
    return "\n".join(lines)


def ask(model, key, prompt) -> tuple[AgentProgram, dict]:
    res = model.generate(ModelRequest(instructions=INSTRUCTIONS, prompt=prompt, output_schema=AgentProgram,
                                      replay_key=key))
    meta = {"latency_s": round(res.latency_s, 2), "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens, "replayed": res.replayed}
    return res.parsed, meta


def develop(model, trial, start_round, prompt, log, out_dir) -> tuple[str | None, int]:
    """코드를 받아 검사·가짜 로봇 테스트를 통과할 때까지 고친다. (통과한 코드, 다음 라운드 번호)"""
    rnd = start_round
    for _ in range(MAX_DEV_ROUNDS):
        prog, meta = ask(model, f"lab03-3/trial{trial}/round{rnd}", prompt)
        (out_dir / f"trial{trial}_round{rnd}.py").write_text(prog.code, encoding="utf-8")
        entry = {"round": rnd, "stage": "dev", "plan": prog.plan, "lines": len(prog.code.splitlines()), **meta}
        problems = check_code(prog.code)
        if problems:
            entry["violations"] = problems
            feedback = "The program was rejected by the static checker:\n" + "\n".join(problems)
        else:
            results = [run_code(prog.code, "fake", s) for s in DEV_SEEDS]
            entry["dev_placed"] = [r.get("placed", 0) for r in results]
            entry["dev_errors"] = [r.get("error") for r in results if r.get("error")]
            feedback = "Test results on a kinematic test robot (no physics):\n" + summarize(results, False)
            if all(r.get("ok") and r.get("placed") == 3 for r in results):
                log.append(entry)
                print(f"[trial{trial} round{rnd}] 테스트 통과 ({entry['lines']}줄, {meta['latency_s']}s, "
                      f"출력 {meta['output_tokens']}토큰)")
                return prog.code, rnd + 1
        log.append(entry)
        print(f"[trial{trial} round{rnd}] 불통과: {entry.get('violations') or entry.get('dev_errors') or entry.get('dev_placed')}")
        prompt = f"{base_prompt()}\n\n# Your previous program\n```python\n{prog.code}\n```\n\n# {feedback}\nFix it."
        rnd += 1
    return None, rnd


def base_prompt() -> str:
    return f"{SPEC}\n\n# {TASK}"


def evaluate_isaac(code, trial, tag, url, log_dir) -> list[dict]:
    results = []
    for s in EVAL_SEEDS:
        r = run_code(code, "http", s, url=url, timeout_s=600,
                     log_path=str(log_dir / f"lab03-3_trial{trial}_{tag}_actions.jsonl"))
        results.append(r)
        print(f"  [isaac {tag} seed={s}] 성공 {r.get('placed', 0)}/3 | API {r.get('api_calls')}회 | "
              f"실제 {r.get('wall_s')}s 시뮬 {r.get('sim_s')}s {('| ' + r['error']) if r.get('error') else ''}"
              f"{' | ' + r['failures'][0]['message'] if r.get('failures') else ''}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--log", default=str(ROOT / "ch03" / "replay" / "lab03-3.jsonl"))
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--isaac", action="store_true", help="Isaac Sim에서 seed 0~9로 측정 (robot_server.py 필요)")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab03-3_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    out_dir = ROOT / "logs" / "lab03-3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.unlink(missing_ok=True)

    for t in range(args.trials):
        t0, log = time.perf_counter(), []
        code, rnd = develop(model, t, 1, base_prompt(), log, out_dir)
        rec = {"trial": t, "model": model.model, "rounds": log, "dev_passed": code is not None}
        if code and args.isaac:
            res = evaluate_isaac(code, t, "v1", args.url, ROOT / "logs")
            rec["isaac_v1"] = res
            if any(r.get("placed", 0) < 3 for r in res):  # 실패 기록을 한 번 보여 주고 고치게 한다
                fb = "Results in the physics simulator (the real evaluation), with failed calls:\n" + summarize(res, True)
                prompt = f"{base_prompt()}\n\n# Your previous program\n```python\n{code}\n```\n\n# {fb}\nFix it."
                code2, rnd = develop(model, t, rnd, prompt, log, out_dir)
                if code2:
                    rec["isaac_v2"] = evaluate_isaac(code2, t, "v2", args.url, ROOT / "logs")
        rec["wall_s"] = round(time.perf_counter() - t0, 1)
        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
