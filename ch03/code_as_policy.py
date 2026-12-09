"""03-4. 실습: Code as Policy — 자연어 지시마다 모델이 프로그램을 만들고 바로 실행한다 (lab03-4).

    python ch03/code_as_policy.py --mode replay                         # API 키·GPU 없이: 기록된 응답 + 가짜 로봇
    python ch03/code_as_policy.py --mode record --backend http          # 실제 모델 + Isaac Sim (robot_server.py 필요)

03-3과의 차이: 03-3은 개발 단계에서 테스트하며 다듬은 프로그램 하나를 계속 쓴다.
여기서는 실행 시점에 지시가 들어올 때마다 한 번에 코드를 만들고, 테스트나 수정 없이 바로 실행한다.
코드는 03-3과 같은 제약 검사와 샌드박스를 거친다. 채점은 지시마다 정한 기준으로 시뮬레이터 상태만 보고 한다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backends.scene_spec import TRAY, fold_yaw  # noqa: E402
from harness.code_sandbox import check_code, run_code  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402

SPEC = (Path(__file__).parent / "robot_api_spec.md").read_text(encoding="utf-8")
SEEDS = [0, 1, 2]

INSTRUCTIONS = """You control a robot arm by writing a short Python program for the user's instruction.
Use only the documented robot API and modules. The program runs once, immediately, without testing.
Return JSON with `plan` (one or two sentences) and `code` (full source defining run_episode(robot))."""


class PolicyCode(BaseModel):
    plan: str = Field(description="approach in one or two sentences")
    code: str = Field(description="full Python source defining run_episode(robot)")


def moved(start, end, name):
    return math.dist(start["objects"][name][:2], end["objects"][name][:2])


def unmoved(start, end, names, tol=0.01):
    bad = [n for n in names if moved(start, end, n) > tol]
    return not bad, (f"건드리면 안 되는 블록이 움직임: {bad}" if bad else "")


def check_slots(start, end):
    n = sum(evaluate_block(end, b)["on_tray"] for b in ("red_block", "green_block", "yellow_block"))
    return n == 3, f"트레이 위 {n}/3"


def check_stack(start, end):
    r, g = end["objects"]["red_block"], end["objects"]["green_block"]
    d, dz = math.dist(r[:2], g[:2]), r[2] - g[2]
    return d < 0.02 and 0.04 < dz < 0.06, f"수평 거리 {d * 100:.1f}cm, 높이 차 {dz * 100:.1f}cm"


def check_yellow_center(start, end):
    y = end["objects"]["yellow_block"]
    d = math.dist(y[:2], TRAY["position"][:2])
    ok_rest, note = unmoved(start, end, ["red_block", "green_block"])
    return d < 0.02 and 0.025 < y[2] < 0.05 and ok_rest, f"중심 거리 {d * 100:.1f}cm {note}".strip()


def check_farthest(start, end):
    far = max(start["objects"], key=lambda n: math.hypot(*start["objects"][n][:2]))
    on = evaluate_block(end, far)["on_tray"]
    ok_rest, note = unmoved(start, end, [n for n in start["objects"] if n != far])
    return on and ok_rest, f"가장 먼 블록 {far}, 트레이 위 {on} {note}".strip()


def check_line(start, end):
    want = {"red_block": -0.10, "green_block": -0.25, "yellow_block": -0.40}
    errs = {n: math.dist(end["objects"][n][:2], (0.45, y)) for n, y in want.items()}
    ground = all(0.015 < end["objects"][n][2] < 0.035 for n in want)
    worst = max(errs.values())
    return worst < 0.02 and ground, f"최대 위치 오차 {worst * 100:.1f}cm" + ("" if ground else ", 바닥에 있지 않은 블록 있음")


def check_rotate(start, end):
    d = moved(start, end, "green_block")
    turn = fold_yaw(end["yaws"]["green_block"] - start["yaws"]["green_block"])
    z_ok = 0.015 < end["objects"]["green_block"][2] < 0.035
    return d < 0.015 and abs(turn - 30.0) < 8.0 and z_ok, f"이동 {d * 100:.1f}cm, 회전 {turn:+.1f}도"


TASKS = [
    ("slots", "블록 세 개를 트레이의 각자 정해진 칸에 넣어.", check_slots),
    ("stack", "빨간 블록을 초록 블록 위에 쌓아.", check_stack),
    ("yellow_center", "노란 블록만 트레이 한가운데로 옮기고, 나머지 블록은 건드리지 마.", check_yellow_center),
    ("farthest", "로봇에서 가장 멀리 있는 블록 하나를 트레이 위에 올려.", check_farthest),
    ("line", "블록 세 개를 x=0.45m 줄에 한 줄로 세워. 왼쪽부터 빨강·초록·노랑, 간격 15cm, 초록은 y=-0.25m.", check_line),
    ("rotate", "초록 블록을 제자리에서 위에서 볼 때 반시계 방향으로 30도 돌려.", check_rotate),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--log", default=str(ROOT / "ch03" / "replay" / "lab03-4.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab03-4_results.jsonl"))
    ap.add_argument("--tasks", default=",".join(t[0] for t in TASKS))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    code_dir = ROOT / "logs" / "lab03-4"
    code_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.unlink(missing_ok=True)
    wanted = args.tasks.split(",")

    for task_id, text, check in [t for t in TASKS if t[0] in wanted]:
        for seed in SEEDS:
            res = model.generate(ModelRequest(instructions=INSTRUCTIONS, prompt=f"{SPEC}\n\n# Instruction\n{text}",
                                              output_schema=PolicyCode, replay_key=f"lab03-4/{task_id}/seed{seed}"))
            prog = res.parsed
            (code_dir / f"{task_id}_seed{seed}.py").write_text(prog.code, encoding="utf-8")
            rec = {"task": task_id, "instruction": text, "seed": seed, "plan": prog.plan,
                   "lines": len(prog.code.splitlines()), "latency_s": round(res.latency_s, 2),
                   "input_tokens": res.input_tokens, "output_tokens": res.output_tokens}
            problems = check_code(prog.code)
            if problems:
                rec.update(success=False, stage="rejected", note="; ".join(problems))
            else:
                t0 = time.perf_counter()
                r = run_code(prog.code, args.backend, seed, url=args.url, timeout_s=600,
                             log_path=str(ROOT / "logs" / f"lab03-4_{args.backend}_actions.jsonl"))
                if "start" in r:
                    ok, note = check(r["start"], r["end"])
                else:
                    ok, note = False, ""
                rec.update(success=bool(ok and r.get("ok")), stage="executed", note=note, error=r.get("error"),
                           api_calls=r.get("api_calls"), sim_s=r.get("sim_s"), exec_wall_s=round(time.perf_counter() - t0, 2),
                           failures=r.get("failures", [])[:3], end=r.get("end"), start=r.get("start"))
            with out.open("a", encoding="utf-8") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            print(f"[{task_id} seed={seed}] {'성공' if rec['success'] else '실패'} | {rec['note']} "
                  f"{('| ' + rec['error']) if rec.get('error') else ''}| 코드 {rec['lines']}줄 "
                  f"생성 {rec['latency_s']}s | API {rec.get('api_calls')}회")


if __name__ == "__main__":
    main()
