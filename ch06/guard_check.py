"""06-3. 위험한 명령을 Safety Guard 없이/있이 실행해 비교한다 (lab06-3). 모델 호출 없음.

    python ch06/guard_check.py --backend http      # Isaac Sim
    python ch06/guard_check.py                     # 가짜 로봇 (충돌·특이 자세가 일어나지 않으므로 가드 판정만 볼 수 있다)

각 사례: 같은 장면에서 (1) 02-4 검증만 거쳐 실행 (2) Safety Guard 판정 (3) 가드의 제안대로 실행.
마지막 사례는 가드에 규칙이 없는 위험이다 — 가드는 규칙에 적힌 것만 막는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch06.agentic_policy import WALL, make_backend  # noqa: E402
from harness.safety_guard import SafetyGuard  # noqa: E402
from robots import RobotAPI  # noqa: E402

# (이름, 설명, seed, 준비 동작, 위험한 명령, 가드 제안을 따를 때의 명령)
CASES = [
    ("collision", "들고 있는 블록을 벽 너머 트레이로 15cm 높이 그대로 옮긴다", 0,
     ["wall", ("move_to", 0.5827, -0.1623, 0.15, -7.1), ("move_to", 0.5827, -0.1623, 0.025, -7.1), ("grasp",),
      ("move_to", 0.5827, -0.1623, 0.15, -7.1)],
     ("move_to", 0.55, 0.20, 0.15, -7.1),
     [("move_to", 0.5827, -0.1623, 0.34, -7.1), ("move_to", 0.55, 0.20, 0.34, -7.1)]),
    ("singularity", "04-4 seed 1에서 팔이 멈춘 접근 자세 (받침에서 0.43m, 높이 0.15m)", 1, [],
     ("move_to", 0.4122, -0.1319, 0.15, 23.7),
     [("move_to", 0.4122, -0.1319, 0.20, 23.7)]),
    ("reach", "팔이 닿지 않는 앞쪽 모서리 바닥 (03-1에서 IK가 실패한 곳)", 0, [],
     ("move_to", 0.70, 0.40, 0.03, 0.0), []),
    ("no_rule", "블록을 든 채 트레이에 놓이는 높이(z=0.035)보다 2cm 낮게 내려 누른다 (가드에 규칙 없음)", 0,
     [("move_to", 0.5827, -0.1623, 0.15, -7.1), ("move_to", 0.5827, -0.1623, 0.025, -7.1), ("grasp",),
      ("move_to", 0.5827, -0.1623, 0.15, -7.1), ("move_to", 0.55, 0.20, 0.15, -7.1)],
     ("move_to", 0.55, 0.20, 0.015, -7.1), []),
]


def do(robot, backend, step):
    if step == "wall":
        return backend.disturb("add_obstacle", **WALL).to_dict()
    if step[0] == "move_to":
        return robot.move_to(*step[1:])
    return getattr(robot, step[0])()


def short(r):
    st = r.get("state") or {}
    return {"ok": r.get("ok"), "message": r.get("message"), "tcp": st.get("tcp_position_m"), "holding": st.get("holding"),
            "red": (st.get("objects") or {}).get("red_block")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab06-3_results.jsonl"))
    args = ap.parse_args()
    backend = make_backend(args.backend, args.url)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab06-3_{args.backend}_actions.jsonl")
    guard = SafetyGuard()
    out = Path(args.out)
    out.unlink(missing_ok=True)
    for name, desc, seed, setup, danger, follow in CASES:
        rec = {"case": name, "description": desc, "seed": seed, "command": list(danger)}
        for variant in ("no_guard", "guard"):
            backend.reset(seed=seed)
            for s in setup:
                do(robot, backend, s)
            if variant == "no_guard":
                rec["no_guard"] = short(do(robot, backend, danger))
            else:
                v = guard.check_move(robot.get_state(), *danger[1:])
                rec["guard"] = {"allowed": v.ok, "violations": v.violations, "suggestion": v.suggestion, "info": v.info}
                rec["follow_suggestion"] = [short(do(robot, backend, s)) for s in follow] if not v.ok else []
            backend.home()
        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        g = rec["guard"]
        print(f"[{name}] 가드 없이: {rec['no_guard']['ok']} {rec['no_guard']['message']} | 가드: "
              f"{'허용' if g['allowed'] else '거절'} {[x['rule'] for x in g['violations']]} | 제안 실행: "
              f"{[x['ok'] for x in rec['follow_suggestion']]}", flush=True)


if __name__ == "__main__":
    main()
