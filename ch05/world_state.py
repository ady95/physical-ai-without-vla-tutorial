"""05-3. World State 표현 비교 — 같은 장면을 JSON·문장·장면 그래프로 줄 때 (lab05-3).

    python ch05/world_state.py --mode replay
    python ch05/world_state.py --mode record --backend http

정책은 04-2의 EE Action Chunk, 컨텍스트는 05-4의 조건 E(로봇·좌표계·작업 영역·물체 크기·성공 기준).
지시는 물체 사이의 관계를 알아야 하는 세 가지이고, 채점은 03-4와 같은 함수로 한다.

--criteria task (기본): 성공 기준 블록을 작업에 맞춘다 (context_manager.CRITERIA)
--criteria tray       : 3·4장 과제(빨간 블록 → 트레이)의 기준을 그대로 둔다. 지시와 기준이 충돌하는 조건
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

from backends.scene_spec import TRAY  # noqa: E402
from ch03.code_as_policy import check_farthest, check_stack, check_yellow_center  # noqa: E402
from ch04.direct_policy import ChunkOut, call_text, execute  # noqa: E402
from ch05.ablation import ACTIONS  # noqa: E402
from harness.context_manager import CONDITIONS, CRITERIA, build  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

TASKS = [
    ("farthest", "로봇에서 가장 멀리 있는 블록 하나를 트레이 위에 올려.", check_farthest),
    ("stack", "빨간 블록을 초록 블록 위에 쌓아.", check_stack),
    ("yellow_center", "노란 블록만 트레이 한가운데로 옮기고, 나머지 블록은 건드리지 마.", check_yellow_center),
]
SEEDS = [0, 1, 2]
COLOR_KO = {"red_block": "빨간", "green_block": "초록", "yellow_block": "노란"}


def robot_part(st):
    return {k: st[k] for k in ("tcp_position_m", "tcp_yaw_deg", "gripper_width_m", "holding")}


def rep_json(st: dict) -> str:
    s = robot_part(st)
    s["objects"] = {n: {"position_m": [round(v, 4) for v in p], "yaw_deg": st["objects_yaw_deg"][n]}
                    for n, p in st["objects"].items()}
    s["objects"]["blue_tray"] = {"position_m": list(TRAY["position"])}
    return json.dumps(s, ensure_ascii=False)


def rep_text(st: dict) -> str:
    x, y, z = st["tcp_position_m"]
    lines = [f"The gripper tip is at x={x:.3f} m, y={y:.3f} m, z={z:.3f} m, yaw {st['tcp_yaw_deg']:.1f} degrees, "
             f"{'holding an object' if st['holding'] else 'open and empty'}."]
    for n, (bx, by, bz) in st["objects"].items():
        lines.append(f"The {n.split('_')[0]} block (named {n}) sits on the floor at x={bx:.3f} m, y={by:.3f} m, "
                     f"z={bz:.3f} m, rotated {st['objects_yaw_deg'][n]:.1f} degrees.")
    tx, ty, tz = TRAY["position"]
    lines.append(f"The blue tray (named blue_tray) lies on the floor centered at x={tx:.3f} m, y={ty:.3f} m, z={tz:.3f} m.")
    return " ".join(lines)


def rep_graph(st: dict) -> str:
    """노드(물체와 속성) + 관계(edge). 로봇에서의 거리처럼 계산해 둔 속성이 들어간다."""
    nodes = {"robot_base": {"position_m": [0.0, 0.0, 0.0]},
             "blue_tray": {"position_m": list(TRAY["position"]), "type": "tray"}}
    for n, p in st["objects"].items():
        nodes[n] = {"type": "cube", "position_m": [round(v, 4) for v in p], "yaw_deg": st["objects_yaw_deg"][n],
                    "distance_from_robot_m": round(math.hypot(p[0], p[1]), 3)}
    edges = [[n, "on", "floor"] for n in st["objects"]] + [["blue_tray", "on", "floor"]]
    names = list(st["objects"])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = st["objects"][a], st["objects"][b]
            edges.append([a, "left_of" if pa[1] > pb[1] else "right_of", b])
            edges.append([a, "farther_from_robot_than" if math.hypot(*pa[:2]) > math.hypot(*pb[:2])
                          else "closer_to_robot_than", b])
            edges.append([a, "distance_m", b, round(math.dist(pa[:2], pb[:2]), 3)])
    return json.dumps({"robot": robot_part(st), "nodes": nodes, "edges": edges}, ensure_ascii=False)


REPS = {"json": rep_json, "text": rep_text, "graph": rep_graph}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--log", default=str(ROOT / "ch05" / "replay" / "lab05-3.jsonl"))
    ap.add_argument("--criteria", choices=["task", "tray"], default="task",
                    help="task: 성공 기준 블록을 작업에 맞춘다 / tray: 3·4장 과제의 기준을 그대로 둔다 (지시와 충돌)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    if args.backend == "fake":
        from backends.fake import FakeBackend
        backend = FakeBackend()
    else:
        from backends.http import HttpBackend
        backend = HttpBackend(args.url, timeout_s=120)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab05-3_{args.backend}_actions.jsonl")
    out = Path(args.out or ROOT / "logs" / f"lab05-3_{args.criteria}-criteria_results.jsonl")
    out.unlink(missing_ok=True)
    key = "lab05-3" if args.criteria == "tray" else "lab05-3/task-criteria"

    for rep_name, rep in REPS.items():
        for task_id, text, check in TASKS:
            crit = CRITERIA["tray" if args.criteria == "tray" else task_id]
            instructions = build(CONDITIONS["E"], {"task_criteria": crit}) + "\n" + ACTIONS
            for seed in SEEDS:
                backend.reset(seed=seed)
                st = robot.get_state()
                t0 = time.perf_counter()
                state = rep(st)
                res = model.generate(ModelRequest(instructions=instructions, prompt=f"Task: {text}\nState:\n{state}",
                                                  output_schema=ChunkOut, replay_key=f"{key}/{rep_name}/{task_id}/seed{seed}"))
                history = []
                for a in res.parsed.actions:
                    if a.kind == "done":
                        break
                    r = execute(robot, a)
                    history.append(f"{call_text(a)} -> ok={r.get('ok')} {r.get('message', '')}")
                end = robot.get_state()
                start_d = {"objects": st["objects"], "yaws": st["objects_yaw_deg"]}
                end_d = {"objects": end["objects"], "yaws": end["objects_yaw_deg"]}
                ok, note = check(start_d, end_d)
                rec = {"criteria": args.criteria, "rep": rep_name, "task": task_id, "seed": seed, "success": bool(ok) and not end["holding"],
                       "note": note, "state_chars": len(state), "input_tokens": res.input_tokens,
                       "output_tokens": res.output_tokens, "latency_s": res.latency_s, "reason": res.parsed.reason,
                       "history": history, "wall_s": round(time.perf_counter() - t0, 2)}
                with out.open("a", encoding="utf-8") as f:
                    print(json.dumps(rec, ensure_ascii=False), file=f)
                print(f"[{rep_name} {task_id} seed={seed}] {'성공' if rec['success'] else '실패'} | {note} | "
                      f"입력 {res.input_tokens}토큰")
                robot.home()


if __name__ == "__main__":
    main()
