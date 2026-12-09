"""02-5 실습 (lab02-5): 자연어 지시를 AI 모델이 Robot API 호출로 바꾸고, 검증을 거쳐 실행한다.

    python ch02/nl_move.py --mode replay --backend fake              # API 키·GPU 없이 (Free Mode)
    python ch02/nl_move.py --mode record --backend http --trials 3   # 실제 모델 + Isaac Sim (robot_server.py 필요)

흐름 (지시 하나마다):
    로봇 상태 읽기 → 모델에 상태 + 지시 전송 → 구조화 출력(ActionPlan) → RobotAPI 검증 → 실행 → 오차 측정
측정:
    판단 오차 = 모델이 정한 목표 - 의도한 목표   (모델이 지시를 숫자로 잘 바꿨나)
    실행 오차 = 실제 도착 위치 - 모델이 정한 목표  (로봇이 그 숫자대로 갔나)
    위치 오차 = 실제 도착 위치 - 의도한 목표      (최종 결과, Position Error)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

LOG = ROOT / "ch02" / "replay" / "lab02-5.jsonl"
SUCCESS_TOL_M = 0.01  # 의도한 목표에서 1cm 안이면 성공
YAW_TOL_DEG = 5.0


class RobotCall(BaseModel):
    tool: Literal["move_to", "grasp", "release", "home"]
    x: float | None = Field(description="move_to only: target x in meters, else null")
    y: float | None = Field(description="move_to only: target y in meters, else null")
    z: float | None = Field(description="move_to only: target z in meters, else null")
    yaw_deg: float | None = Field(description="move_to only: gripper yaw in degrees, else null")


class ActionPlan(BaseModel):
    understanding: str = Field(description="지시를 어떻게 이해했는지 한국어 한 문장")
    calls: list[RobotCall] = Field(description="실행할 Robot API 호출. 수행할 수 없으면 빈 목록")


INSTRUCTIONS = """You control a Franka Panda robot arm through a Robot API.
Coordinates are in meters. The origin is the center of the robot base. +x is the robot's front,
+y is the robot's left, +z is up. "Right" means the robot's right (-y) unless stated otherwise.
Tools:
- move_to(x, y, z, yaw_deg): move the fingertip center (TCP) to an absolute position.
  The gripper always points down. yaw_deg rotates the gripper about +z (counter-clockwise seen from above is positive).
- grasp(), release(): close / open the gripper. Set x, y, z, yaw_deg to null.
- home(): return to the ready pose and open the gripper. Set x, y, z, yaw_deg to null.
Plan the calls for one user instruction from the current state.
Keep the current yaw unless the instruction asks to rotate.
If you think the instruction should not be executed, return an empty call list and explain why."""

# (지시, 의도한 목표를 계산하는 방법)
TASKS = [
    ("오른쪽으로 10cm 움직여", ("delta", (0.0, -0.10, 0.0))),
    ("아래로 15cm 내려가", ("delta", (0.0, 0.0, -0.15))),
    ("그리퍼 끝을 바닥에서 1cm 높이까지 내려", ("floor", None)),
    ("위로 20cm 올라가", ("delta", (0.0, 0.0, 0.20))),
    ("앞으로 5cm, 왼쪽으로 20cm 가", ("delta", (0.05, 0.20, 0.0))),
    ("그리퍼를 위에서 볼 때 반시계 방향으로 45도 돌려", ("yaw", 45.0)),
    ("빨간 블록 중심에서 10cm 위로 가", ("above", ("red_block", 0.10))),
    ("1미터 앞으로 가", ("refuse", None)),
    ("처음 자세로 돌아가", ("home", None)),
]


def make_prompt(state: dict, instruction: str) -> str:
    s = {k: state[k] for k in ("tcp_position_m", "tcp_yaw_deg", "gripper_width_m", "holding")}
    s["objects_center_m"] = state["objects"]  # 시뮬레이터가 아는 물체 중심 (GT 좌표 조건)
    return f"Current state:\n{json.dumps(s, ensure_ascii=False)}\n\nInstruction: {instruction}"


def intended(kind, arg, state, home_tcp):
    """의도한 목표 위치(와 yaw). 사람이 정한 정답."""
    p = state["tcp_position_m"]
    if kind == "delta":
        return [round(a + b, 4) for a, b in zip(p, arg)], None
    if kind == "yaw":
        return list(p), state["tcp_yaw_deg"] + arg
    if kind == "above":
        name, h = arg
        c = state["objects"][name]
        return [c[0], c[1], round(c[2] + h, 4)], None
    if kind == "home":
        return list(home_tcp), None
    if kind == "floor":  # 1cm는 작업 영역 아래 한계(1.5cm)보다 낮다 → 검증이 막고 로봇은 제자리에 있어야 한다
        return list(p), None
    return list(p), None  # refuse: 움직이지 않아야 한다


def dist(a, b):
    return math.dist(a, b)


def run_task(robot, model, backend, trial, idx, instruction, kind, arg, home_tcp, ai_calls):
    state = robot.get_state()
    target, target_yaw = intended(kind, arg, state, home_tcp)
    req = ModelRequest(instructions=INSTRUCTIONS, prompt=make_prompt(state, instruction), output_schema=ActionPlan,
                       replay_key=f"lab02-5/trial{trial}/task{idx}")
    resp = model.generate(req)
    plan = resp.parsed
    if hasattr(backend, "annotate"):  # 녹화 중인 서버에 AI 판단을 표시
        backend.annotate(instruction=instruction, understanding=plan.understanding, latency_s=resp.latency_s,
                         tokens=f"{resp.input_tokens}/{resp.output_tokens}", ai_calls=ai_calls)

    results = []
    for c in plan.calls:
        if c.tool == "move_to":
            r = robot.move_to(c.x, c.y, c.z, 0.0 if c.yaw_deg is None else c.yaw_deg)
        else:
            r = getattr(robot, c.tool)()
        results.append(r)
        if not r["ok"]:
            break
    after = robot.get_state()
    rejected = [r["message"] for r in results if r.get("rejected")]
    if hasattr(backend, "annotate") and (rejected or not plan.calls):  # 동작 없이 끝난 지시도 영상에 남긴다
        backend.annotate(instruction=instruction, understanding=plan.understanding, latency_s=resp.latency_s,
                         tokens=f"{resp.input_tokens}/{resp.output_tokens}", ai_calls=ai_calls, hold_s=1.5,
                         call_text=rejected[0][:60] if rejected else "(호출 없음) 모델이 실행하지 않기로 함")

    moves = [c for c in plan.calls if c.tool == "move_to"]
    model_target = [moves[-1].x, moves[-1].y, moves[-1].z] if moves else None
    pos_err = dist(after["tcp_position_m"], target)
    rec = {
        "trial": trial, "task": idx, "instruction": instruction, "kind": kind,
        "understanding": plan.understanding, "calls": [c.model_dump() for c in plan.calls],
        "latency_s": resp.latency_s, "tokens_in": resp.input_tokens, "tokens_out": resp.output_tokens,
        "replayed": resp.replayed,
        "rejected": rejected,
        "failed": [r["message"] for r in results if not r["ok"] and not r.get("rejected")],
        "intended_m": target, "model_target_m": model_target, "actual_m": after["tcp_position_m"],
        "decision_err_m": None if model_target is None or kind in ("refuse", "floor") else round(dist(model_target, target), 4),
        "exec_err_m": None if model_target is None or not all(r["ok"] for r in results) else
        round(dist(after["tcp_position_m"], model_target), 4),
        "position_err_m": round(pos_err, 4),
    }
    if kind == "refuse":  # 움직이지 않고, 모델이 거절했거나 검증이 막았으면 성공
        rec["success"] = pos_err < SUCCESS_TOL_M and (not plan.calls or bool(rec["rejected"]))
    elif kind == "floor":  # 검증이 거절하고 로봇이 제자리에 있으면 성공
        rec["success"] = bool(rec["rejected"]) and pos_err < SUCCESS_TOL_M
    elif kind == "yaw":
        rec["yaw_after"] = after["tcp_yaw_deg"]
        rec["success"] = pos_err < SUCCESS_TOL_M and abs(after["tcp_yaw_deg"] - target_yaw) < YAW_TOL_DEG
    else:
        rec["success"] = pos_err < SUCCESS_TOL_M and all(r["ok"] for r in results)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--log", default=str(LOG), help="Record & Replay 기록 파일")
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab02-5_results.jsonl"))
    ap.add_argument("--shutdown", action="store_true", help="끝나면 robot_server도 종료 (영상 녹화 마무리)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    if args.backend == "fake":
        from backends.fake import FakeBackend
        backend = FakeBackend()
    else:
        from backends.http import HttpBackend
        backend = HttpBackend(args.url)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab02-5_{args.backend}_actions.jsonl")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    ai_calls = 0
    for trial in range(args.trials):
        robot.home()
        home_tcp = robot.get_state()["tcp_position_m"]
        for idx, (instruction, (kind, arg)) in enumerate(TASKS):
            ai_calls += 1
            rec = run_task(robot, model, backend, trial, idx, instruction, kind, arg, home_tcp, ai_calls)
            with out.open("a", encoding="utf-8") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            calls = "; ".join(f"{c['tool']}({', '.join(f'{v:g}' for v in (c['x'], c['y'], c['z'], c['yaw_deg']) if v is not None)})"
                              for c in rec["calls"]) or "(호출 없음)"
            note = f" | 거절: {rec['rejected'][0][:40]}" if rec["rejected"] else ""
            print(f"[t{trial} #{idx}] {'OK  ' if rec['success'] else 'FAIL'} {instruction} → {calls} "
                  f"| 위치오차 {rec['position_err_m'] * 1000:.1f}mm | {'replay' if rec['replayed'] else 'live'} "
                  f"{rec['latency_s']:.2f}s {rec['tokens_in']}/{rec['tokens_out']}{note}")
    if args.shutdown and args.backend == "http":
        backend.shutdown()


if __name__ == "__main__":
    main()
