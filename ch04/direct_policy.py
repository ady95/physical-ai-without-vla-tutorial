"""04장. Direct Policy — 모델이 코드를 거치지 않고 로봇 행동을 직접 낸다 (lab04-1, lab04-2, lab04-4).

    python ch04/direct_policy.py --mode replay --policy ee_step                  # 기록된 응답 + 가짜 로봇
    python ch04/direct_policy.py --mode record --backend http --policy ee_step   # 실제 모델 + Isaac Sim
    python ch04/direct_policy.py --mode record --backend http --policy ee_chunk --obs rgbd   # 04-4 영상 조건

과제: 빨간 블록을 파란 트레이에 넣는다. 성공 판정은 끝난 뒤 시뮬레이터에서 읽은 빨간 블록 위치로만 한다.

행동 표현 (--policy)
  ee_step    : 매번 현재 상태를 보고 다음 행동 하나 (손가락 끝 좌표). 닫힌 루프 — 04-1
  ee_chunk   : 처음 한 번에 행동 전체 목록 (손가락 끝 좌표). 열린 루프 — 04-2
  joint_chunk: 처음 한 번에 행동 전체 목록 (관절 각도 7개). IK 없이 모델이 관절을 직접 정한다 — 04-2
관찰 조건 (--obs)
  gt   : 시뮬레이터가 아는 정확한 물체 좌표
  rgbd : 카메라 영상에서 모델이 짚은 픽셀을 깊이로 3D로 바꾼 추정 좌표 (04-3의 방법 A) — 04-4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backends.scene_spec import CUBE_SIZE, TRAY  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI, franka  # noqa: E402
from robots.kinematics import Q_MAX, Q_MIN  # noqa: E402

TASK = "빨간 블록을 파란 트레이에 넣어."
MAX_STEPS = 12  # ee_step에서 모델을 부르는 최대 횟수

BASE = """You control a Franka Panda robot arm by choosing its actions directly.
Coordinates: robot base frame, meters. x forward from the robot, y to the robot's left, z up, origin at the base center
on the floor. The TCP is the midpoint between the two fingertips. Workspace limits: x 0.25..0.75, y -0.55..0.55,
z 0.015..0.60 (calls outside are rejected). The gripper opens to 0.08 m.
"""
EE_ACTIONS = """Actions:
- move_to: set x, y, z, yaw_deg. Moves the TCP in a straight line, gripper pointing down; yaw_deg rotates the gripper
  about the vertical axis (counter-clockwise seen from above is positive, 0 = fingers close along y).
- grasp: close the fingers; the result says whether an object is held. Leave numbers null.
- release: open the fingers. Leave numbers null.
"""
JOINT_ACTIONS = f"""Actions:
- move_joints: set q to the 7 arm joint angles in radians. The arm moves in joint space (the TCP path is not straight).
  Joint limits min {[round(float(v), 3) for v in Q_MIN]}, max {[round(float(v), 3) for v in Q_MAX]}.
  Ready pose: {franka.READY_JOINTS[:7]} (TCP at about (0.46, 0.01, 0.38), gripper pointing down).
- grasp: close the fingers; the result says whether an object is held.
- release: open the fingers.
"""
STEP_RULE = "Choose only the next single action from the current state. Use kind=done when the task is finished.\n"
CHUNK_RULE = "Plan the whole sequence of actions now; it will be executed in order without further feedback.\n"


class Action(BaseModel):  # 손가락 끝 좌표 행동 (ee_step, ee_chunk)
    kind: Literal["move_to", "grasp", "release", "done"]
    x: float | None = Field(description="move_to only, else null")
    y: float | None = Field(description="move_to only, else null")
    z: float | None = Field(description="move_to only, else null")
    yaw_deg: float | None = Field(description="move_to only, else null")


class JointAction(BaseModel):  # 관절 각도 행동 (joint_chunk). move_to는 고를 수 없다
    kind: Literal["move_joints", "grasp", "release", "done"]
    q: list[float] | None = Field(description="move_joints only: 7 joint angles in radians, else null")


class StepOut(BaseModel):
    reason: str = Field(description="one short sentence")
    action: Action


class ChunkOut(BaseModel):
    reason: str = Field(description="one or two short sentences")
    actions: list[Action]


class JointChunkOut(BaseModel):
    reason: str = Field(description="one or two short sentences")
    actions: list[JointAction]


def scene_text(state: dict, objects: dict, yaws: dict | None, joints: bool) -> str:
    s = {k: state[k] for k in ("tcp_position_m", "tcp_yaw_deg", "gripper_width_m", "holding")}
    if joints:
        s["joint_positions_rad"] = [round(v, 4) for v in state["joint_positions_rad"][:7]]
    objs = {}
    for n, p in objects.items():
        if n == "blue_tray":
            objs[n] = {"center_m": [round(v, 4) for v in p], "size_m": TRAY["size"]}
        else:
            objs[n] = {"center_m": [round(v, 4) for v in p], "size_m": [CUBE_SIZE] * 3}
            if yaws and n in yaws:
                objs[n]["yaw_deg"] = yaws[n]
    s["objects"] = objs
    return json.dumps(s, ensure_ascii=False)


def execute(robot, a) -> dict:
    if a.kind == "move_to":
        if None in (a.x, a.y, a.z):
            return {"ok": False, "message": "move_to에 x, y, z가 없습니다", "rejected": True}
        return robot.move_to(a.x, a.y, a.z, a.yaw_deg or 0.0)
    if a.kind == "move_joints":
        return robot.move_joints(a.q or [])
    return getattr(robot, a.kind)()


def call_text(a) -> str:
    if a.kind == "move_to":
        return f"robot.move_to(x={a.x}, y={a.y}, z={a.z}, yaw_deg={a.yaw_deg})"
    if a.kind == "move_joints":
        return "robot.move_joints(q=[" + ", ".join(f"{v:.2f}" for v in (a.q or [])) + "])"
    return f"robot.{a.kind}()"


def perceive(backend, model, seed, gt_objects, gt_yaws, obs_mode):
    """정책이 볼 물체 좌표. gt는 그대로, rgbd는 영상에서 추정한다 (yaw는 모른다)."""
    objects = {**gt_objects, "blue_tray": list(TRAY["position"])}
    if obs_mode == "gt":
        return objects, gt_yaws, {}
    from ch04.rgbd_locate import NAMES, PIXEL_INSTR, PixelAnswer, deproject_top
    from harness.observation import decode
    from models import ImageInput

    obs = decode(backend.observe())
    img = ROOT / "logs" / "lab04-4" / f"rgb_seed{seed}.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(obs.png_bytes())
    h, w = obs.depth.shape
    r = model.generate(ModelRequest(instructions=PIXEL_INSTR.format(w=w, h=h), prompt="Locate: " + ", ".join(NAMES),
                                    images=[ImageInput(img, detail="high")], output_schema=PixelAnswer,
                                    replay_key=f"lab04-4/locate/seed{seed}"))
    est = {}
    for p in r.parsed.points:
        if p.name in NAMES:
            est[p.name] = deproject_top(obs, p.name, p.u, p.v)
    est = {n: v for n, v in est.items() if v is not None}
    err = {n: round(math.dist(est[n][:2], objects[n][:2]), 4) for n in est if n in objects}
    meta = {"locate_latency_s": r.latency_s, "locate_tokens": [r.input_tokens, r.output_tokens], "locate_err_m": err}
    return est, None, meta


LABEL = {"ee_step": "EE 한 걸음 (행동마다 모델 호출)", "ee_chunk": "EE Chunk (모델 1회 호출)",
         "joint_chunk": "관절 Chunk (모델 1회 호출)"}  # 영상(annotate) 표시용


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--policy", choices=["ee_step", "ee_chunk", "joint_chunk"], default="ee_step")
    ap.add_argument("--obs", choices=["gt", "rgbd"], default="gt")
    ap.add_argument("--context", default="", help="덧붙일 Context Manager 블록 (쉼표로, 예: kinematics) — 05-1")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--log", default=str(ROOT / "ch04" / "replay" / "lab04.jsonl"))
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
    tag = f"{args.policy}_{args.obs}" + (f"_{args.context.replace(',', '+')}" if args.context else "")
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab04_{tag}_{args.backend}_actions.jsonl")
    out = Path(args.out or ROOT / "logs" / f"lab04_{tag}_results.jsonl")
    out.unlink(missing_ok=True)
    joints = args.policy == "joint_chunk"
    instructions = BASE + (JOINT_ACTIONS if joints else EE_ACTIONS) + (STEP_RULE if args.policy == "ee_step" else CHUNK_RULE)
    if args.context:
        from harness.context_manager import build
        instructions += build(args.context.split(",")) + "\n"
    annotate = getattr(backend, "annotate", None)

    for seed in range(args.seed0, args.seed0 + args.seeds):
        backend.reset(seed=seed)
        st = robot.get_state()
        t0, sim0 = time.perf_counter(), st["sim_time_s"]
        objects, yaws, meta = perceive(backend, model, seed, st["objects"], st["objects_yaw_deg"], args.obs)
        calls, tok_in, tok_out, lat, history, n_act, n_rej, n_fail = 0, 0, 0, 0.0, [], 0, 0, 0
        finished = False

        def run(a, reason: str, ai_calls: int, latency: float, tokens: str):
            nonlocal n_act, n_rej, n_fail
            if annotate:
                annotate(instruction=f"{TASK} · {LABEL[args.policy]} · seed {seed}", call_text=call_text(a), understanding=reason, latency_s=latency,
                         tokens=tokens, ai_calls=ai_calls)
            r = execute(robot, a)
            n_act += 1
            n_rej += bool(r.get("rejected"))
            n_fail += not r.get("ok", False)
            history.append(f"{call_text(a)} -> ok={r.get('ok')} {r.get('message', '')}")
            return r

        if args.policy == "ee_step":
            for k in range(MAX_STEPS):
                cur = robot.get_state()
                if args.obs == "gt":
                    objects, yaws = {**cur["objects"], "blue_tray": list(TRAY["position"])}, cur["objects_yaw_deg"]
                prompt = (f"Task: {TASK}\nCurrent state:\n{scene_text(cur, objects, yaws, joints)}\n"
                          f"Actions so far:\n" + ("\n".join(history) or "(none)"))
                res = model.generate(ModelRequest(instructions=instructions, prompt=prompt, output_schema=StepOut,
                                                  replay_key=f"lab04/{tag}/seed{seed}/step{k}"))
                calls, tok_in, tok_out, lat = calls + 1, tok_in + (res.input_tokens or 0), tok_out + (res.output_tokens or 0), lat + res.latency_s
                a = res.parsed.action
                if a.kind == "done":
                    finished = True
                    break
                run(a, res.parsed.reason, calls, res.latency_s, f"{res.input_tokens}/{res.output_tokens}")
        else:
            prompt = f"Task: {TASK}\nCurrent state:\n{scene_text(st, objects, yaws, joints)}"
            schema = JointChunkOut if joints else ChunkOut
            res = model.generate(ModelRequest(instructions=instructions, prompt=prompt, output_schema=schema,
                                              replay_key=f"lab04/{tag}/seed{seed}"))
            calls, tok_in, tok_out, lat = 1, res.input_tokens or 0, res.output_tokens or 0, res.latency_s
            for a in res.parsed.actions:
                if a.kind == "done":
                    break
                run(a, res.parsed.reason, 1, res.latency_s, f"{res.input_tokens}/{res.output_tokens}")
            finished = True

        end = robot.get_state()
        ev = evaluate_block(end, "red_block")
        rec = {"seed": seed, "policy": args.policy, "obs": args.obs, "success": ev["on_tray"],
               "red_end_m": end["objects"]["red_block"],
               "tray_center_err_m": round(math.dist(end["objects"]["red_block"][:2], TRAY["position"][:2]), 4),
               "model_calls": calls, "input_tokens": tok_in, "output_tokens": tok_out, "model_latency_s": round(lat, 2),
               "actions": n_act, "rejected": n_rej, "failed": n_fail, "finished": finished, "history": history,
               "sim_s": round(end["sim_time_s"] - sim0, 2), "wall_s": round(time.perf_counter() - t0, 2), **meta}
        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        print(f"[{tag} seed={seed}] {'성공' if rec['success'] else '실패'} | 모델 {calls}회 {rec['model_latency_s']}s "
              f"토큰 {tok_in}/{tok_out} | 행동 {n_act} (거절 {n_rej}, 실패 {n_fail}) | 실제 {rec['wall_s']}s 시뮬 {rec['sim_s']}s")
        robot.home()


if __name__ == "__main__":
    main()
