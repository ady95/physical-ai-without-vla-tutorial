"""RAH(06·07장 하네스)를 RoboLab 작업에 연결해 평가한다 (책 08-4, lab08-4).

RoboLab 컨테이너에서 ch08/robolab_server.py를 (작업, seed)마다 띄우고, 이 스크립트가 HTTP로 접속한다.

    python ch08/rah_robolab.py --mode record --url http://127.0.0.1:8810 --task BananaInBowlTask --seed 0
    python ch08/rah_robolab.py --mode replay ...   # 기록된 응답 재생 (같은 서버 필요)

조건: GT 물체 위치와 경계 상자(시뮬레이터가 아는 값)를 쓴다. 카메라만 보는 Astranomy 정책과 입력 조건이 다르다.
성공은 RoboLab의 종료 판정(terminated)이다. 에이전트가 finish를 부르면 30스텝 더 두고 판정을 기다린다.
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

from backends.http import HttpBackend  # noqa: E402
from harness.agent import AgentLoop  # noqa: E402
from harness.safety_guard import Verdict  # noqa: E402
from models import OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

BASE = """You control a Franka Panda arm with a Robotiq 2F-85 parallel gripper on a table (RoboLab benchmark).
Coordinates are meters in the robot base frame: x forward, y left, z up. The table top is at z = 0.003.
The TCP is the point between the two finger pads. move_to keeps the gripper pointing straight down.
At yaw_deg = 0 the fingers open and close along the y axis; yaw_deg = 90 makes them close along the x axis.
The gripper opens to 0.085 m. """
OBJECTS = {  # 08-5: 모델에 넘기는 물체 정보 조건마다 설명을 맞춘다
    "full": """Each object comes with its position (center of its bounding box), yaw,
axis-aligned bounding box (bbox_min_m, bbox_max_m) and a grasp_hint computed from its mesh: grasp_center_m (x, y of the
middle cross-section, on the object body even for curved objects), long_axis_yaw_deg, width_at_center_m,
top_z_at_center_m and bottom_z_m. Setting yaw_deg = long_axis_yaw_deg closes the fingers across the long axis.
Objects wider than about 0.08 m at the grasp point cannot be grasped across that side.
""",
    "bbox": """Each object comes with its position (center of its bounding box), yaw and
axis-aligned bounding box (bbox_min_m, bbox_max_m). Objects wider than about 0.08 m cannot be grasped across that side.
""",
    "center": """Each object comes with its position (center of its bounding box) and yaw only.
""",
}
TAIL = """The fingertips reach about 0.02 m below the TCP: if they touch the table the fingers cannot close, so grasp with the TCP
at least 0.03 m above the table (higher for tall objects: about the middle of the object height), never below z = 0.015. The reachable workspace is x 0.25-0.75, y -0.55-0.55, z 0.015-0.60.
Approach from above (e.g. 0.10-0.15 m above the object) before descending, and lift before moving sideways.
To place an object into a container, move above the container{box}, lower until the object is just above
the container's top edge, and release. The episode ends automatically when the benchmark judges the task complete."""


def instructions(context: str = "full") -> str:
    box = "'s bounding box" if context in ("full", "bbox") else ""
    return BASE + OBJECTS[context] + TAIL.format(box=box)


INSTRUCTIONS = instructions("full")


class RoboLabGuard:
    """DROID 그리퍼용 최소 가드: 작업 영역과 테이블 높이만 본다.
    06장 SafetyGuard의 특이 자세·충돌 규칙은 이 책의 Franka 손 모델 기준이라 DROID(Robotiq)에는 쓰지 않는다 (08-4)."""

    X, Y, Z = (0.25, 0.75), (-0.55, 0.55), (0.015, 0.60)  # 02-4 작업 영역과 같다

    def check_move(self, state, x, y, z, yaw_deg):
        v = []
        for name, val, (lo, hi) in (("x", x, self.X), ("y", y, self.Y), ("z", z, self.Z)):
            if not lo <= val <= hi:
                v.append({"rule": "workspace", "message": f"{name}={val:.3f} m은 허용 범위 {lo}~{hi} m 밖입니다"})
        if abs(yaw_deg) > 180:
            v.append({"rule": "workspace", "message": f"yaw_deg={yaw_deg}는 -180~180 밖입니다"})
        sug = "z는 0.015 m 이상이어야 합니다 (테이블 윗면 0.003 m)" if z < self.Z[0] else None
        return Verdict(ok=not v, violations=v, suggestion=sug)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--url", default="http://127.0.0.1:8810")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-calls", type=int, default=40)
    ap.add_argument("--context", default="full", choices=list(OBJECTS), help="서버의 --context와 같게 (08-5)")
    ap.add_argument("--log", default=str(ROOT / "ch08" / "replay" / "lab08-4.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab08-4_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = HttpBackend(args.url, timeout_s=900)
    info = backend.reset(seed=args.seed)
    if not info.ok:
        raise SystemExit(info.message)
    task = info.detail["instruction"]
    robot = RobotAPI(backend, log_path=ROOT / "logs" / "lab08-4_actions.jsonl")
    loop = AgentLoop(model, robot, instructions(args.context), guard=RoboLabGuard(), max_calls=args.max_calls,
                     clock=lambda: backend.get_state().sim_time_s)
    t0 = time.time()
    tag = "" if args.context == "full" else f"/{args.context}"
    res = loop.run(task, key=f"lab08-4/{args.task}/seed{args.seed}{tag}")
    wall = time.time() - t0
    end = backend.disturb("settle", steps=30)  # finish 뒤 판정을 기다린다 (이미 끝났으면 그대로)
    d = end.detail
    rec = {"policy": "rah", "context": args.context, "task": args.task, "seed": args.seed, "instruction": task, "success": bool(d["success"]),
           "timeout": bool(d["timeout"]), "steps": d["steps"], "max_steps": d["max_steps"],
           "claimed_success": res.claimed_success, "stop_reason": res.stop_reason, "wall_s": round(wall, 1),
           "model_calls": res.model_calls, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
           "model_latency_s": res.model_latency_s, "guard_rejections": res.guard_rejections,
           "steps_log": [asdict(s) for s in res.steps]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        print(json.dumps(rec, ensure_ascii=False), file=f)
    print(f"[rah {args.context} {args.task} seed={args.seed}] {'성공' if rec['success'] else '실패'} | 스텝 {d['steps']}/{d['max_steps']} | "
          f"모델 {res.model_calls}회 토큰 {res.input_tokens}/{res.output_tokens} | 주장 {res.claimed_success} | "
          f"실제 {rec['wall_s']}s ({res.stop_reason})", flush=True)


if __name__ == "__main__":
    main()
