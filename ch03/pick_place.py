"""03-2. 전통적인 Pick & Place — 사람이 짠 규칙 기반 프로그램 (이 책의 비교 기준선).

    python ch03/pick_place.py --backend fake --episodes 3       # GPU 없이 흐름 확인
    python ch03/pick_place.py --backend http --episodes 10      # Isaac Sim (ch02/robot_server.py 필요)

과제: 블록 3개(빨강·초록·노랑)를 파란 트레이의 정해진 칸에 하나씩 옮긴다.
에피소드마다 블록 위치와 회전(yaw)이 seed에 따라 바뀐다. 물체 위치는 시뮬레이터의 정확한 값(GT)을 쓴다.
AI 모델은 한 번도 부르지 않는다.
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
import numpy as np  # noqa: E402

from backends.scene_spec import CUBE_SIZE, TRAY  # noqa: E402
from robots import RobotAPI, franka  # noqa: E402
from robots.kinematics import down_pose, ik  # noqa: E402

ORDER = ["red_block", "green_block", "yellow_block"]
SLOTS = {"red_block": (0.51, 0.16), "green_block": (0.59, 0.16), "yellow_block": (0.55, 0.24)}  # 트레이 칸 (x, y)
SAFE_Z = 0.15  # 이동할 때의 높이
GRASP_Z = CUBE_SIZE / 2  # 손가락 끝을 블록 중심 높이에
TRAY_TOP = TRAY["position"][2] + TRAY["size"][2] / 2
PLACE_Z = TRAY_TOP + CUBE_SIZE / 2 + 0.005  # 트레이 위 5mm에서 놓는다
MAX_GRASP_TRIES = 2
MIN_Q2_RAD = 0.10  # 관절 2가 0 근처면 관절 1·3이 한 축에 놓여 팔이 목표에서 미끄러진다 (03-2 실측)
SAFE_Z_STEPS = (0.15, 0.20, 0.25)


def safe_z_for(x, y, yaw):
    """(x, y) 위에서 멈춰 설 높이를 고른다. 그 자세의 관절 2가 0에 가까우면 5cm씩 올린다."""
    for z in SAFE_Z_STEPS:
        q, ok, _ = ik(down_pose(x, y, z, yaw), np.array(franka.READY_JOINTS[:7]), "tcp")
        if ok and abs(q[1]) >= MIN_Q2_RAD:
            return z
    return SAFE_Z_STEPS[-1]


class Counter:
    """RobotAPI 호출 수를 센다."""

    def __init__(self, robot):
        self.robot, self.n = robot, 0

    def __getattr__(self, name):
        fn = getattr(self.robot, name)
        if name in ("move_to", "grasp", "release", "home"):
            def wrapped(*a, **k):
                self.n += 1
                return fn(*a, **k)
            return wrapped
        return fn


def pick_and_place(robot, name, log):
    """블록 하나를 집어 정해진 칸에 놓는다. 단계마다 결과를 확인하고 실패하면 이유를 남긴다."""
    for attempt in range(1, MAX_GRASP_TRIES + 1):
        st = robot.get_state()
        x, y, _ = st["objects"][name]
        yaw = st["objects_yaw_deg"][name]  # 손가락이 블록 면과 나란하도록 블록 yaw에 맞춘다
        z_up = safe_z_for(x, y, yaw)
        if z_up != SAFE_Z:
            log.append(f"{name} 접근 높이 {z_up:.2f}m (관절 2 특이 자세 회피)")
        for r in (robot.move_to(x, y, z_up, yaw), robot.move_to(x, y, GRASP_Z, yaw)):
            if not r["ok"]:
                return f"접근 실패: {r['message']}"
        g = robot.grasp()
        robot.move_to(x, y, z_up, yaw)
        held = robot.get_state()
        if g["ok"] and held["holding"] and held["objects"][name][2] > z_up - 0.05:
            break
        log.append(f"{name} 잡기 {attempt}회차 실패: {g['message']}")
        robot.release()
    else:
        return "잡기 실패"
    sx, sy = SLOTS[name]
    for r in (robot.move_to(sx, sy, safe_z_for(sx, sy, 0.0), 0.0), robot.move_to(sx, sy, PLACE_Z, 0.0)):  # 놓을 때는 yaw 0으로 칸에 맞춘다
        if not r["ok"]:
            return f"운반 실패: {r['message']}"
    robot.release()
    robot.move_to(sx, sy, SAFE_Z, 0.0)
    return None


def evaluate(state, name):
    x, y, z = state["objects"][name]
    sx, sy = SLOTS[name]
    tx, ty, _ = TRAY["position"]
    half = TRAY["size"][0] / 2 - CUBE_SIZE / 2  # 블록 전체가 트레이 위에 있어야 한다
    on_tray = abs(x - tx) <= half and abs(y - ty) <= half and 0.025 < z < 0.05
    return {"on_tray": on_tray, "slot_error_m": round(math.dist((x, y), (sx, sy)), 4),
            "yaw_after_deg": state["objects_yaw_deg"][name], "z_m": z}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab03-2_results.jsonl"))
    ap.add_argument("--shutdown", action="store_true")
    args = ap.parse_args()

    if args.backend == "fake":
        from backends.fake import FakeBackend
        backend = FakeBackend()
    else:
        from backends.http import HttpBackend
        backend = HttpBackend(args.url, timeout_s=120)
    robot = Counter(RobotAPI(backend, log_path=ROOT / "logs" / f"lab03-2_{args.backend}_actions.jsonl"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    for ep in range(args.episodes):
        seed = args.seed0 + ep
        backend.reset(seed=seed)
        start_state, t0, n0 = robot.get_state(), time.perf_counter(), robot.n
        layout = {n: start_state["objects"][n][:2] + [start_state["objects_yaw_deg"][n]] for n in ORDER}
        notes, failures = [], {}
        for name in ORDER:
            if hasattr(backend, "annotate"):  # 녹화 화면에 지금 하는 일을 표시
                backend.annotate(instruction=f"{name} → 트레이 칸", understanding="규칙 기반 프로그램 (AI 호출 0)",
                                 latency_s=0.0, tokens="-", ai_calls=0)
            err = pick_and_place(robot, name, notes)
            if err:
                failures[name] = err
        robot.home()
        end = robot.get_state()
        evals = {n: evaluate(end, n) for n in ORDER}
        rec = {"episode": ep, "seed": seed, "layout": layout, "failures": failures, "notes": notes,
               "eval": evals, "placed": sum(e["on_tray"] for e in evals.values()),
               "api_calls": robot.n - n0, "wall_s": round(time.perf_counter() - t0, 2),
               "sim_s": round(end["sim_time_s"] - start_state["sim_time_s"], 2)}
        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        errs = ", ".join(f"{e['slot_error_m'] * 1000:.1f}" for e in evals.values())
        print(f"[ep{ep} seed={seed}] 성공 {rec['placed']}/3 | 칸 오차(mm) {errs} | API {rec['api_calls']}회 "
              f"| 실제 {rec['wall_s']}s 시뮬 {rec['sim_s']}s {'| ' + '; '.join(notes + list(failures.values())) if notes or failures else ''}")
    if args.shutdown and args.backend == "http":
        backend.shutdown()


if __name__ == "__main__":
    main()
