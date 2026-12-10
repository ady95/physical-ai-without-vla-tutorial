"""06-3. Safety Guard의 특이 자세 기준(관절 2 < 0.10 rad)이 얼마나 보수적인지 잰다 (lab06-3).

블록 위쪽 두 지점에서 트레이 위 (0.55, 0.20, z)로 옮기면서, 가드 판정과 가드 없이 실행한 결과를 나란히 적는다.

    python ch06/singularity_sweep.py --backend http
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch06.agentic_policy import make_backend  # noqa: E402
from harness.safety_guard import SafetyGuard  # noqa: E402
from robots import RobotAPI  # noqa: E402

STARTS = [(0.58, -0.16), (0.44, -0.23)]
HEIGHTS = [0.30, 0.33, 0.36, 0.38, 0.40, 0.45, 0.50, 0.55]
TARGET_XY = (0.55, 0.20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    args = ap.parse_args()
    backend = make_backend(args.backend, args.url)
    robot, guard = RobotAPI(backend), SafetyGuard()
    print("start          z     guard   q2_rad   실행 결과")
    for sx, sy in STARTS:
        for z in HEIGHTS:
            backend.reset(seed=0)
            robot.move_to(sx, sy, z, 0.0)
            v = guard.check_move(robot.get_state(), *TARGET_XY, z, 0.0)
            r = robot.move_to(*TARGET_XY, z, 0.0)  # 가드 판정과 관계없이 실행해 본다
            q2 = v.info.get("q2_rad", "")
            print(f"({sx}, {sy})  {z:.2f}  {'허용' if v.ok else '거절'}    {q2!s:7}  {r['message']}", flush=True)
            backend.home()


if __name__ == "__main__":
    main()
