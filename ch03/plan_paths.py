"""03-1. 같은 두 점을 관절 공간 보간과 작업 공간 직선으로 이어 비교한다. Isaac Sim 없이 실행된다.

    python ch03/plan_paths.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from harness.motion_planner import joint_path, line_path, path_report, retime  # noqa: E402
from robots import franka  # noqa: E402
from robots import kinematics as K  # noqa: E402

A, B = (0.45, -0.30, 0.15), (0.55, 0.20, 0.15)  # 빨간 블록 위 → 트레이 위 (TCP, m)
ready = np.array(franka.READY_JOINTS[:7])
qA, okA, _ = K.ik(K.down_pose(*A), ready)
qB, okB, _ = K.ik(K.down_pose(*B), qA)
print("IK A:", okA, qA.round(3), "\nIK B:", okB, qB.round(3))

report = {
    "straight_distance_m": round(float(np.linalg.norm(np.subtract(B, A))), 4),
    "joint_interpolation": path_report(joint_path(qA, qB), A, B),
    "task_space_line": path_report(line_path(A, B, qA), A, B),
}
print(json.dumps(report, ensure_ascii=False, indent=2))
targets = retime(line_path(A, B, qA), duration_s=2.0)
print(f"2초 궤적: 관절 목표 {len(targets)}개 (60Hz), 첫 스텝 이동 {np.abs(targets[1] - targets[0]).max():.5f} rad,"
      f" 가운데 스텝 이동 {np.abs(targets[61] - targets[60]).max():.5f} rad")
