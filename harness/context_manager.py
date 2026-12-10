"""Context Manager: 모델에게 줄 로봇·환경 정보를 블록 단위로 조립한다 (책 05장).

같은 모델도 어떤 정보를 받느냐에 따라 행동이 달라진다. 정보를 블록으로 나눠 두면
- 실험에서 블록을 하나씩 더하거나 빼서 효과를 잴 수 있고 (05-4 Ablation)
- 블록마다 길이(토큰)를 따로 셀 수 있다 (05-1 비용)

블록 이름                내용
robot_name             로봇 이름만
frame                  좌표계·단위·TCP 정의
workspace              작업 영역 한계, 그리퍼 열림 폭, 그리퍼 방향과 yaw
object_geometry        물체 크기와 "center" 좌표의 뜻, 트레이 윗면 높이
task_criteria          성공 판정 기준
kinematics             관절 구조(DH)·관절 한계·준비 자세 (관절 공간 행동용)
experience             과거 실행에서 얻은 교훈 (05-4 조건 F)
"""
from __future__ import annotations

import json

from backends.scene_spec import CUBE_SIZE, TRAY
from robots import franka
from robots.kinematics import DH, FLANGE_D, Q_MAX, Q_MIN

BLOCKS: dict[str, str] = {
    "robot_name": "You control a Franka Panda robot arm.",
    "frame": ("Coordinates are in the robot base frame, in meters: x forward from the robot, y to the robot's left, "
              "z up, origin at the base center on the floor. Positions of the arm refer to the TCP, the midpoint "
              "between the two fingertips."),
    "workspace": ("Workspace limits for the TCP: x 0.25..0.75, y -0.55..0.55, z 0.015..0.60 (commands outside are "
                  "rejected). The gripper points straight down during move_to; yaw_deg rotates it about the vertical "
                  "axis (counter-clockwise seen from above is positive; at 0 the fingers close along y). "
                  f"The fingers open to {franka.GRIPPER_MAX_WIDTH_M} m."),
    "object_geometry": (f"Blocks are cubes with {CUBE_SIZE} m edges resting on the floor; a block's `position_m` is its cube "
                        f"center, so its top face is {CUBE_SIZE / 2} m above the center. A cube looks the same every 90 degrees "
                        f"of yaw. The tray is a {TRAY['size'][0]} x {TRAY['size'][1]} m plate whose top surface is at "
                        f"z = {TRAY['position'][2] + TRAY['size'][2] / 2} m."),
    "task_criteria": "",  # 작업마다 다르다 — 아래 CRITERIA에서 채운다
    "kinematics": ("Arm kinematics (modified DH, rows a, d, alpha per joint, angles in radians): "
                   + json.dumps([[round(a, 4), round(d, 4), round(al, 4)] for a, d, al in DH])
                   + f"; flange offset d = {FLANGE_D} m; the hand is rotated -45 degrees about the flange z axis; TCP is {franka.TCP_OFFSET_M} m beyond the hand along its z axis. "
                   f"Joint limits min {[round(float(v), 3) for v in Q_MIN]}, max {[round(float(v), 3) for v in Q_MAX]}. "
                   f"Ready pose {franka.READY_JOINTS[:7]} puts the TCP near (0.46, 0.01, 0.38) pointing down."),
}

# 성공 기준은 작업마다 다르다. 다른 작업의 기준을 그대로 두면 지시와 충돌한다 (05-3에서 실측).
_JUDGED = "Success is judged from the simulator after the episode: "
_FREE = " Nothing may be held by the gripper at the end."
CRITERIA: dict[str, str] = {
    "tray": _JUDGED + ("the block must rest fully on the tray (its center within 0.075 m of the tray center in x and "
                       "y, height 0.025..0.05 m) and must not be held by the gripper."),  # 05-4 기록 당시 문장 그대로
    "stack": _JUDGED + ("the red block must rest on top of the green block (centers within 0.02 m in x and y, the red "
                        "center 0.04..0.06 m higher than the green center).") + _FREE,
    "farthest": _JUDGED + ("the block farthest from the robot base (horizontal distance at the start) must rest on the "
                           "tray; the other blocks must not move more than 0.01 m.") + _FREE,
    "yellow_center": _JUDGED + ("the yellow block must rest on the tray with its center within 0.02 m of the tray center "
                                "in x and y; the red and green blocks must not move more than 0.01 m.") + _FREE,
}
BLOCKS["task_criteria"] = CRITERIA["tray"]  # 기본값: 3·4장의 과제 (빨간 블록 → 트레이)


# 05-4 Ablation 조건: 앞 조건에 블록을 하나씩 더한다
CONDITIONS: dict[str, list[str]] = {
    "A": ["robot_name"],
    "B": ["robot_name", "frame"],
    "C": ["robot_name", "frame", "workspace"],
    "D": ["robot_name", "frame", "workspace", "object_geometry"],
    "E": ["robot_name", "frame", "workspace", "object_geometry", "task_criteria"],
    "F": ["robot_name", "frame", "workspace", "object_geometry", "task_criteria", "experience"],
}


def build(names: list[str], extra: dict[str, str] | None = None) -> str:
    """블록 이름 목록 → 하나의 지시문. extra로 블록 내용을 덮어쓰거나 추가한다 (예: experience)."""
    table = {**BLOCKS, **(extra or {})}
    return "\n".join(table[n] for n in names if table.get(n))


def approx_tokens(text: str) -> int:
    """대략적인 토큰 수 (영어 기준 4글자 ≈ 1토큰). 실제 값은 API 응답의 usage로 잰다."""
    return max(1, round(len(text) / 4))
