"""Task Evaluator: 블록 3개를 트레이 칸에 옮기는 작업의 성공 판정 (책 03-2, 03-3).

프로그램이 "성공했다"고 보고한 내용은 보지 않는다. 에피소드가 끝난 뒤 시뮬레이터에서 읽은
블록 위치만으로 판정한다. 사람이 짠 코드, AI가 짠 코드, AI가 직접 조작한 결과를 모두 같은 함수로 채점한다.
"""
from __future__ import annotations

import math

from backends.scene_spec import CUBE_SIZE, TRAY

ORDER = ["red_block", "green_block", "yellow_block"]
SLOTS = {"red_block": (0.51, 0.16), "green_block": (0.59, 0.16), "yellow_block": (0.55, 0.24)}  # 트레이 칸 (x, y)
TRAY_TOP = TRAY["position"][2] + TRAY["size"][2] / 2


def evaluate_block(state: dict, name: str) -> dict:
    x, y, z = state["objects"][name]
    sx, sy = SLOTS[name]
    tx, ty, _ = TRAY["position"]
    half = TRAY["size"][0] / 2 - CUBE_SIZE / 2  # 블록 전체가 트레이 위에 있어야 한다
    on_tray = abs(x - tx) <= half and abs(y - ty) <= half and 0.025 < z < 0.05
    return {"on_tray": on_tray, "slot_error_m": round(math.dist((x, y), (sx, sy)), 4),
            "yaw_after_deg": state.get("objects_yaw_deg", {}).get(name), "z_m": z}


def evaluate_episode(state: dict) -> dict:
    evals = {n: evaluate_block(state, n) for n in ORDER}
    return {"eval": evals, "placed": sum(e["on_tray"] for e in evals.values())}
