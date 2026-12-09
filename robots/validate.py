"""행동 검증: 백엔드로 보내기 전에 좌표·단위·작업 영역을 확인한다 (책 02-4, 06-3에서 Safety Guard로 확장).

검증 메시지는 사람이 읽고, 04장부터는 AI 모델도 읽는다. 무엇이 왜 틀렸고 어떻게 고치면 되는지 적는다.
"""
import math

from . import franka

MM_SUSPECT_M = 3.0  # 로봇 팔이 닿는 거리는 1m 안팎. 이보다 크면 mm로 준 값일 가능성이 크다


def check_move(x, y, z, yaw_deg=0.0, workspace=franka.WORKSPACE) -> list[str]:
    """move_to 인자의 문제 목록. 비어 있으면 통과."""
    problems = []
    values = {"x": x, "y": y, "z": z, "yaw_deg": yaw_deg}
    for name, v in values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            problems.append(f"{name}={v!r}: 유한한 숫자가 아닙니다")
    if problems:
        return problems
    for name in ("x", "y", "z"):
        v = values[name]
        if abs(v) > MM_SUSPECT_M:
            problems.append(f"{name}={v}: m 단위로 보기에는 너무 큽니다. mm로 준 값이라면 1000으로 나누세요 (예: {v} → {v / 1000:g})")
    if problems:
        return problems
    for name in ("x", "y", "z"):
        lo, hi = workspace[name]
        v = values[name]
        if not lo <= v <= hi:
            problems.append(f"{name}={v:g} m: 작업 영역 {lo:g}~{hi:g} m 밖입니다")
    if not -180.0 <= yaw_deg <= 180.0:
        problems.append(f"yaw_deg={yaw_deg:g}: -180~180도 사이로 주세요")
    return problems
