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


def check_joints(q, workspace=franka.WORKSPACE) -> list[str]:
    """move_joints 인자(팔 관절 7개, rad)의 문제 목록 (04-2).

    관절 한계와 함께, 그 자세의 손가락 끝(FK)이 작업 영역 안인지도 본다. 관절 명령은 move_to 검증을 거치지 않으므로
    같은 안전 기준을 여기서 다시 적용한다.
    """
    from .kinematics import Q_MAX, Q_MIN, fk

    if not isinstance(q, (list, tuple)) or len(q) != 7:
        return [f"관절 각도 7개(rad)가 필요합니다. 받은 값: {q!r}"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in q):
        return [f"유한한 숫자가 아닌 값이 있습니다: {q!r}"]
    if max(abs(v) for v in q) > 2 * math.pi:
        return [f"{max(q, key=abs):g}: rad로 보기에는 너무 큽니다. 도(degree)로 준 값이라면 rad로 바꾸세요"]
    problems = [f"관절 {i + 1} = {v:.3f} rad: 한계 {lo:.3f}~{hi:.3f} 밖입니다"
                for i, (v, lo, hi) in enumerate(zip(q, Q_MIN, Q_MAX)) if not lo <= v <= hi]
    if problems:
        return problems
    x, y, z = (float(v) for v in fk(q, "tcp")[:3, 3])
    for name, v in (("x", x), ("y", y), ("z", z)):
        lo, hi = workspace[name]
        if not lo <= v <= hi:
            problems.append(f"이 자세의 손가락 끝 {name}={v:.3f} m: 작업 영역 {lo:g}~{hi:g} m 밖입니다")
    return problems
