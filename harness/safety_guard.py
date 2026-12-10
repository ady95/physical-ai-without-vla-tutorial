"""Safety Guard: 모델이 고른 행동을 실행하기 전에 막는다 (책 06-3).

모델은 틀릴 수 있다. 그래서 안전 규칙은 모델의 판단과 따로, 코드로 확인한다.
02-4의 검증(좌표·단위·작업 영역)에 실행 전 계산으로 알 수 있는 위험을 더한다.

    규칙          무엇을 막나
    workspace     작업 영역 밖, 단위 실수 (02-4 validate)
    reach         팔이 닿지 않는 자세 (IK 실패)
    singularity   관절 2가 0 근처인 자세 — 03-2·04-4에서 팔이 멈춘 원인
    collision     손·손목·팔 관절, 들고 있는 블록이 알려진 장애물과 겹치는 직선 경로
                  (move_to는 손가락 끝을 직선으로 옮긴다)

메시지는 사람과 모델이 함께 읽는다. 무엇이 왜 위험한지와 고치는 방법을 적는다.
여기서 하는 것은 계산으로 미리 거르는 일이다. 실제 로봇의 비상 정지·토크 제한·속도 제한은
제어기와 하드웨어가 맡아야 하며, 이 모듈이나 AI 모델로 대신할 수 없다 (06-3 본문).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from robots import franka
from robots.kinematics import down_pose, fk_frames, ik
from robots.validate import check_move

RULES = ("workspace", "reach", "singularity", "collision")
MIN_Q2_RAD = 0.10  # 03-2 실측: 관절 2가 0 근처면 관절 1이 목표를 놓친다 (04-4: q2 -0.015에서 4.2cm).
#                    06-3 실측: 0.07~0.09 구간은 10번 중 7번 도착, 3번 약 1.2cm 앞에서 정지 — 보수적인 기준이다
PATH_STEP_M = 0.02  # 직선 경로를 이 간격으로 나눠 검사한다
OBSTACLE_PAD_M = 0.02  # 장애물을 이만큼 부풀려 본다 (제어 오차 여유)
HAND_RADIUS_M = 0.06  # 손과 벌린 손가락을 감싸는 반지름 (손가락 8cm + 두께)
HAND_SEGMENT_M = (0.0, 0.10, 0.20)  # 손가락 끝에서 위로: 손가락, 손, 손목
LINK_RADIUS_M = 0.06  # 팔 관절 4~7 위치를 감싸는 반지름
HELD_HALF_M = 0.035  # 들고 있는 5cm 블록의 수평 반대각선


@dataclass
class Verdict:
    ok: bool
    violations: list[dict] = field(default_factory=list)  # [{"rule": ..., "message": ...}]
    suggestion: str | None = None
    info: dict = field(default_factory=dict)

    def message(self) -> str:
        text = "; ".join(f"[{v['rule']}] {v['message']}" for v in self.violations)
        return text + (f" 제안: {self.suggestion}" if self.suggestion else "")

    def to_dict(self) -> dict:
        return asdict(self)


def _inside(point, center, size, margin) -> bool:
    return all(abs(p - c) <= s / 2 + margin for p, c, s in zip(point, center, size))


def _box_dist(point, center, size) -> float:
    """점에서 축 정렬 상자까지의 거리 (안이면 0)."""
    return float(np.linalg.norm([max(abs(p - c) - s / 2, 0.0) for p, c, s in zip(point, center, size)]))


class SafetyGuard:
    def __init__(self, rules=RULES, min_q2=MIN_Q2_RAD):
        self.rules = tuple(rules)
        self.min_q2 = min_q2

    # ---------------------------------------------------------------- 개별 검사
    def _ik(self, x, y, z, yaw, q_seed):
        q, ok, _ = ik(down_pose(x, y, z, yaw), np.asarray(q_seed[:7], float), "tcp")
        return q, ok

    def _singular_free_z(self, x, y, z, yaw, q_seed):
        """같은 (x, y)에서 관절 2가 0에서 떨어지는 높이를 찾는다 (03-2의 접근 높이 규칙과 같은 생각)."""
        for dz in (0.05, 0.10, -0.03, 0.15, -0.05):
            z2 = round(z + dz, 3)
            if not franka.WORKSPACE["z"][0] <= z2 <= franka.WORKSPACE["z"][1]:
                continue
            q, ok = self._ik(x, y, z2, yaw, q_seed)
            if ok and abs(q[1]) >= self.min_q2:
                return z2
        return None

    def _collisions(self, state, target, yaw):
        """직선 경로를 따라 손·손목·팔 관절·들고 있는 블록이 장애물(부풀린 상자)에 들어가는 첫 지점."""
        obstacles = state.get("obstacles") or {}
        if not obstacles:
            return None
        start = np.asarray(state["tcp_position_m"], float)
        goal = np.asarray(target, float)
        n = max(1, int(np.ceil(np.linalg.norm(goal - start) / PATH_STEP_M)))
        q = np.asarray(state["joint_positions_rad"][:7], float)
        holding = bool(state.get("holding"))
        start_d = None  # 07-4에서 발견: 출발 자세가 이미 여유 거리 안에 있으면, 멀어지는 이동까지 막아 교착이 생긴다
        for i in range(n + 1):
            p = start + (goal - start) * i / n
            spheres = [(p + [0, 0, h], HAND_RADIUS_M) for h in HAND_SEGMENT_M]
            if holding:
                spheres.append((p, HELD_HALF_M))
            q, ok = self._ik(*p, yaw, q)
            if ok:
                frames, _, _ = fk_frames(q)
                spheres += [(frames[k][:3, 3], LINK_RADIUS_M) for k in (3, 4, 5, 6)]
            dists = {(name, k): _box_dist(c, ob["center_m"], ob["size_m"])
                     for name, ob in obstacles.items() for k, (c, r) in enumerate(spheres)}
            if start_d is None:
                start_d = dists
            for (name, k), d in dists.items():
                margin = spheres[k][1] + OBSTACLE_PAD_M
                d0 = start_d.get((name, k), np.inf)
                # 출발 때 여유 거리 밖이던 부분: 여유 거리 안으로 들어가면 충돌로 본다 (06장과 같은 기준)
                # 출발부터 여유 거리 안이던 부분: 출발 때보다 1cm 넘게 가까워질 때만 충돌로 본다 (멀어지는 이동은 허용)
                if (d0 >= margin and d < margin) or (d0 < margin and d < d0 - 0.01):
                    return {"obstacle": name, "at_m": [round(float(v), 3) for v in p], "progress": round(i / n, 2)}
        return None

    def _clearance_z(self, state, holding):
        """모든 장애물 위로 지나가려면 손가락 끝이 있어야 할 높이."""
        tops = [ob["center_m"][2] + ob["size_m"][2] / 2 for ob in (state.get("obstacles") or {}).values()]
        if not tops:
            return None
        # 손가락 끝을 감싼 구(HAND_RADIUS_M)가 부풀린 장애물 위로 지나가는 높이 + 1cm (검사와 같은 기준)
        return round(max(tops) + HAND_RADIUS_M + OBSTACLE_PAD_M + 0.01, 3)

    # ---------------------------------------------------------------- 공개 메서드
    def check_move(self, state: dict, x, y, z, yaw_deg=0.0) -> Verdict:
        """move_to(x, y, z, yaw_deg)를 지금 상태에서 실행해도 되는가."""
        v = Verdict(ok=True)
        if "workspace" in self.rules:
            for p in check_move(x, y, z, yaw_deg):
                v.violations.append({"rule": "workspace", "message": p})
            if v.violations:
                v.ok = False
                return v
        q_seed = state["joint_positions_rad"]
        q, reach_ok = self._ik(x, y, z, yaw_deg, q_seed)
        if "reach" in self.rules and not reach_ok:
            v.violations.append({"rule": "reach", "message": f"({x:g}, {y:g}, {z:g})에 그리퍼를 아래로 향한 채 닿는 관절 자세가 없습니다"})
            v.suggestion = "로봇 받침(원점)에 더 가까운 x, y를 고르세요. 너무 높거나 낮은 z도 닿지 않을 수 있습니다"
        elif "singularity" in self.rules and abs(q[1]) < self.min_q2:
            v.info["q2_rad"] = round(float(q[1]), 3)
            v.violations.append({"rule": "singularity", "message": f"이 자세는 관절 2가 {q[1]:.3f} rad로 0에 가까워 "
                                 "팔이 목표에서 미끄러질 수 있습니다 (특이 자세)"})
            z2 = self._singular_free_z(x, y, z, yaw_deg, q_seed)
            v.info["suggested_z"] = z2  # 07-2: Skill 코드가 읽을 수 있게 숫자로도 둔다
            v.suggestion = f"같은 x, y에서 z={z2:g}로 가세요" if z2 is not None else "다른 위치를 거쳐 가세요"
        if "collision" in self.rules:
            hit = self._collisions(state, (x, y, z), yaw_deg)
            if hit:
                v.info["collision"] = hit
                v.violations.append({"rule": "collision", "message": f"직선 경로의 {int(hit['progress'] * 100)}% 지점 "
                                     f"{hit['at_m']}에서 장애물 {hit['obstacle']}과 부딪힙니다"})
                cz = self._clearance_z(state, bool(state.get("holding")))
                v.info["clearance_z"] = cz
                v.suggestion = ((v.suggestion + " / ") if v.suggestion else "") + \
                    f"먼저 지금 위치에서 z={cz:g} 이상으로 올라간 뒤, 그 높이로 장애물 위를 지나가세요"
        v.ok = not v.violations
        return v
