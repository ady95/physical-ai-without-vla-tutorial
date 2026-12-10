"""가짜 로봇 백엔드: 물리·렌더링 없이 즉시 움직인다 (책 02-4).

GPU와 Isaac Sim 없이 Robot API, 검증, 로그, 에이전트 흐름을 시험할 때 쓴다.
손가락 끝이 블록 중심에서 1.5cm 안에 있을 때 grasp하면 잡은 것으로 본다. 충돌과 관절 한계는 보지 않는다.
"""
import copy
import math

import numpy as np

from robots import franka
from robots.kinematics import down_pose, fk, ik
from robots.interface import ActionResult, RobotState

from .scene_spec import BLOCKS, CUBE_SIZE, TRAY, fold_yaw, random_layout

GRASP_RADIUS_M = 0.015
HOME_TCP = [0.4632, 0.0053, 0.3836]  # Isaac Sim 준비 자세에서 잰 손가락 끝 위치
HOME_YAW = 4.3


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.tcp, self.yaw = list(HOME_TCP), HOME_YAW
        self.width = franka.GRIPPER_MAX_WIDTH_M
        self.held = None
        self.objects = {n: list(p) for n, (p, _) in BLOCKS.items()}
        self.yaws = {n: 0.0 for n in BLOCKS}
        self.t = 0.0
        self.q = list(franka.READY_JOINTS)  # 관절 각도: move_to는 IK로, move_joints는 그대로 갱신
        self.obstacles = {}  # 06장: 장애물은 상태에만 나타난다. 가짜 로봇은 충돌을 계산하지 않는다

    def get_state(self) -> RobotState:
        return RobotState(tcp_position_m=[round(v, 4) for v in self.tcp], tcp_yaw_deg=self.yaw,
                          gripper_width_m=self.width, holding=self.held is not None,
                          joint_positions_rad=[round(v, 4) for v in self.q],
                          objects=copy.deepcopy(self.objects), sim_time_s=round(self.t, 3),
                          objects_yaw_deg=dict(self.yaws), obstacles=copy.deepcopy(self.obstacles))

    def _result(self, ok, action, message="", **detail):
        return ActionResult(ok=ok, action=action, message=message, state=self.get_state(), detail=detail)

    def move_to(self, x, y, z, yaw_deg):
        q, ok, _ = ik(down_pose(x, y, z, yaw_deg), np.array(self.q[:7]), "tcp")
        if ok:
            self.q = [float(v) for v in q] + self.q[7:]
        self._set_tcp([x, y, z], yaw_deg)
        return self._result(True, "move_to", "도착", position_error_m=0.0)

    def move_joints(self, q):
        """관절 각도로 이동 (04-2). FK로 손가락 끝을 계산한다. 그리퍼가 아래를 향하지 않아도 yaw만 읽는다."""
        self.q = [float(v) for v in q] + self.q[7:]
        T = fk(np.array(q), "tcp")
        self._set_tcp([float(v) for v in T[:3, 3]], math.degrees(math.atan2(T[1, 0], T[0, 0])))
        return self._result(True, "move_joints", "도착", tcp_position_m=[round(v, 4) for v in self.tcp],
                            gripper_down=bool(T[2, 2] < -0.99))

    def _set_tcp(self, xyz, yaw_deg):
        self.tcp, self.yaw = list(xyz), yaw_deg
        x, y, z = xyz
        if self.held:
            self.yaws[self.held] = fold_yaw(self.yaws[self.held] + yaw_deg - self.yaw_at_grasp)
            self.yaw_at_grasp = yaw_deg
            self.objects[self.held] = [x, y, z]
        self.t += 1.0

    def grasp(self):
        self.t += 1.0
        for name, p in self.objects.items():
            if sum((a - b) ** 2 for a, b in zip(p, self.tcp)) ** 0.5 < GRASP_RADIUS_M:
                self.held, self.width = name, CUBE_SIZE
                self.yaw_at_grasp = self.yaw
                return self._result(True, "grasp", f"{name}을(를) 잡았습니다")
        self.width = 0.0
        return self._result(False, "grasp", "손가락 사이에 잡힌 물체가 없습니다")

    def release(self):
        self.t += 1.0
        if self.held:  # 놓은 물체는 바로 아래 바닥·트레이·다른 블록 위로 떨어진다고 본다
            p = self.objects[self.held]
            tx, ty, tz = TRAY["position"]
            on_tray = abs(p[0] - tx) <= TRAY["size"][0] / 2 and abs(p[1] - ty) <= TRAY["size"][1] / 2
            floor = tz + TRAY["size"][2] / 2 if on_tray else 0.0
            for name, q in self.objects.items():  # 아래에 다른 블록이 있으면 그 위에 쌓인다 (03-4)
                if name != self.held and abs(q[0] - p[0]) < CUBE_SIZE / 2 and abs(q[1] - p[1]) < CUBE_SIZE / 2                         and q[2] < p[2]:
                    floor = max(floor, q[2] + CUBE_SIZE / 2)
            self.objects[self.held] = [p[0], p[1], round(floor + CUBE_SIZE / 2, 4)]
        self.held, self.width = None, franka.GRIPPER_MAX_WIDTH_M
        return self._result(True, "release", "그리퍼를 열었습니다")

    def reset(self, seed=0):
        """블록을 seed로 정한 무작위 배치에 놓고 준비 자세로 (03-2). 실험 제어용이며 AI 도구는 아니다."""
        self.__init__()
        for name, (x, y, yaw) in random_layout(seed).items():
            self.objects[name], self.yaws[name] = [x, y, CUBE_SIZE / 2], yaw
        return self._result(True, "reset", f"seed={seed}")

    def disturb(self, kind, **kw):
        """06장 실험 제어 (Isaac Sim 백엔드와 같은 종류). AI 도구가 아니다."""
        self.t += 1.0
        if kind == "move_object":
            name = kw["name"]
            if self.held == name:
                self.held, self.width = None, franka.GRIPPER_MAX_WIDTH_M
            self.objects[name] = [float(kw["x"]), float(kw["y"]), CUBE_SIZE / 2]
            self.yaws[name] = fold_yaw(float(kw.get("yaw_deg", 0.0)))
        elif kind == "drop":
            self.release()
        elif kind == "add_obstacle":
            self.obstacles[kw["name"]] = {"center_m": [float(v) for v in kw["center"]], "size_m": [float(v) for v in kw["size"]]}
        elif kind == "clear_obstacles":
            self.obstacles.clear()
        else:
            return self._result(False, "disturb", f"알 수 없는 교란: {kind}")
        return self._result(True, "disturb", kind)

    def observe(self):
        raise NotImplementedError("가짜 백엔드에는 카메라가 없습니다. 04-3은 Isaac Sim이나 저장된 관찰 파일로 실습합니다")

    def home(self):
        self.release()
        self.q = list(franka.READY_JOINTS)
        self.tcp, self.yaw = list(HOME_TCP), HOME_YAW
        return self._result(True, "home", "준비 자세")
