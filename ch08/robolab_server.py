"""RoboLab 작업을 02장 로봇 서버와 같은 HTTP 규약으로 연다 (책 08-4, lab08-4).

RoboLab 컨테이너(Isaac Sim 6.0.1 / Isaac Lab 3.0 beta) 안에서 실행한다. 하네스(06·07장 AgentLoop)는
다른 파이썬에서 HttpBackend로 접속하므로, 6·7장 코드를 그대로 RoboLab 작업에 쓸 수 있다.

    /workspace/isaaclab/_isaac_sim/python.sh ch08/robolab_server.py --headless --task BananaInBowlTask --seed 0

- 로봇: RoboLab의 DROID(Franka Panda + Robotiq 2F-85), 절대 엔드이펙터 IK 등록(auto_register_droid_abs_ik_envs)
- 좌표: 로봇 받침 원점 = 환경 원점. 하네스가 쓰는 TCP는 두 손가락 패드의 중앙이다
  (RoboLab eef_frame에서 아래로 TCP_OFFSET_M, 08-4 실측)
- 시뮬레이션은 명령을 실행할 때만 진행한다. 모델이 추론하는 동안 물리 엔진은 멈춰 있다(Astranomy와 같은 조건)
- 성공 판정은 RoboLab의 종료 조건(terminated)을 그대로 쓴다. 하네스 쪽 판단과 별개다
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2  # noqa: F401  RoboLab 예제와 같이 isaaclab보다 먼저 import한다
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="BananaInBowlTask")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--port", type=int, default=8810)
parser.add_argument("--instruction-type", default="default", choices=["default", "vague", "specific"])
parser.add_argument("--context", default="full", choices=["full", "bbox", "center"],
                    help="모델에 넘길 물체 정보 (08-5): full=경계 상자+grasp_hint, bbox=경계 상자만, center=위치·yaw만")
parser.add_argument("--record", default=None,
                    help="영상 녹화: 이 경로(.mp4)에 RoboLab 카메라 3대를 이어 붙인 영상을 제어 스텝마다 한 장씩 저장")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True  # RoboLab 장면 설정이 카메라를 포함한다
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import robolab.constants  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz  # noqa: E402
from robolab.eval.gt_state import GroundTruthStateExporter  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs  # noqa: E402
from robolab.robots.droid import EEF_OFFSET_ROT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backends.http import serve  # noqa: E402
from robots.interface import ActionResult, RobotState  # noqa: E402

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False

TCP_OFFSET_M = 0.131  # eef_frame → 손가락 패드 중앙 (08-4 실측: eef z 0.472일 때 패드 중앙 z 0.341)
MAX_STEP_M = 0.01  # move_to 한 제어 스텝(1/15초)에 움직이는 최대 거리 → 0.15 m/s
SETTLE_STEPS = 20  # 목표에 닿은 뒤 기다리는 최대 스텝
ARRIVE_TOL_M = 0.005
GRIPPER_STEPS = 15
GRIPPER_MAX_STEPS = 45


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(q) -> float:
    """쿼터니언(w, x, y, z)의 z축 회전(도)."""
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class RoboLabBackend:
    name = "robolab"

    def __init__(self, task: str, seed: int, instruction_type: str, context: str = "full"):
        self.context = context
        auto_register_droid_abs_ik_envs(task=task)
        self.env_name = get_envs(task=task)[0]
        self.env, self.cfg = create_env(self.env_name, num_envs=1, use_fabric=True, seed=seed)
        self.task, self.seed = task, seed
        self.instruction = self.cfg.instruction[instruction_type]
        self.frames = self.env.scene["frames"]
        self.ei = self.frames.data.target_frame_names.index("eef_frame")
        self.offinv = [EEF_OFFSET_ROT[0], -EEF_OFFSET_ROT[1], -EEF_OFFSET_ROT[2], -EEF_OFFSET_ROT[3]]
        self.stage = omni.usd.get_context().get_stage()
        self.max_steps = int(self.env.max_episode_length)
        self.video = None
        if args.record:  # RoboLab 평가 스크립트의 sensor 영상과 같은 방식 (카메라 3대 가로 연결, 0.5배 크기)
            from robolab.core.utils.video_utils import VideoWriter
            self.video = VideoWriter(args.record, 15)
        self.hz = 1.0 / (self.cfg.sim.dt * self.cfg.decimation)
        self._reset()

    # ---------------------------------------------------------------- 내부
    def _reset(self):
        self.env.reset()
        self.env.reset()  # RoboLab run_episode와 같이 두 번
        self.gt = GroundTruthStateExporter(self.env, self.cfg)
        self.steps, self.success, self.timeout, self.t0 = 0, False, False, time.time()
        p, q = self._eef()
        self.q_down = q  # 시작 자세: 그리퍼가 아래를 향한다. yaw는 이 자세에서 z축으로 돌린 각도
        self.gripper = 0.0
        self.target = [p[0], p[1], p[2] - TCP_OFFSET_M]
        self.yaw = 0.0
        self.prims, self.local_pts = {}, {}
        g = self._gt()
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if path.startswith("/World/envs/env_0/scene/") and prim.GetName() in g["scene_objects"]:
                self.prims.setdefault(prim.GetName(), prim)
        # use_fabric 모드에서는 USD 스테이지의 물체 자세가 갱신되지 않는다. 그래서 메시 꼭짓점을 처음 한 번 읽어
        # 물체 좌표계로 바꿔 두고, 이후에는 GT 자세(위치·쿼터니언)로 옮겨 쓴다
        for n, prim in self.prims.items():
            P = self._points(n)
            if P is not None:
                d = g["objects"][n]
                R = quat_to_mat([float(v) for v in d["quat"]])
                self.local_pts[n] = (P - np.asarray(d["pos"], dtype=float)) @ R  # = R^T (P - p)

    def _eef(self):
        p = as_torch(self.frames.data.target_pos_w)[0, self.ei] - self.env.scene.env_origins[0]
        q = quat_isaaclab_to_wxyz(as_torch(self.frames.data.target_quat_w)[0, self.ei])
        return p.cpu().tolist(), q.cpu().tolist()

    def _closedness(self) -> float:
        """Robotiq finger_joint 각도로 본 닫힘 정도 (0 열림, 1 닫힘). GT 내보내기와 같은 식이지만 매 스텝 직접 읽는다."""
        robot = self.env.scene["robot"]
        j = robot.data.joint_names.index("finger_joint")
        return float(as_torch(robot.data.joint_pos)[0, j]) / (math.pi / 4)

    def _gt(self):
        return self.gt.export_all([0])[0]

    @property
    def done(self) -> bool:
        return self.success or self.timeout

    def _step(self, tcp, yaw_deg, gripper):
        """한 제어 스텝. tcp는 손가락 패드 중앙 목표."""
        h = math.radians(yaw_deg) / 2
        q = qmul([math.cos(h), 0.0, 0.0, math.sin(h)], self.q_down)
        act = torch.zeros(1, 8, device=self.env.device)
        act[0, :3] = torch.tensor([tcp[0], tcp[1], tcp[2] + TCP_OFFSET_M])
        act[0, 3:7] = torch.tensor(qmul(q, self.offinv))
        act[0, 7] = gripper
        obs, _, term, trunc, _ = self.env.step(act)
        self.steps += 1
        if self.video is not None:
            from robolab.core.observations.observation_utils import unpack_image_obs
            self.video.write(unpack_image_obs(obs, scale=0.5).get("combined_image"))
        if bool(term[0]):
            self.success = True
        elif bool(trunc[0]) or self.steps >= self.max_steps:
            self.timeout = True

    def _ended(self, action):
        why = "RoboLab이 작업 성공으로 에피소드를 끝냈습니다" if self.success else "에피소드 시간 제한에 도달했습니다"
        return ActionResult(ok=self.success, action=action, message=why, state=self.get_state(), detail=self._detail())

    def _detail(self):
        return {"steps": self.steps, "max_steps": self.max_steps, "success": self.success, "timeout": self.timeout}

    def _points(self, name):
        """물체 메시의 꼭짓점 (환경 좌표, m)."""
        pts = []
        for prim in Usd.PrimRange(self.prims[name]):
            if prim.IsA(UsdGeom.Mesh):
                local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                if local.size == 0:
                    continue
                m = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
                pts.append(np.c_[local, np.ones(len(local))] @ m)  # USD는 행 벡터 규약
        if not pts:
            return None
        o = self.env.scene.env_origins[0].cpu().numpy()
        return np.vstack(pts)[:, :3] - o

    def _live_points(self, name, d):
        if name not in self.local_pts:
            return None
        R = quat_to_mat([float(v) for v in d["quat"]])
        return self.local_pts[name] @ R.T + np.asarray(d["pos"], dtype=float)

    def _grasp_hint(self, P):
        """메시로 계산한 잡기 단서: 수평 주축, 가운데 단면의 중심·폭, 윗면 높이 (08-4, GT 기하 정보)."""
        if P is None or len(P) < 10:
            return None
        xy = P[:, :2]
        c = xy.mean(0)
        w, v = np.linalg.eigh(np.cov((xy - c).T))
        axis = v[:, np.argmax(w)]
        t = (xy - c) @ axis
        mid = np.abs(t - np.median(t)) < 0.015  # 주축 방향 가운데 3cm 단면
        if mid.sum() < 3:
            mid = np.ones(len(P), bool)
        across = np.array([-axis[1], axis[0]])
        cs = xy[mid].mean(0)
        width = float(np.ptp((xy[mid] - cs) @ across))
        yaw = math.degrees(math.atan2(axis[1], axis[0]))
        yaw = (yaw + 90) % 180 - 90
        return {"grasp_center_m": [round(float(cs[0]), 4), round(float(cs[1]), 4)],
                "long_axis_yaw_deg": round(yaw, 1), "length_m": round(float(np.ptp(t)), 4),
                "width_at_center_m": round(width, 4), "top_z_at_center_m": round(float(P[mid, 2].max()), 4),
                "bottom_z_m": round(float(P[:, 2].min()), 4)}

    # ---------------------------------------------------------------- RobotBackend
    def get_state(self) -> RobotState:
        g = self._gt()
        p, q = self._eef()
        tcp = [p[0], p[1], p[2] - TCP_OFFSET_M]
        objects, yaws, sizes = {}, {}, {}
        for n, d in g["objects"].items():
            P = self._live_points(n, d)
            if P is not None:
                lo, hi = P.min(0).tolist(), P.max(0).tolist()
                objects[n] = [round((a + b) / 2, 4) for a, b in zip(lo, hi)]  # 경계 상자 중심
                if self.context in ("full", "bbox"):
                    sizes[n] = {"min_m": [round(v, 4) for v in lo], "max_m": [round(v, 4) for v in hi]}
                hint = self._grasp_hint(P) if self.context == "full" else None
                if hint:
                    sizes[n]["grasp_hint"] = hint
            else:
                objects[n] = [round(float(v), 4) for v in d["pos"]]
            yaws[n] = round(yaw_of([float(v) for v in d["quat"]]), 1)
        closed = self._closedness()
        holding = 0.05 < closed < 0.95  # 닫으라고 했는데 끝까지 닫히지 않았다 = 손가락 사이에 무언가 있다
        tcp_yaw = yaw_of(qmul(q, [self.q_down[0], -self.q_down[1], -self.q_down[2], -self.q_down[3]]))
        q_joints = as_torch(self.env.scene["robot"].data.joint_pos)[0, :7].cpu().tolist()
        return RobotState(tcp_position_m=[round(v, 4) for v in tcp], tcp_yaw_deg=round(tcp_yaw, 1),
                          gripper_width_m=round(0.085 * (1 - min(max(closed, 0.0), 1.0)), 4), holding=holding,
                          joint_positions_rad=[round(v, 4) for v in q_joints], objects=objects,
                          sim_time_s=round(self.steps / self.hz, 3), objects_yaw_deg=yaws,
                          objects_bbox_m=sizes)

    def move_to(self, x, y, z, yaw_deg) -> ActionResult:
        if self.done:
            return self._ended("move_to")
        start = np.array(self.target)
        goal = np.array([x, y, z], dtype=float)
        n = max(1, int(math.ceil(np.linalg.norm(goal - start) / MAX_STEP_M)))
        yaw0 = self.yaw
        for k in range(1, n + 1):
            a = k / n
            self._step(start + (goal - start) * a, yaw0 + (yaw_deg - yaw0) * a, self.gripper)
            if self.done:
                break
        self.target, self.yaw = goal.tolist(), float(yaw_deg)
        for _ in range(SETTLE_STEPS):
            if self.done:
                break
            p, _ = self._eef()
            if np.linalg.norm(np.array([p[0], p[1], p[2] - TCP_OFFSET_M]) - goal) < ARRIVE_TOL_M:
                break
            self._step(goal, yaw_deg, self.gripper)
        if self.done:
            return self._ended("move_to")
        p, _ = self._eef()
        err = float(np.linalg.norm(np.array([p[0], p[1], p[2] - TCP_OFFSET_M]) - goal))
        ok = err < 0.01
        msg = "도착" if ok else f"목표에서 {err * 100:.1f}cm 떨어진 곳에서 멈췄습니다 (무언가에 막혔거나 닿지 않는 자세)"
        return ActionResult(ok=ok, action="move_to", message=msg, state=self.get_state(), detail={**self._detail(), "error_m": round(err, 4)})

    def _gripper(self, value, action):
        if self.done:
            return self._ended(action)
        self.gripper = value
        prev = None
        for k in range(GRIPPER_MAX_STEPS):  # 손가락이 멈출 때까지 (최소 GRIPPER_STEPS)
            self._step(self.target, self.yaw, value)
            if self.done:
                return self._ended(action)
            c = self._closedness()
            moving = prev is None or abs(c - prev) >= 0.002
            if k >= GRIPPER_STEPS and not moving and (value == 0.0 or c > 0.05):  # 닫을 때는 움직이기 시작한 뒤 멈춰야 한다
                break
            prev = c
        s = self.get_state()
        if action == "grasp":
            ok = s.holding
            msg = "물체를 잡았습니다" if ok else "그리퍼를 닫았지만 손가락 사이에 잡힌 물체가 없습니다"
        else:
            ok, msg = True, "그리퍼를 열었습니다"
        return ActionResult(ok=ok, action=action, message=msg, state=s, detail=self._detail())

    def grasp(self) -> ActionResult:
        return self._gripper(1.0, "grasp")

    def release(self) -> ActionResult:
        return self._gripper(0.0, "release")

    def move_joints(self, q) -> ActionResult:
        return ActionResult(ok=False, action="move_joints", message="이 서버는 move_joints를 지원하지 않습니다")

    def home(self) -> ActionResult:
        return ActionResult(ok=True, action="home", message="(RoboLab: 에피소드 중 home 없음)", state=self.get_state(),
                            detail=self._detail())

    def reset(self, seed=0) -> ActionResult:
        # 같은 프로세스에서 두 번째 env.reset() 뒤에는 엔드이펙터 값이 이전 에피소드에 머물러 로봇이 움직이지 않았다(08-4 실측).
        # 그래서 에피소드마다 서버를 새로 띄운다. 이미 진행한 에피소드가 있으면 거절한다
        if self.steps > 0:
            return ActionResult(ok=False, action="reset", message="에피소드마다 서버를 다시 시작하세요 (--task, --seed)",
                                detail=self._detail())
        return ActionResult(ok=True, action="reset", message=self.instruction, state=self.get_state(),
                            detail={**self._detail(), "task": self.task, "seed": self.seed, "env": self.env_name,
                                    "instruction": self.instruction, "hz": self.hz})

    def disturb(self, kind="settle", steps=30, **kw) -> ActionResult:
        """실험 제어용(AI 도구 아님): 에이전트가 finish한 뒤 그대로 두고 판정을 기다린다."""
        for _ in range(int(steps)):
            if self.done:
                break
            self._step(self.target, self.yaw, self.gripper)
        return ActionResult(ok=self.success, action="disturb", message=kind, state=self.get_state(), detail=self._detail())


if __name__ == "__main__":
    backend = RoboLabBackend(args.task, args.seed, args.instruction_type, args.context)
    print(f"TASK {args.task} seed={args.seed} instruction={backend.instruction!r} max_steps={backend.max_steps} hz={backend.hz:.1f} context={args.context}",
          flush=True)
    serve(backend, port=args.port)
    if backend.video is not None:
        backend.video.release()
    app.close()
