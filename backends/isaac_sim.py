"""Isaac Sim 백엔드 (책 02-4). Isaac Sim 6.2 컨테이너의 파이썬 안에서만 동작한다.

- 장면: 02-2와 같은 작업 공간 (Franka + 블록 3개 + 트레이)
- 이동: cuMotion TrajectoryGenerator로 손을 목표까지 직선 경로로 옮기는 관절 궤적을 만들고,
        물리 스텝마다 관절 목표로 넣어 따라가게 한다 (순간 이동이 아니라 관절 드라이브가 움직인다)
- 좌표: API는 손가락 끝 중앙(TCP)을 받는다. cuMotion에는 손(panda_hand) 목표로 바꿔 넘긴다.
"""
import math
import time

import numpy as np

import cumotion
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, Cylinder, DomeLight, GroundPlane, Sphere
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.robot_motion.cumotion import TrajectoryGenerator, load_cumotion_supported_robot
from isaacsim.robot_motion.cumotion.impl.utils import isaac_sim_to_cumotion_pose
from isaacsim.storage.native import get_assets_root_path

from harness.observation import encode as encode_observation
from harness.observation import look_at
from robots import franka
from robots.interface import ActionResult, RobotState

from .scene_spec import (BALL_ANGULAR_DAMPING, BLOCKS, COLORS, CUBE_SIZE, OBJECT_MASS_KG, SCENES, TRAY, fold_yaw_shape,
                         scene_layout)

ROBOT_PATH = "/World/franka"
FRANKA_USD = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
DT = 1.0 / 60.0
SETTLE_STEPS = 30  # 궤적이 끝난 뒤 0.5초 기다렸다가 위치를 잰다
GRIPPER_STEPS = 60  # 그리퍼 열고 닫는 데 1초
ARRIVE_TOL_M = 0.01  # 손가락 끝이 목표에서 1cm 안이면 도착
JOINT_TOL_RAD = 0.02  # move_joints: 관절이 목표에서 이 안이면 도착
OBS_CAM = {"eye": [1.40, 0.0, 0.90], "target": [0.50, -0.05, 0.0], "res": (480, 640), "focal_cm": 1.8}  # 02-2 장면 카메라
OBS_RENDER_STEPS = 10  # 관찰 직전에 렌더링하며 진행할 스텝 수
PARK_XY = (8.0, 8.0)  # 10장: 지금 장면에 없는 물체를 치워 두는 곳 (작업 공간 밖)


def to_np(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def quat_to_matrix(wxyz):
    w, x, y, z = wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def down_quat(yaw_deg):
    """그리퍼가 바닥을 향하고(x축 180도) z축으로 yaw만큼 돈 자세 (wxyz)."""
    h = math.radians(yaw_deg) / 2
    return np.array([0.0, math.cos(h), math.sin(h), 0.0])


class IsaacSimBackend:
    name = "isaac_sim"

    def __init__(self, simulation_app, render=False, on_step=None):
        self.app = simulation_app
        self.render = render
        self.on_step = on_step  # 스텝마다 부르는 함수 (영상 녹화)
        self.steps = 0
        self._obs = None  # 관찰 카메라 (처음 observe할 때 만든다)
        self.obstacles = {}  # 06장: 지금 놓인 고정 장애물 {이름: {"center_m", "size_m"}}
        self._obstacle_prims = {}  # 한 번 만든 장애물 prim은 지우지 않고 치울 때 멀리 옮긴다
        self.scene = "default"  # 10장: 지금 장면 (reset(scene=...)으로 바꾼다)
        self.info = {n: {"shape": "cube", "size_m": [CUBE_SIZE] * 3} for n in BLOCKS}  # 물체마다 모양과 크기
        self.active = list(BLOCKS)  # 지금 장면에 놓인 물체
        self._build_scene()
        self.cfg = load_cumotion_supported_robot("franka")
        self.kin = self.cfg.kinematics
        self.gen = TrajectoryGenerator(cumotion_robot=self.cfg, robot_joint_space=list(self.arm.dof_names))

    # ------------------------------------------------------------ 장면
    def _build_scene(self):
        stage_utils.create_new_stage()
        stage_utils.set_stage_units(meters_per_unit=1.0)
        stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + FRANKA_USD, path=ROBOT_PATH,
            variants=[("Gripper", "AlternateFinger"), ("Mesh", "Performance")])
        GroundPlane("/World/GroundPlane")
        DomeLight("/World/DomeLight").set_intensities(1000)
        for name, (pos, color) in BLOCKS.items():
            path = f"/World/{name}"
            Cube(paths=path, positions=pos, sizes=CUBE_SIZE, colors=color)
            RigidPrim(paths=path)
            GeomPrim(paths=path, apply_collision_apis=True)
        tray = f"/World/{TRAY['name']}"
        Cube(paths=tray, positions=TRAY["position"], sizes=1.0, scales=TRAY["size"], colors=TRAY["color"])
        GeomPrim(paths=tray, apply_collision_apis=True)
        self.blocks = {name: GeomPrim(paths=f"/World/{name}") for name in BLOCKS}
        self.bodies = {name: RigidPrim(paths=f"/World/{name}") for name in BLOCKS}
        self.trays = {TRAY["name"]: GeomPrim(paths=tray)}
        self._build_scene_objects()

        self.arm = Articulation(ROBOT_PATH)
        self.arm.set_default_state(dof_positions=[franka.READY_JOINTS])
        SimulationManager.set_physics_dt(DT)
        app_utils.play()
        self.app.update()
        self.arm.reset_to_default_state()
        self.arm.set_dof_position_targets([franka.READY_JOINTS])  # 관절 드라이브 목표도 준비 자세로
        names = list(self.arm.link_names)
        self.hand = GeomPrim(paths=self.arm.link_paths[0][names.index("panda_hand")])
        self.step(60)  # 블록 안착

    def _build_scene_objects(self):
        """10장 장면의 물체와 트레이를 모두 만들어 작업 공간 밖에 치워 둔다."""
        k = 0
        for scene in SCENES.values():
            for name, info in scene["objects"].items():
                if name in self.blocks:
                    continue
                path, (dx, dy, dz) = f"/World/{name}", info["size_m"]
                pos, color = [PARK_XY[0] + 0.3 * k, PARK_XY[1], dz / 2], COLORS[info["color"]]
                k += 1
                if info["shape"] == "cube":
                    Cube(paths=path, positions=pos, sizes=dx, colors=color)
                elif info["shape"] == "box":
                    Cube(paths=path, positions=pos, sizes=1.0, scales=[dx, dy, dz], colors=color)
                elif info["shape"] == "cylinder":
                    Cylinder(paths=path, positions=pos, radii=dx / 2, heights=dz, axes="Z", colors=color)
                else:
                    Sphere(paths=path, positions=pos, radii=dx / 2, colors=color)
                body = RigidPrim(paths=path)
                if info["shape"] == "sphere":  # 구름 저항 대신 회전 감쇠
                    from pxr import PhysxSchema
                    prim = stage_utils.get_current_stage().GetPrimAtPath(path)
                    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateAngularDampingAttr(BALL_ANGULAR_DAMPING)
                body.set_masses([OBJECT_MASS_KG])
                GeomPrim(paths=path, apply_collision_apis=True)
                self.blocks[name], self.bodies[name] = GeomPrim(paths=path), body
                self.info[name] = {"shape": info["shape"], "size_m": list(info["size_m"]), "color": info["color"]}
            for name, t in scene["trays"].items():
                if name in self.trays:
                    continue
                path = f"/World/{name}"
                Cube(paths=path, positions=[PARK_XY[0], PARK_XY[1] + 1.0 + 0.5 * len(self.trays), -0.5], sizes=1.0,
                     scales=t["size"], colors=COLORS[t["color"]])
                GeomPrim(paths=path, apply_collision_apis=True)
                self.trays[name] = GeomPrim(paths=path)

    def _scene_trays(self, scene):
        return {TRAY["name"]: TRAY} if scene == "default" else SCENES[scene]["trays"]

    def step(self, n=1):
        for _ in range(n):
            SimulationManager.step()
            if self.render:
                RenderingManager.render()
            self.app.update()
            self.steps += 1
            if self.on_step:
                self.on_step(self)

    # ------------------------------------------------------------ 상태
    def joints(self):
        return to_np(self.arm.get_dof_positions()).reshape(-1).astype(float)

    def tcp_pose(self):
        pos, quat = (to_np(v)[0] for v in self.hand.get_world_poses())
        rot = quat_to_matrix(quat)
        tcp = pos + rot[:, 2] * franka.TCP_OFFSET_M  # 손 z축 방향으로 손가락 끝까지
        yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        return tcp, yaw

    def gripper_width(self):
        q = self.joints()
        return float(q[7] + q[8])

    def get_state(self) -> RobotState:
        tcp, yaw = self.tcp_pose()
        width = self.gripper_width()
        objects, yaws, info = {}, {}, {}
        for n in self.active:
            pos, (w, x, y, z) = (to_np(v)[0] for v in self.blocks[n].get_world_poses())
            objects[n] = [round(float(v), 4) for v in pos]
            yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            yaws[n] = round(fold_yaw_shape(self.info[n]["shape"], yaw), 1)
            if self.scene != "default":  # 10장: 모양·크기·색과 기울기(물체 z축이 수직에서 벗어난 각도)
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
                info[n] = dict(self.info[n]) if self.info[n]["shape"] == "sphere" else {**self.info[n], "tilt_deg": round(tilt, 1)}
        return RobotState(
            tcp_position_m=[round(float(v), 4) for v in tcp], tcp_yaw_deg=round(yaw, 1),
            gripper_width_m=round(width, 4),
            holding=franka.GRASP_MIN_WIDTH_M < width < franka.GRIPPER_MAX_WIDTH_M - 0.005,
            joint_positions_rad=[round(float(v), 4) for v in self.joints()],
            objects=objects, sim_time_s=round(self.steps * DT, 3), objects_yaw_deg=yaws,
            obstacles={n: dict(o) for n, o in self.obstacles.items()}, objects_info=info)

    def _result(self, ok, action, message, **detail):
        return ActionResult(ok=ok, action=action, message=message, state=self.get_state(), detail=detail)

    # ------------------------------------------------------------ 행동
    def _follow(self, traj):
        t = 0.0
        while t <= traj.duration:
            s = traj.get_target_state(t)
            self.arm.set_dof_position_targets(s.joints.positions, dof_indices=s.joints.position_indices)
            self.step()
            t += DT
        self.step(SETTLE_STEPS)

    def _traj_end_q(self, traj):
        s = traj.get_target_state(traj.duration)
        q = self.joints()[:7].copy()
        idx = to_np(s.joints.position_indices).reshape(-1).astype(int)
        pos = to_np(s.joints.positions).reshape(-1)
        for i, v in zip(idx, pos):
            if i < 7:
                q[i] = v
        return q

    def _plan_end_error(self, traj, hand_target):
        """궤적의 마지막 관절 목표를 FK로 계산해, 계획 자체가 목표에 닿는지 잰다 (03-2 진단용)."""
        q = self._traj_end_q(traj)
        return float(np.linalg.norm(np.asarray(self.kin.pose(q, "panda_hand").translation) - hand_target))

    def move_to(self, x, y, z, yaw_deg):
        t0 = time.perf_counter()
        target_tcp = np.array([x, y, z])
        quat = down_quat(yaw_deg)
        hand_target = target_tcp - quat_to_matrix(quat)[:, 2] * franka.TCP_OFFSET_M  # 손가락 끝 → 손 원점
        q = self.joints()[:7]
        spec = cumotion.create_composite_path_spec(q)
        line = cumotion.create_task_space_path_spec(self.kin.pose(q, "panda_hand"))
        line.add_linear_path(isaac_sim_to_cumotion_pose(position_world_to_target=hand_target,
                                                        orientation_world_to_target=quat))
        spec.add_task_space_path_spec(line, cumotion.CompositePathSpec.TransitionMode.FREE)
        traj = self.gen.generate_trajectory_from_path_specification(spec, tool_frame_name="panda_hand")
        plan_s = time.perf_counter() - t0
        if traj is None:
            return self._result(False, "move_to", "경로를 만들지 못했습니다. 팔이 닿지 않는 자세일 수 있습니다",
                                plan_s=round(plan_s, 4))
        try:
            plan_end_err = self._plan_end_error(traj, hand_target)
        except Exception:  # 진단값이므로 실패해도 이동은 계속한다
            plan_end_err = float("nan")
        self._follow(traj)
        err = float(np.linalg.norm(self.tcp_pose()[0] - target_tcp))
        # 진단값 (03-2): 계획 끝점의 오차와, 도착 실패 시 관절별로 목표에 못 미친 양
        track = None if err < ARRIVE_TOL_M else np.round(self._traj_end_q(traj) - self.joints()[:7], 3).tolist()
        detail = {"plan_s": round(plan_s, 4), "trajectory_s": round(traj.duration, 3),
                  "plan_end_error_m": round(plan_end_err, 4), "joint_track_error_rad": track}
        ok = err < ARRIVE_TOL_M
        msg = "도착" if ok else f"목표에서 {err * 100:.1f}cm 떨어진 곳에서 멈췄습니다"
        return self._result(ok, "move_to", msg, position_error_m=round(err, 4), **detail)

    def _set_fingers(self, each_m):
        self.arm.set_dof_position_targets([[each_m, each_m]], dof_indices=[7, 8])  # 손가락 두 관절만
        self.step(GRIPPER_STEPS)

    def grasp(self):
        self._set_fingers(0.0)
        width = self.gripper_width()
        if width < franka.GRASP_MIN_WIDTH_M:
            return self._result(False, "grasp", "손가락 사이에 잡힌 물체가 없습니다", width_m=round(width, 4))
        return self._result(True, "grasp", f"물체를 잡았습니다 (손가락 간격 {width * 100:.1f}cm)", width_m=round(width, 4))

    def release(self):
        self._set_fingers(franka.GRIPPER_MAX_WIDTH_M / 2)
        return self._result(True, "release", "그리퍼를 열었습니다", width_m=round(self.gripper_width(), 4))

    def reset(self, seed=0, scene="default"):
        """물체를 seed로 정한 무작위 배치에 놓고 팔을 준비 자세로 되돌린다 (03-2 실험 제어용, AI 도구 아님).
        scene: 10장의 장면 이름 (sort, tower, novel). 장면에 없는 물체와 트레이는 작업 공간 밖으로 치운다."""
        if self.obstacles:  # 06장: 이전 에피소드의 장애물을 치운다
            self.disturb("clear_obstacles")
        layout = scene_layout(scene, seed)
        self.scene, self.active = scene, list(layout)
        for k, name in enumerate(n for n in self.bodies if n not in layout):
            self.bodies[name].set_world_poses(positions=[[PARK_XY[0] + 0.3 * k, PARK_XY[1], self.info[name]["size_m"][2] / 2]],
                                              orientations=[[1.0, 0.0, 0.0, 0.0]])
            self.bodies[name].set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        trays = self._scene_trays(scene)
        for k, (name, prim) in enumerate(self.trays.items()):
            pos = trays[name]["position"] if name in trays else [PARK_XY[0], PARK_XY[1] + 1.0 + 0.5 * k, -0.5]
            prim.set_world_poses(positions=[pos])
        for name, (x, y, yaw) in layout.items():
            h = math.radians(yaw) / 2
            self.bodies[name].set_world_poses(positions=[[x, y, self.info[name]["size_m"][2] / 2]],
                                              orientations=[[math.cos(h), 0.0, 0.0, math.sin(h)]])
            self.bodies[name].set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        self.arm.set_dof_positions([franka.READY_JOINTS])
        self.arm.set_dof_velocities([[0.0] * 9])
        self.arm.set_dof_position_targets([franka.READY_JOINTS])
        self.step(30)
        return self._result(True, "reset", f"seed={seed} scene={scene}")

    def move_joints(self, q):
        """팔 관절 7개를 q [rad]로 (04-2). 관절 공간 궤적이므로 손가락 끝은 직선으로 움직이지 않는다."""
        t0 = time.perf_counter()
        traj = self.gen.generate_trajectory_from_cspace_waypoints(np.stack([self.joints()[:7], np.asarray(q, float)]))
        plan_s = time.perf_counter() - t0
        if traj is None:
            return self._result(False, "move_joints", "관절 궤적을 만들지 못했습니다", plan_s=round(plan_s, 4))
        self._follow(traj)
        err = float(np.max(np.abs(self.joints()[:7] - np.asarray(q))))
        tcp = [round(float(v), 4) for v in self.tcp_pose()[0]]
        ok = err < JOINT_TOL_RAD
        msg = "도착" if ok else f"관절이 목표에서 최대 {err:.3f} rad 떨어진 곳에서 멈췄습니다"
        return self._result(ok, "move_joints", msg, joint_error_rad=round(err, 4), tcp_position_m=tcp,
                            plan_s=round(plan_s, 4), trajectory_s=round(traj.duration, 3))

    def observe(self):
        """고정 카메라의 RGB와 깊이, 카메라 내부·외부 파라미터 (04-3)."""
        if self._obs is None:
            quat, rot = look_at(OBS_CAM["eye"], OBS_CAM["target"])
            cam = RtxCamera("/World/obs_camera", tick_rate=30.0, translations=np.array(OBS_CAM["eye"]), orientations=quat)
            cam.camera.set_focal_lengths(OBS_CAM["focal_cm"])
            cam.camera.set_clipping_ranges(0.01, 100.0)
            cam.camera.enforce_square_pixels(resolutions=[list(OBS_CAM["res"])])
            sensor = CameraSensor(cam, resolution=OBS_CAM["res"], annotators=["rgb", "distance_to_image_plane"])
            h, w = OBS_CAM["res"]
            focal = float(to_np(cam.camera.get_focal_lengths()).reshape(-1)[0])
            h_ap = float(to_np(cam.camera.get_apertures()[0]).reshape(-1)[0])
            fx = focal / h_ap * w
            self._obs = {"sensor": sensor, "rot": rot, "intr": {"fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0}}
        for _ in range(OBS_RENDER_STEPS):  # 렌더링을 켜지 않은 서버에서도 관찰할 때만 그린다
            SimulationManager.step()
            RenderingManager.render()
            self.app.update()
            self.steps += 1
        rgb, _ = self._obs["sensor"].get_data("rgb")
        depth, _ = self._obs["sensor"].get_data("distance_to_image_plane")
        return encode_observation(to_np(rgb)[..., :3].astype(np.uint8), to_np(depth).astype(np.float32).squeeze(),
                                  self._obs["intr"], OBS_CAM["eye"], self._obs["rot"], round(self.steps * DT, 3))

    # ------------------------------------------------------------ 실험 제어 (06장, AI 도구 아님)
    def disturb(self, kind, **kw):
        """작업 도중 장면을 바꾼다. 실패 감지·복구 실험에서 실험자가 부른다.

        move_object(name, x, y[, yaw_deg]) : 블록을 다른 곳으로 옮긴다 (누가 치운 상황)
        drop()                              : 그리퍼를 연다 (들고 가던 물체가 미끄러진 상황)
        add_obstacle(name, center, size)    : 고정 장애물(정적 충돌체 상자)을 놓는다
        clear_obstacles()                   : 장애물을 모두 치운다
        """
        if kind == "move_object":
            name, h = kw["name"], math.radians(float(kw.get("yaw_deg", 0.0))) / 2
            self.bodies[name].set_world_poses(positions=[[float(kw["x"]), float(kw["y"]), self.info[name]["size_m"][2] / 2]],
                                              orientations=[[math.cos(h), 0.0, 0.0, math.sin(h)]])
            self.bodies[name].set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
            self.step(10)
        elif kind == "drop":
            self._set_fingers(franka.GRIPPER_MAX_WIDTH_M / 2)
            self.step(30)  # 떨어진 물체가 멈출 때까지
        elif kind == "add_obstacle":
            name, center, size = kw["name"], [float(v) for v in kw["center"]], [float(v) for v in kw["size"]]
            path = f"/World/obstacle_{name}"
            if name not in self._obstacle_prims:
                Cube(paths=path, positions=center, sizes=1.0, scales=size, colors=[0.55, 0.55, 0.55])
                GeomPrim(paths=path, apply_collision_apis=True)  # 정적 충돌체 (06장 준비에서 팔을 막는 것 확인)
                self._obstacle_prims[name] = GeomPrim(paths=path)
            else:
                self._obstacle_prims[name].set_world_poses(positions=[center])
            self.obstacles[name] = {"center_m": center, "size_m": size}
            self.step(5)
        elif kind == "clear_obstacles":
            for name in list(self.obstacles):
                self._obstacle_prims[name].set_world_poses(positions=[[10.0, 10.0, -5.0]])  # 작업 공간 밖으로
            self.obstacles.clear()
            self.step(5)
        else:
            return self._result(False, "disturb", f"알 수 없는 교란: {kind}")
        return self._result(True, "disturb", kind)

    def home(self):
        self._set_fingers(franka.GRIPPER_MAX_WIDTH_M / 2)
        q = self.joints()[:7]
        traj = self.gen.generate_trajectory_from_cspace_waypoints(np.stack([q, franka.READY_JOINTS[:7]]))
        if traj is None:
            return self._result(False, "home", "준비 자세로 가는 궤적을 만들지 못했습니다")
        self._follow(traj)
        return self._result(True, "home", "준비 자세", trajectory_s=round(traj.duration, 3))
