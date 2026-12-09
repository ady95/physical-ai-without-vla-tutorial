"""03-1. 좌표계·FK·IK·모션 플래닝을 직접 계산하고 Isaac Sim 6.2의 cuMotion과 비교한다.

컨테이너 안에서 실행합니다 (02-1의 준비가 끝났다면):
    ./run.sh kinematics_check.py

A. FK   : robots/kinematics.py(직접 구현) vs cuMotion — 무작위 관절 자세 200개
B. IK   : 직접 구현 DLS(시드 1개 / 시드 8개) vs cuMotion solve_ik — 무작위 자세 200개, 작업 영역 목표 120개
C. 경로 : 같은 두 점을 관절 공간 보간 vs 작업 공간 직선으로 이을 때 손가락 끝 경로
D. 장애물: 두 점 사이에 벽을 세우고 직선 경로 vs cuMotion 모션 플래너 경로 (계산 + Isaac Sim 실행)
출력: /work/out/kinematics_check.json, /work/out/path_straight.png, /work/out/path_planned.png
"""
import json
import math
import os
import time

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import numpy as np
from PIL import Image

import cumotion
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import TrajectoryGenerator, load_cumotion_supported_robot
from isaacsim.robot_motion.cumotion.impl.utils import isaac_sim_to_cumotion_pose
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path

from robots import franka
from robots import kinematics as K

OUT = "/work/out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
cfg = load_cumotion_supported_robot("franka")
kin = cfg.kinematics
READY = np.array(franka.READY_JOINTS[:7])
result = {}


def cu_pose_matrix(q, frame="panda_hand"):
    p = kin.pose(np.asarray(q, float), frame)
    T = np.eye(4)
    T[:3, :3] = np.asarray(p.rotation.matrix())
    T[:3, 3] = np.asarray(p.translation)
    return T


def to_cu_pose(T):
    R = T[:3, :3]
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return isaac_sim_to_cumotion_pose(position_world_to_target=T[:3, 3], orientation_world_to_target=np.array([w, x, y, z]))


def rot_err_deg(A, B):
    return math.degrees(np.linalg.norm(K.rotation_error(A[:3, :3], B[:3, :3])))


def pose_err(T_goal, q, frame="hand"):
    T = K.fk(q, frame)
    return float(np.linalg.norm(T[:3, 3] - T_goal[:3, 3])), rot_err_deg(T_goal, T)


# A. FK ----------------------------------------------------------------------
qs = rng.uniform(K.Q_MIN, K.Q_MAX, size=(200, 7))
fk_pos, fk_rot = [], []
for q in qs:
    mine, theirs = K.fk(q, "hand"), cu_pose_matrix(q)
    fk_pos.append(np.linalg.norm(mine[:3, 3] - theirs[:3, 3]))
    fk_rot.append(rot_err_deg(mine, theirs))
tcp_cu = cu_pose_matrix(READY, "panda_leftfingertip")
result["A_fk"] = {"n": 200, "max_pos_err_m": float(max(fk_pos)), "max_rot_err_deg": float(max(fk_rot)),
                  "ready_hand_m": K.fk(READY, "hand")[:3, 3].round(5).tolist(),
                  "ready_tcp_m": K.fk(READY)[:3, 3].round(5).tolist()}
print("A", result["A_fk"], flush=True)


# B. IK ----------------------------------------------------------------------
def my_ik_multi(T, seeds):
    t0, total = time.perf_counter(), 0
    for s in seeds:
        q, ok, n = K.ik(T, s, frame="hand")
        total += n
        if ok:
            return q, True, time.perf_counter() - t0
    return q, False, time.perf_counter() - t0


def cu_ik(T, seed=None):
    c = cumotion.IkConfig()
    if seed is not None:
        c.cspace_seeds = [np.asarray(seed, float)]
    t0 = time.perf_counter()
    r = cumotion.solve_ik(kin, to_cu_pose(T), "panda_hand", c)
    dt = time.perf_counter() - t0
    q = np.asarray(r.cspace_position, float)
    return q, bool(r.success), dt


def bench(targets, name, q_true=None):
    rows = {"mine_1seed": [], "mine_8seeds": [], "cumotion": []}
    seeds8 = [READY] + list(rng.uniform(K.Q_MIN, K.Q_MAX, size=(7, 7)))
    for i, T in enumerate(targets):
        for key, fn in (("mine_1seed", lambda: my_ik_multi(T, [READY])),
                        ("mine_8seeds", lambda: my_ik_multi(T, seeds8)),
                        ("cumotion", lambda: cu_ik(T))):
            q, ok, dt = fn()
            pe, re = pose_err(T, q)
            ok = ok and pe < 1e-3 and re < 1.0  # 성공 기준을 셋 모두 같게: 1mm, 1도 (직접 구현한 FK로 다시 확인)
            diff = None if q_true is None else float(np.max(np.abs(q - q_true[i])))
            rows[key].append({"ok": ok, "time_s": dt, "pos_err": pe, "rot_err": re, "max_joint_diff": diff})
    summary = {}
    for key, r in rows.items():
        oks = [x for x in r if x["ok"]]
        summary[key] = {
            "success": f"{len(oks)}/{len(r)}",
            "median_time_ms": round(1000 * float(np.median([x["time_s"] for x in r])), 2),
            "max_pos_err_mm_ok": round(1000 * max([x["pos_err"] for x in oks], default=0), 3),
            "different_solution_ratio": None if q_true is None else
            round(sum(1 for x in oks if x["max_joint_diff"] > 0.1) / max(1, len(oks)), 2),
        }
    print("B", name, summary, flush=True)
    return summary


qs_ik = rng.uniform(K.Q_MIN, K.Q_MAX, size=(200, 7))
result["B_ik_random"] = bench([K.fk(q, "hand") for q in qs_ik], "random", q_true=qs_ik)
work_targets = []
for x in (0.30, 0.45, 0.60, 0.70):
    for y in (-0.40, -0.20, 0.0, 0.20, 0.40):
        for z in (0.05, 0.20, 0.40):
            for yaw in (0.0, 45.0):
                T = K.down_pose(x, y, z, yaw)
                T[:3, 3] -= T[:3, 2] * franka.TCP_OFFSET_M  # TCP 목표 → 손(hand) 목표
                work_targets.append(T)
result["B_ik_workspace"] = bench(work_targets, "workspace")


# C. 관절 공간 보간 vs 작업 공간 직선 ------------------------------------------------
A_TCP, B_TCP = (0.45, -0.30, 0.15), (0.55, 0.20, 0.15)  # 빨간 블록 위 → 트레이 위
TA, TB = K.down_pose(*A_TCP), K.down_pose(*B_TCP)
qA, okA, _ = K.ik(TA, READY)
qB, okB, _ = K.ik(TB, qA)
N = 100


def path_stats(path_q):
    tcp = np.array([K.fk(q)[:3, 3] for q in path_q])
    a, b = np.array(A_TCP), np.array(B_TCP)
    u = (b - a) / np.linalg.norm(b - a)
    dev = [np.linalg.norm((p - a) - np.dot(p - a, u) * u) for p in tcp]
    rot = [rot_err_deg(TA, K.fk(q)) for q in path_q]
    length = float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1)))
    jump = float(np.max(np.abs(np.diff(np.array(path_q), axis=0))))
    return {"max_deviation_m": round(float(max(dev)), 4), "min_z_m": round(float(tcp[:, 2].min()), 4),
            "max_z_m": round(float(tcp[:, 2].max()), 4), "max_tilt_deg": round(float(max(rot)), 1),
            "tcp_path_length_m": round(length, 4), "max_joint_step_rad": round(jump, 4)}


joint_path = [qA + (qB - qA) * s for s in np.linspace(0, 1, N)]
task_path, q = [], qA
for s in np.linspace(0, 1, N):
    T = K.down_pose(*(np.array(A_TCP) + (np.array(B_TCP) - np.array(A_TCP)) * s))
    q, _, _ = K.ik(T, q)
    task_path.append(q)
result["C_paths"] = {"straight_distance_m": round(float(np.linalg.norm(np.subtract(B_TCP, A_TCP))), 4),
                     "joint_interpolation": path_stats(joint_path), "task_space_line": path_stats(task_path),
                     "qA": qA.round(4).tolist(), "qB": qB.round(4).tolist()}
print("C", result["C_paths"], flush=True)


# D. 장애물과 모션 플래닝 ---------------------------------------------------------
WALL_CENTER, WALL_SIZE = np.array([0.50, -0.05, 0.10]), np.array([0.30, 0.04, 0.20])  # 높이 20cm 벽, 경로(15cm)를 가로막음
PAD = 0.03  # 플래너에는 벽을 사방 3cm 부풀려 알려 준다 (안전 여유)


def make_world(size):
    world = cumotion.create_world()
    box = cumotion.create_obstacle(cumotion.Obstacle.Type.CUBOID)
    box.set_attribute(cumotion.Obstacle.Attribute.SIDE_LENGTHS, np.asarray(size, float))
    world.add_obstacle(box, isaac_sim_to_cumotion_pose(position_world_to_target=WALL_CENTER,
                                                       orientation_world_to_target=np.array([1.0, 0, 0, 0])))
    view = world.add_world_view()
    if hasattr(view, "update"):
        view.update()
    return world, view


world_real, view_real = make_world(WALL_SIZE)  # 충돌 검사는 실제 크기로
world_pad, view_pad = make_world(WALL_SIZE + 2 * PAD)  # 계획은 부풀린 크기로
inspector = cumotion.create_robot_world_inspector(cfg.robot_description, view_real)


def collisions(path_q):
    hits = [bool(inspector.in_collision_with_obstacle(np.asarray(q, float))) for q in path_q]
    dmin = min(float(inspector.min_distance_to_obstacle(np.asarray(q, float))) for q in path_q)
    return {"colliding_waypoints": f"{sum(hits)}/{len(hits)}", "min_distance_m": round(dmin, 4)}


planner = cumotion.create_motion_planner(cumotion.create_default_motion_planner_config(cfg.robot_description, "panda_hand", view_pad))
hand_B = TB.copy()
hand_B[:3, 3] -= hand_B[:3, 2] * franka.TCP_OFFSET_M
t0 = time.perf_counter()
plan = planner.plan_to_pose_target(qA, to_cu_pose(hand_B))
plan_s = time.perf_counter() - t0
print("plan result fields:", [n for n in dir(plan) if not n.startswith("_")], flush=True)
found = bool(getattr(plan, "path_found", False))
plan_path = [np.asarray(p, float) for p in getattr(plan, "path", [])] if found else []
dense = []  # 플래너 경유점 사이를 관절 공간에서 촘촘히 나눠 충돌을 다시 확인
for a, b in zip(plan_path[:-1], plan_path[1:]):
    dense += [a + (b - a) * s for s in np.linspace(0, 1, 20, endpoint=False)]
dense += plan_path[-1:]
result["D_obstacle"] = {
    "wall_center_m": WALL_CENTER.tolist(), "wall_size_m": WALL_SIZE.tolist(), "planner_padding_m": PAD,
    "joint_interpolation": collisions(joint_path), "task_space_line": collisions(task_path),
    "planner": {"found": found, "plan_s": round(plan_s, 3), "waypoints": len(plan_path),
                **(collisions(dense) if dense else {}),
                **({"path": path_stats(dense)} if dense else {})},
}
print("D", result["D_obstacle"], flush=True)


# D'. Isaac Sim에서 실행: 벽을 실제로 세우고 두 경로를 따라가 본다 ---------------------
# 주의: 저자 환경(Isaac Sim 6.2.0)에서는 정적 충돌체(강체가 아닌 Cube)로 만든 벽을 로봇 팔이 그대로 통과했다.
# 그래서 벽을 동적 강체로 세우고, 경로를 실행한 뒤 벽이 얼마나 밀렸는지로 충돌을 판단한다.
stage_utils.create_new_stage()
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(usd_path=get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",
                                   path="/World/franka", variants=[("Gripper", "AlternateFinger"), ("Mesh", "Performance")])
GroundPlane("/World/GroundPlane")
DomeLight("/World/DomeLight").set_intensities(1000)
Cube(paths="/World/wall", positions=WALL_CENTER, sizes=1.0, scales=WALL_SIZE, colors=[0.9, 0.5, 0.1])
RigidPrim(paths="/World/wall")  # 동적 강체: 팔에 닿으면 밀리거나 넘어진다
GeomPrim(paths="/World/wall", apply_collision_apis=True)
for name, p, c in (("start_marker", A_TCP, [0.8, 0.1, 0.1]), ("goal_marker", B_TCP, [0.1, 0.1, 0.8])):
    Cube(paths=f"/World/{name}", positions=[p[0], p[1], 0.005], sizes=1.0, scales=[0.05, 0.05, 0.01], colors=c)
eye, target = np.array([1.25, 0.95, 0.85]), np.array([0.48, -0.05, 0.15])
f = (target - eye) / np.linalg.norm(target - eye)
r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
u = np.cross(r, f)
m = np.stack([r, u, -f], axis=1)
w = math.sqrt(1 + m[0, 0] + m[1, 1] + m[2, 2]) / 2
quat = np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
cam = RtxCamera("/World/cam", tick_rate=30.0, translations=eye, orientations=quat)
cam.camera.set_focal_lengths(1.8)
cam.camera.enforce_square_pixels(resolutions=[[720, 1280]])
sensor = CameraSensor(cam, resolution=(720, 1280), annotators=["rgb"])

arm = Articulation("/World/franka")
start = np.concatenate([qA, [0.04, 0.04]])
arm.set_default_state(dof_positions=[start.tolist()])
SimulationManager.set_physics_dt(1 / 60)
app_utils.play()
simulation_app.update()
hand = GeomPrim(paths=arm.link_paths[0][list(arm.link_names).index("panda_hand")])
gen = TrajectoryGenerator(cumotion_robot=cfg, robot_joint_space=list(arm.dof_names))


def step(n=1):
    for _ in range(n):
        SimulationManager.step()
        RenderingManager.render()
        simulation_app.update()


def tcp_now():
    p, qw = (np.asarray(v.numpy())[0] for v in hand.get_world_poses())
    w_, x_, y_, z_ = qw
    zaxis = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])
    return p + zaxis * franka.TCP_OFFSET_M


wall = RigidPrim(paths="/World/wall")


def run(waypoints, png):
    arm.reset_to_default_state()
    arm.set_dof_position_targets([start.tolist()])
    wall.set_world_poses(positions=[WALL_CENTER.tolist()], orientations=[[1.0, 0.0, 0.0, 0.0]])
    wall.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
    step(30)
    tilt_before = math.degrees(2 * math.acos(min(1.0, abs(float(np.asarray(wall.get_world_poses()[1].numpy())[0][0])))))
    traj = gen.generate_trajectory_from_cspace_waypoints(np.stack(waypoints))
    t, min_z, snap = 0.0, 9.0, None
    while t <= traj.duration:
        s = traj.get_target_state(t)
        arm.set_dof_position_targets(s.joints.positions, dof_indices=s.joints.position_indices)
        step()
        t += 1 / 60
        if snap is None and t >= traj.duration * 0.5:
            data, _ = sensor.get_data("rgb")
            if data is not None:
                snap = np.asarray(data.numpy() if hasattr(data, "numpy") else data)[..., :3].astype(np.uint8)
    step(60)
    if snap is not None:
        Image.fromarray(snap).save(os.path.join(OUT, png))
    err = float(np.linalg.norm(tcp_now() - np.array(B_TCP)))
    wp, wq = (np.asarray(v.numpy())[0] for v in wall.get_world_poses())
    tilt = math.degrees(2 * math.acos(min(1.0, abs(float(wq[0])))))
    return {"trajectory_s": round(traj.duration, 3), "final_error_to_goal_m": round(err, 4),
            "wall_tilt_before_deg": round(tilt_before, 1),
            "wall_moved_m": round(float(np.linalg.norm(wp - WALL_CENTER)), 4), "wall_tilt_deg": round(tilt, 1)}


straight_wp = task_path[::10] + [task_path[-1]]
result["D_isaac"] = {"straight_line": run(straight_wp, "path_straight.png")}
if dense:
    result["D_isaac"]["planned"] = run(plan_path, "path_planned.png")
print("D_isaac", result["D_isaac"], flush=True)

with open(os.path.join(OUT, "kinematics_check.json"), "w", encoding="utf-8") as fp:
    json.dump(result, fp, ensure_ascii=False, indent=2)
for fn in os.listdir(OUT):
    os.chmod(os.path.join(OUT, fn), 0o644)
print("RESULT_JSON " + json.dumps(result, ensure_ascii=False))
simulation_app.close()
