"""02-2. 이 책의 기본 작업 공간: Franka + 블록 3개 + 목표 트레이 + RGB-D 카메라.

컨테이너 안에서 실행합니다 (책 02-1의 docker run 명령 참고):
    ./python.sh /work/franka_workspace.py

출력 (/work/out)
- workspace_view.png   : 전체 장면 (뷰포트)
- camera_rgb.png       : 장면 카메라 RGB
- camera_depth.png     : 장면 카메라 깊이(가까울수록 밝게)
- scene_state.json     : 로봇·물체·카메라 상태 (04장 이후 AI 모델 입력의 출발점)

영상 녹화 (실습 ID lab02-2): 환경변수 RECORD=1 이면 30fps로 프레임을 저장합니다.
- frames/overview_NNNN.png, frames/scene_NNNN.png, frames/metrics.jsonl
- 영상 합성: 호스트에서 python make_video.py out/frames lab02-2.mp4
"""
import json
import os
import time

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import numpy as np
from PIL import Image
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim
from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path

OUT_DIR = "/work/out"
ROBOT_PATH = "/World/franka"
FRANKA_USD = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
READY_JOINTS = [0.012, -0.5686, 0.0, -2.8102, 0.0, 3.0366, 0.741, 0.04, 0.04]
CUBE_SIZE = 0.05
BLOCKS = {  # 이름: (위치 [m], 색 RGB)
    "red_block": ([0.45, -0.30, CUBE_SIZE / 2], [0.8, 0.1, 0.1]),
    "green_block": ([0.55, -0.30, CUBE_SIZE / 2], [0.1, 0.7, 0.1]),
    "yellow_block": ([0.45, -0.45, CUBE_SIZE / 2], [0.9, 0.8, 0.1]),
}
TRAY = {"name": "blue_tray", "position": [0.55, 0.20, 0.005], "size": [0.20, 0.20, 0.01], "color": [0.1, 0.1, 0.8]}
CAM_PATH = "/World/scene_camera"
CAM_EYE = np.array([1.40, 0.0, 0.90])
CAM_TARGET = np.array([0.50, -0.05, 0.0])
CAM_RES = (480, 640)  # (높이, 너비)
CAM_FOCAL_CM = 1.8  # 18mm 렌즈. 새 Camera API는 cm 단위로 받는다(내부에서 x10 → USD 속성 mm)
RECORD = os.getenv("RECORD") == "1"
OVERVIEW_EYE = np.array([1.15, 0.70, 0.80])  # 녹화용 전체 장면 카메라
OVERVIEW_TARGET = np.array([0.42, -0.12, 0.22])


def look_at_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """USD 카메라(-Z가 시선, +Y가 위)가 eye에서 target을 보도록 하는 쿼터니언(wxyz)."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    rot = np.stack([right, cam_up, -forward], axis=1)  # 열 = 카메라 x, y, z축(월드 좌표)
    w = np.sqrt(max(0.0, 1.0 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2.0
    x = np.copysign(np.sqrt(max(0.0, 1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])) / 2.0, rot[2, 1] - rot[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - rot[0, 0] + rot[1, 1] - rot[2, 2])) / 2.0, rot[0, 2] - rot[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - rot[0, 0] - rot[1, 1] + rot[2, 2])) / 2.0, rot[1, 0] - rot[0, 1])
    return np.array([w, x, y, z]), rot


def to_np(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


rec = {"frame": 0, "physics_step": 0, "phase": "", "sensors": None, "probe": None}


def record_frame():
    """녹화 중이면 2스텝(30fps)마다 두 카메라 영상과 수치를 저장한다."""
    rec["physics_step"] += 1
    if not RECORD or rec["sensors"] is None or rec["physics_step"] % 2:
        return
    frames_dir = os.path.join(OUT_DIR, "frames")
    for tag, sen in rec["sensors"].items():
        data, _ = sen.get_data("rgb")
        if data is None:
            return
        Image.fromarray(to_np(data)[..., :3].astype(np.uint8)).save(os.path.join(frames_dir, f"{tag}_{rec['frame']:04d}.png"))
    line = {"frame": rec["frame"], "sim_time_s": round(rec["physics_step"] / 60.0, 3), "phase": rec["phase"]}
    if rec["probe"]:
        line.update(rec["probe"]())
    with open(os.path.join(frames_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
        print(json.dumps(line, ensure_ascii=False), file=f)
    rec["frame"] += 1


def step(n=1, render=True):
    for _ in range(n):
        SimulationManager.step()
        if render:
            RenderingManager.render()
        simulation_app.update()
        record_frame()


os.makedirs(OUT_DIR, exist_ok=True)
timing = {}

# 1) 장면 구성 -----------------------------------------------------------
t = time.perf_counter()
stage_utils.create_new_stage()
stage_utils.set_stage_units(meters_per_unit=1.0)
root = get_assets_root_path()
stage_utils.add_reference_to_stage(
    usd_path=root + FRANKA_USD,
    path=ROBOT_PATH,
    variants=[("Gripper", "AlternateFinger"), ("Mesh", "Performance")],
)
GroundPlane("/World/GroundPlane")
DomeLight("/World/DomeLight").set_intensities(1000)

for name, (pos, color) in BLOCKS.items():
    path = f"/World/{name}"
    Cube(paths=path, positions=pos, sizes=CUBE_SIZE, colors=color)
    RigidPrim(paths=path)  # 물리 강체: 떨어지고 밀린다
    GeomPrim(paths=path, apply_collision_apis=True)

tray_path = f"/World/{TRAY['name']}"
Cube(paths=tray_path, positions=TRAY["position"], sizes=1.0, scales=TRAY["size"], colors=TRAY["color"])
GeomPrim(paths=tray_path, apply_collision_apis=True)  # 강체가 아니라 고정된 판

quat, cam_rot = look_at_wxyz(CAM_EYE, CAM_TARGET)
cam = RtxCamera(CAM_PATH, tick_rate=30.0, translations=CAM_EYE, orientations=quat)
cam.camera.set_focal_lengths(CAM_FOCAL_CM)
cam.camera.set_clipping_ranges(0.01, 100.0)
cam.camera.enforce_square_pixels(resolutions=[list(CAM_RES)])  # 픽셀을 정사각형으로 (fx = fy)
sensor = CameraSensor(cam, resolution=CAM_RES, annotators=["rgb", "distance_to_image_plane"])

if RECORD:
    os.makedirs(os.path.join(OUT_DIR, "frames"), exist_ok=True)
    ov_quat, _ = look_at_wxyz(OVERVIEW_EYE, OVERVIEW_TARGET)
    ov = RtxCamera("/World/overview_camera", tick_rate=30.0, translations=OVERVIEW_EYE, orientations=ov_quat)
    ov.camera.set_focal_lengths(1.8)
    ov.camera.enforce_square_pixels(resolutions=[[720, 1280]])
    rec["sensors"] = {"overview": CameraSensor(ov, resolution=(720, 1280), annotators=["rgb"]),
                      "scene": CameraSensor(cam, resolution=CAM_RES, annotators=["rgb"])}

ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[1.5, 0.9, 1.1], target=[0.45, -0.05, 0.15])
simulation_app.update()

arm = Articulation(ROBOT_PATH)
arm.set_default_state(dof_positions=[READY_JOINTS])
SimulationManager.set_physics_dt(1.0 / 60.0)
app_utils.play()
simulation_app.update()
arm.reset_to_default_state()
rec["phase"] = "settle"
step(60)  # 1초: 블록이 바닥에 안착
timing["scene_setup_s"] = round(time.perf_counter() - t, 2)

# 2) 기본 동작 확인: 그리퍼 닫기 → 열기 -------------------------------------
finger_idx = [arm.dof_names.index(n) for n in ("panda_finger_joint1", "panda_finger_joint2")]


def gripper_width():
    q = to_np(arm.get_dof_positions()).reshape(-1)
    return float(q[finger_idx].sum())  # 두 손가락 간격 [m]


rec["probe"] = lambda: {"gripper_width_m": round(gripper_width(), 4),
                        "red_block_z_m": round(float(to_np(GeomPrim(paths="/World/red_block").get_world_poses()[0])[0][2]), 4)}
gripper_log = {"start": round(gripper_width(), 4)}
target = list(READY_JOINTS)
target[7] = target[8] = 0.0
arm.set_dof_position_targets([target])
rec["phase"] = "close"
step(60)
gripper_log["after_close_1s"] = round(gripper_width(), 4)
arm.set_dof_position_targets([READY_JOINTS])
rec["phase"] = "open"
step(60)
gripper_log["after_open_1s"] = round(gripper_width(), 4)
rec["phase"] = "hold"
step(30 if RECORD else 0)

# 3) 상태 읽기 ------------------------------------------------------------
link_names = list(arm.link_names)
hand = GeomPrim(paths=arm.link_paths[0][link_names.index("panda_hand")])
hand_pos, hand_quat = (to_np(v)[0] for v in hand.get_world_poses())
q = to_np(arm.get_dof_positions()).reshape(-1)
lower, upper = (to_np(v).reshape(-1) for v in arm.get_dof_limits())

objects = {}
for name in list(BLOCKS) + [TRAY["name"]]:
    p, o = (to_np(v)[0] for v in GeomPrim(paths=f"/World/{name}").get_world_poses())
    objects[name] = {"position_m": [round(float(v), 4) for v in p], "orientation_wxyz": [round(float(v), 4) for v in o]}

# 4) 카메라: RGB, 깊이, 내부 파라미터 ----------------------------------------
step(10)
rgb, _ = sensor.get_data("rgb")
depth, _ = sensor.get_data("distance_to_image_plane")
rgb = to_np(rgb)[..., :3].astype(np.uint8)
depth = to_np(depth).astype(np.float32).squeeze()
Image.fromarray(rgb).save(os.path.join(OUT_DIR, "camera_rgb.png"))
finite = np.isfinite(depth) & (depth > 0)
d_near, d_far = float(depth[finite].min()), float(depth[finite].max())
depth_vis = np.zeros(depth.shape, np.uint8)
depth_vis[finite] = (255 * (1.0 - (depth[finite] - d_near) / (d_far - d_near))).astype(np.uint8)
Image.fromarray(depth_vis).save(os.path.join(OUT_DIR, "camera_depth.png"))

h, w = CAM_RES
focal = float(to_np(cam.camera.get_focal_lengths()).reshape(-1)[0])
h_ap = float(to_np(cam.camera.get_apertures()[0]).reshape(-1)[0])  # 초점거리와 같은 단위
fx = fy = focal / h_ap * w
cx, cy = w / 2.0, h / 2.0


def project(p_world):
    """월드 좌표 → (u, v) 픽셀, 카메라 앞 거리(z)."""
    p_cam = cam_rot.T @ (np.asarray(p_world) - CAM_EYE)  # 카메라 축 기준
    z = -p_cam[2]
    return fx * p_cam[0] / z + cx, cy - fy * p_cam[1] / z, z


# 블록 윗면 중심을 투영해 깊이 영상 값과 비교 → 카메라 기하가 맞는지 검증
camera_check = {}
for name in BLOCKS:
    top = np.asarray(objects[name]["position_m"]) + [0, 0, CUBE_SIZE / 2]
    u, v, z = project(top)
    ui, vi = int(round(u)), int(round(v))
    measured = float(depth[vi, ui]) if 0 <= ui < w and 0 <= vi < h else None
    camera_check[name] = {"pixel_uv": [ui, vi], "expected_depth_m": round(float(z), 4),
                          "measured_depth_m": None if measured is None else round(measured, 4)}

# 5) 전체 장면 캡처와 상태 저장 ----------------------------------------------
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

capture_viewport_to_file(get_active_viewport(), os.path.join(OUT_DIR, "workspace_view.png"))
step(20)

state = {
    "robot": {
        "name": "Franka Panda",
        "dof_names": list(arm.dof_names),
        "joint_positions_rad": [round(float(v), 4) for v in q],
        "joint_limits_lower": [round(float(v), 4) for v in lower],
        "joint_limits_upper": [round(float(v), 4) for v in upper],
        "hand_position_m": [round(float(v), 4) for v in hand_pos],
        "hand_orientation_wxyz": [round(float(v), 4) for v in hand_quat],
        "gripper_width_m": round(gripper_width(), 4),
    },
    "objects": objects,
    "camera": {
        "path": CAM_PATH,
        "position_m": CAM_EYE.tolist(),
        "orientation_wxyz": [round(float(v), 4) for v in quat],
        "resolution_hw": list(CAM_RES),
        "intrinsics": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": cx, "cy": cy},
        "depth_range_m": [round(d_near, 3), round(d_far, 3)],
    },
}
with open(os.path.join(OUT_DIR, "scene_state.json"), "w", encoding="utf-8") as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

for dirpath, _, files in os.walk(OUT_DIR):
    for fn in files:
        os.chmod(os.path.join(dirpath, fn), 0o644)

print("RESULT_JSON " + json.dumps({"timing": timing, "gripper": gripper_log, "camera_check": camera_check,
                                   "hand_position_m": state["robot"]["hand_position_m"]}, ensure_ascii=False))
app_utils.stop()
simulation_app.close()
