"""02-1. Isaac Sim 6.2 headless로 Franka 장면을 띄우고 속도를 잰다.

컨테이너 안에서 실행합니다 (책 02-1 참고):
    ./python.sh /work/franka_scene_bench.py

출력
- 마지막 줄의 RESULT_JSON: 시작 시간, 장면 로드 시간, FPS, 관절 추종 오차
- /work/out/franka_scene.png: 뷰포트 캡처
"""
import json
import os
import sys
import time

T0 = time.perf_counter()
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})
T_APP = time.perf_counter() - T0

import carb
import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DistantLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path

OUT_DIR = "/work/out"
FRANKA_USD = "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
N_STEPS = 600
# joint1~7(rad) + 손가락 2개(m)
TARGET = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]

result = {"app_startup_s": round(T_APP, 2)}

# 1) 에셋 루트 확인 (기본값은 온라인 에셋 서버)
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Isaac Sim 에셋 루트를 찾지 못했습니다")
    simulation_app.close()
    sys.exit(1)

# 2) 장면 구성: 바닥 + 조명 + Franka
t = time.perf_counter()
stage_utils.create_new_stage()
stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
DistantLight("/World/DistantLight").set_intensities(300)
set_camera_view(eye=[1.8, 1.8, 1.3], target=[0.0, 0.0, 0.4], camera_prim_path="/OmniverseKit_Persp")
stage_utils.add_reference_to_stage(usd_path=assets_root_path + FRANKA_USD, path="/World/Franka")
XformPrim("/World/Franka").set_world_poses(positions=[0.0, 0.0, 0.0])
arm = Articulation("/World/Franka")
SimulationManager.set_physics_dt(1.0 / 60.0)
app_utils.play()
simulation_app.update()
result["scene_load_s"] = round(time.perf_counter() - t, 2)
result["dof_names"] = list(arm.dof_names)

# 3) 관절 목표를 주고, 물리+렌더 루프 속도 측정
arm.set_dof_position_targets(TARGET)
t = time.perf_counter()
for _ in range(N_STEPS):
    SimulationManager.step()
    RenderingManager.render()
    simulation_app.update()
result["render_loop_fps"] = round(N_STEPS / (time.perf_counter() - t), 1)

# 4) 물리만 돌렸을 때 속도 측정
t = time.perf_counter()
for _ in range(N_STEPS):
    SimulationManager.step()
result["physics_only_steps_per_s"] = round(N_STEPS / (time.perf_counter() - t), 1)

# 5) 목표 관절각에 얼마나 가깝게 도달했나
q = arm.get_dof_positions()
q = np.asarray(q.numpy() if hasattr(q, "numpy") else q).reshape(-1)
result["final_dof_positions"] = [round(float(v), 3) for v in q]
result["max_abs_error_to_target"] = round(float(np.max(np.abs(q - np.asarray(TARGET)))), 4)

# 6) 뷰포트 캡처 (컨테이너 사용자 1234가 만든 파일이므로 권한을 열어 둔다)
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

os.makedirs(OUT_DIR, exist_ok=True)
png = os.path.join(OUT_DIR, "franka_scene.png")
for _ in range(10):
    RenderingManager.render()
    simulation_app.update()
capture_viewport_to_file(get_active_viewport(), png)
for _ in range(20):
    simulation_app.update()
if os.path.exists(png):
    os.chmod(png, 0o644)
    result["capture"] = png

print("RESULT_JSON " + json.dumps(result, ensure_ascii=False))
app_utils.stop()
simulation_app.close()
