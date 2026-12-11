"""02-4. Isaac Sim 로봇을 HTTP Robot Control API로 연다.

컨테이너 안에서 실행합니다:
    ./run.sh robot_server.py                 # 127.0.0.1:8800 에서 대기
    RECORD=1 ./run.sh robot_server.py        # 명령을 실행하는 동안 영상 프레임 저장 (lab02-4)

다른 터미널(호스트)에서:
    python ch02/robot_api_demo.py --backend http

서버는 127.0.0.1에만 열립니다. 인증이 없으므로 다른 PC에서 접속할 때는 SSH 터널을 쓰세요 (책 02-4 참고).
"""
import json
import os

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import numpy as np
from PIL import Image
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

from backends.http import serve
from backends.isaac_sim import IsaacSimBackend, to_np

HOST = os.getenv("ROBOT_HOST", "127.0.0.1")
PORT = int(os.getenv("ROBOT_PORT", "8800"))
RECORD = os.getenv("RECORD") == "1"
FRAMES = "/work/out/frames"
SCENE_CAM = (np.array([1.40, 0.0, 0.90]), np.array([0.50, -0.05, 0.0]), (480, 640))  # 02-2 장면 카메라
OVERVIEW_CAM = (np.array([1.30, 0.80, 0.95]), np.array([0.42, -0.10, 0.26]), (720, 1280))  # 팔을 높이 들어도 보이게


def look_at_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """USD 카메라(-Z가 시선, +Y가 위)가 eye에서 target을 보도록 하는 쿼터니언(wxyz). 02-2와 같다."""
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.stack([r, u, -f], axis=1)
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = np.copysign(np.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return np.array([w, x, y, z])


BLOCK_KO = {"red_block": "빨간 블록", "green_block": "초록 블록", "yellow_block": "노란 블록"}  # 영상 Metrics 표시용


class Recorder:
    """명령을 실행하는 동안 2스텝(30fps)마다 두 카메라 영상과 수치를 저장한다."""

    def __init__(self):
        os.makedirs(FRAMES, exist_ok=True)
        self.sensors = {}
        for tag, (eye, target, res) in {"overview": OVERVIEW_CAM, "scene": SCENE_CAM}.items():
            cam = RtxCamera(f"/World/{tag}_camera", tick_rate=30.0, translations=eye, orientations=look_at_wxyz(eye, target))
            cam.camera.set_focal_lengths(1.8)  # 18mm (cm 단위, 02-2 참고)
            cam.camera.enforce_square_pixels(resolutions=[list(res)])
            self.sensors[tag] = CameraSensor(cam, resolution=res, annotators=["rgb"])
        self.frame, self.active, self.calls, self.command = 0, False, 0, ("", "", "")
        self.ai = None  # annotate로 받은 AI 판단 (02-5부터)

    def on_command(self, action, kwargs):
        if action == "annotate":  # AI 판단 표시만 바꾸고 로봇은 움직이지 않는다
            self.ai = kwargs
            self.active = bool(kwargs.get("hold_s"))  # 거절처럼 동작이 없는 장면도 잠시 녹화
            if self.active:
                self.command = (kwargs.get("instruction", ""), kwargs.get("call_text", ""), kwargs.get("understanding", ""))
            return
        if action in ("get_state", "shutdown", "reset", "observe", "configure"):
            self.active = False
            if action == "reset":  # 에피소드가 바뀌면 호출 수를 새로 센다 (한 영상에 에피소드 여러 개)
                self.calls = 0  # AI 표시(self.ai)는 남긴다: Code as Policy는 생성 코드가 실행 직전에 reset을 부른다
            return
        if action == "disturb":  # 06장 교란은 실험자가 넣는 것이라 Robot API 호출 수에 넣지 않는다
            return
        self.calls += 1
        args = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in kwargs.items())
        call = f"robot.{action}({args})"
        if self.ai:
            self.command = (self.ai.get("instruction", ""), call, self.ai.get("understanding", ""))
        else:
            self.command = (action, call, f"Robot API 호출 #{self.calls}")
        self.active = True

    def on_step(self, backend):
        if not self.active or backend.steps % 2:
            return
        for tag, sen in self.sensors.items():
            data, _ = sen.get_data("rgb")
            if data is None:
                return
            Image.fromarray(to_np(data)[..., :3].astype(np.uint8)).save(f"{FRAMES}/{tag}_{self.frame:04d}.png")
        tcp, _ = backend.tcp_pose()
        # 지켜볼 물체 높이: annotate로 지정한 물체(07-3 초록 블록 등), 없으면 기본 장면은 빨간 블록,
        # 10장 장면은 손가락 끝에 가장 가까운 물체
        watch = (self.ai or {}).get("watch")
        if watch not in backend.active:
            watch = "red_block" if "red_block" in backend.active else min(
                backend.active, key=lambda n: float(np.linalg.norm(to_np(backend.blocks[n].get_world_poses()[0])[0] - tcp)))
        watch_z = float(to_np(backend.blocks[watch].get_world_poses()[0])[0][2])
        label = BLOCK_KO.get(watch, watch) + " 높이"
        line = {"frame": self.frame, "sim_time_s": round(backend.steps / 60.0, 3), "phase": self.command[0],
                "decision": list(self.command),
                "rows": [["손가락 끝 위치", "({:.3f}, {:.3f}, {:.3f})".format(*tcp)],
                         ["그리퍼 간격", f"{backend.gripper_width() * 100:.2f} cm"],
                         [label, f"{watch_z * 100:.2f} cm"],
                         ["API 호출", f"{self.calls}회"]]}
        if self.ai:
            line["rows"][-1] = ["API / AI 호출", f"{self.calls}회 / {self.ai.get('ai_calls', 0)}회"]
            line["rows"].append(["마지막 AI 추론", f"{self.ai.get('latency_s', 0):.1f} s · 토큰 {self.ai.get('tokens', '-')}"])
        with open(f"{FRAMES}/metrics.jsonl", "a", encoding="utf-8") as f:
            print(json.dumps(line, ensure_ascii=False), file=f)
        self.frame += 1


backend = IsaacSimBackend(simulation_app, render=RECORD)  # 새 장면을 만든다
recorder = Recorder() if RECORD else None  # 카메라는 장면을 만든 뒤에 추가해야 지워지지 않는다
if recorder:
    backend.on_step = recorder.on_step
serve(backend, HOST, PORT, idle=backend.step, on_command=recorder.on_command if recorder else None)

if RECORD:
    for fn in os.listdir(FRAMES):
        os.chmod(os.path.join(FRAMES, fn), 0o644)
simulation_app.close()
