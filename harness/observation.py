"""Observation Manager: 카메라 관찰(RGB-D)을 받고 픽셀과 3D 좌표를 오간다 (책 04-3).

카메라 규칙은 02-2와 같다. USD 카메라는 -Z가 시선, +Y가 위다.
- look_at(eye, target): 카메라가 target을 보도록 하는 쿼터니언(wxyz)과 회전 행렬(열 = 카메라 x, y, z축)
- project(p_world): 월드 좌표 → 픽셀 (u, v)와 깊이
- deproject(u, v, depth): 픽셀과 깊이(카메라 앞 거리) → 월드 좌표
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.stack([r, u, -f], axis=1)
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = np.copysign(np.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return np.array([w, x, y, z]), m


@dataclass
class Observation:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, 카메라 앞 거리 [m] (distance_to_image_plane)
    fx: float
    fy: float
    cx: float
    cy: float
    cam_pos: np.ndarray  # (3,)
    cam_rot: np.ndarray  # (3, 3) 열 = 카메라 x, y, z축 (월드 기준)
    sim_time_s: float = 0.0

    def project(self, p_world):
        p = self.cam_rot.T @ (np.asarray(p_world, float) - self.cam_pos)
        z = -p[2]
        return self.fx * p[0] / z + self.cx, self.cy - self.fy * p[1] / z, z

    def deproject(self, u, v, depth=None):
        """픽셀 (u, v) → 월드 좌표. depth를 안 주면 깊이 영상에서 읽는다."""
        if depth is None:
            depth = float(self.depth[int(round(v)), int(round(u))])
        p_cam = np.array([(u - self.cx) / self.fx * depth, -(v - self.cy) / self.fy * depth, -depth])
        return self.cam_pos + self.cam_rot @ p_cam

    def deproject_many(self, us, vs):
        """여러 픽셀을 한 번에 월드 좌표로 (N, 3). 깊이가 없는 픽셀은 nan."""
        us, vs = np.asarray(us, float), np.asarray(vs, float)
        d = self.depth[vs.astype(int), us.astype(int)].astype(float)
        d[d <= 0] = np.nan
        p_cam = np.stack([(us - self.cx) / self.fx * d, -(vs - self.cy) / self.fy * d, -d], axis=1)
        return self.cam_pos + p_cam @ self.cam_rot.T

    def png_bytes(self) -> bytes:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(self.rgb).save(buf, format="PNG")
        return buf.getvalue()


def encode(rgb: np.ndarray, depth: np.ndarray, intr: dict, cam_pos, cam_rot, sim_time_s=0.0) -> dict:
    """시뮬레이터 쪽: 관찰을 JSON으로 보낼 수 있게 만든다. 깊이는 mm 단위 uint16 PNG로 줄인다."""
    from PIL import Image
    buf_rgb, buf_d = io.BytesIO(), io.BytesIO()
    Image.fromarray(rgb).save(buf_rgb, format="PNG")
    d = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    Image.fromarray(np.clip(d * 1000.0, 0, 65535).astype(np.uint16)).save(buf_d, format="PNG")
    return {"rgb_png_b64": base64.b64encode(buf_rgb.getvalue()).decode(),
            "depth_mm_png_b64": base64.b64encode(buf_d.getvalue()).decode(),
            "intrinsics": intr, "camera_position_m": [float(v) for v in cam_pos],
            "camera_rotation": np.asarray(cam_rot, float).round(6).tolist(), "sim_time_s": sim_time_s}


def decode(obs: dict) -> Observation:
    """하네스 쪽: observe 응답(dict)을 Observation으로."""
    from PIL import Image
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(obs["rgb_png_b64"]))).convert("RGB"))
    depth = np.array(Image.open(io.BytesIO(base64.b64decode(obs["depth_mm_png_b64"])))).astype(np.float32) / 1000.0
    i = obs["intrinsics"]
    return Observation(rgb, depth, i["fx"], i["fy"], i["cx"], i["cy"], np.asarray(obs["camera_position_m"]),
                       np.asarray(obs["camera_rotation"]), obs.get("sim_time_s", 0.0))


def save_files(folder, stem: str, obs: dict, gt: dict | None = None) -> None:
    """관찰 dict를 파일 세 개로: <stem>_rgb.png, <stem>_depth_mm.png, <stem>.json (카메라 파라미터·GT)."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_rgb.png").write_bytes(base64.b64decode(obs["rgb_png_b64"]))
    (folder / f"{stem}_depth_mm.png").write_bytes(base64.b64decode(obs["depth_mm_png_b64"]))
    meta = {k: v for k, v in obs.items() if not k.endswith("_b64")}
    import json
    (folder / f"{stem}.json").write_text(json.dumps({"camera": meta, "gt": gt}, ensure_ascii=False), encoding="utf-8")


def load_files(folder, stem: str) -> tuple[dict, dict | None]:
    """save_files로 저장한 관찰을 observe 응답과 같은 dict로 되돌린다. (obs, gt)"""
    import json
    from pathlib import Path
    folder = Path(folder)
    saved = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    obs = dict(saved["camera"])
    obs["rgb_png_b64"] = base64.b64encode((folder / f"{stem}_rgb.png").read_bytes()).decode()
    obs["depth_mm_png_b64"] = base64.b64encode((folder / f"{stem}_depth_mm.png").read_bytes()).decode()
    return obs, saved.get("gt")
