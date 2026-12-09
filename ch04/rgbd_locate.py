"""04-3. RGB-D 영상으로 물체 위치 찾기 — 세 방법을 GT와 비교한다 (lab04-3).

    python ch04/rgbd_locate.py --mode record --seeds 10        # Isaac Sim (robot_server.py 필요) + 실제 모델
    python ch04/rgbd_locate.py --mode replay --obs-dir ch04/sample   # 저장된 관찰 + 기록된 응답 (API 키·GPU 없이)

A. pixel  : 모델이 영상에서 물체 윗면 중심 픽셀을 짚고, 하네스가 깊이 영상과 카메라 파라미터로 3D로 바꾼다
B. direct : 모델이 영상과 카메라 파라미터를 보고 3D 좌표를 바로 말한다 (계산 도구 없음)
C. color  : AI 없이 색으로 픽셀을 고르고, 깊이로 3D 점을 만든 뒤 윗면 점의 평균을 쓴다 (고전 영상처리 기준선)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backends.scene_spec import CUBE_SIZE, TRAY  # noqa: E402
from harness.observation import Observation, decode, load_files, save_files  # noqa: E402
from models import ImageInput, ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402

NAMES = ["red_block", "green_block", "yellow_block", "blue_tray"]
TOP_Z = {"red_block": CUBE_SIZE, "green_block": CUBE_SIZE, "yellow_block": CUBE_SIZE,
         "blue_tray": TRAY["position"][2] + TRAY["size"][2] / 2}  # 바닥에 놓인 물체 윗면 높이
COLOR = {"red_block": (0.8, 0.1, 0.1), "green_block": (0.1, 0.7, 0.1), "yellow_block": (0.9, 0.8, 0.1),
         "blue_tray": (0.1, 0.1, 0.8)}


class PixelPoint(BaseModel):
    name: str
    u: float = Field(description="pixel column from the left edge")
    v: float = Field(description="pixel row from the top edge")


class PixelAnswer(BaseModel):
    points: list[PixelPoint]


class WorldPoint(BaseModel):
    name: str
    x: float
    y: float
    z: float


class WorldAnswer(BaseModel):
    points: list[WorldPoint]


PIXEL_INSTR = """You see an image from a fixed camera above a robot workspace. For each requested object, give the pixel
(u, v) of the center of its top face. u is the column from the left edge, v is the row from the top edge.
The image is {w} x {h} pixels. Objects: red_block, green_block, yellow_block (5 cm cubes) and blue_tray (flat 20 cm plate)."""

DIRECT_INSTR = """You see an image from a fixed camera above a robot workspace. Estimate the 3D center of each object in the
robot base frame (meters; x forward from the robot, y to the robot's left, z up; origin at the base center on the floor).
Objects: red_block, green_block, yellow_block (5 cm cubes on the floor, center z = 0.025) and blue_tray
(20 x 20 x 1 cm plate on the floor). Camera: position {pos} m, looking at {target} m, image {w} x {h} pixels,
focal length {fx:.1f} px, principal point ({cx:.0f}, {cy:.0f})."""


def deproject_top(obs: Observation, name: str, u: float, v: float):
    """윗면 픽셀 → 물체 중심 (월드). 깊이 영상에서 읽은 점은 윗면이므로 중심 높이로 내린다."""
    h, w = obs.depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return None
    ui, vi = int(round(u)), int(round(v))
    patch = obs.depth[max(vi - 2, 0):vi + 3, max(ui - 2, 0):ui + 3]
    d = float(np.median(patch[patch > 0])) if (patch > 0).any() else 0.0
    if d <= 0:
        return None
    p = obs.deproject(u, v, d)
    center_z = CUBE_SIZE / 2 if name != "blue_tray" else TRAY["position"][2]
    return [float(p[0]), float(p[1]), center_z]


def color_mask(obs: Observation, name: str):
    """기준색에 가까운 픽셀 (H, W) bool. 바닥(푸른 회색)·로봇(흰색)과 구분되도록 조건을 둔다."""
    r, g, b = (obs.rgb[..., i].astype(np.int32) for i in range(3))
    if name == "red_block":
        return (r > 140) & (r > g + 70) & (r > b + 70)
    if name == "green_block":
        return (g > 140) & (g > r + 60) & (g > b + 60)
    if name == "yellow_block":
        return (r > 160) & (g > 160) & (b < r - 60) & (b < g - 60)
    return (b > 150) & (b > g + 70) & (b > r + 60)  # blue_tray: 보랏빛 파랑. 바닥은 b - g가 작다


def locate_by_color(obs: Observation, name: str):
    """AI 없이: 색으로 고른 픽셀을 깊이로 3D 점으로 바꾸고, 윗면의 점만 평균한다 (방법 C)."""
    vs, us = np.nonzero(color_mask(obs, name))
    if len(us) < 20:
        return None, None
    pts = obs.deproject_many(us, vs)
    pts = pts[np.isfinite(pts).all(axis=1)]
    top = pts[pts[:, 2] > pts[:, 2].max() - 0.008]  # 블록은 윗면, 트레이는 판 윗면
    center_z = CUBE_SIZE / 2 if name != "blue_tray" else TRAY["position"][2]
    return [float(top[:, 0].mean()), float(top[:, 1].mean()), center_z], int(len(us))


def errors(est: dict, gt: dict) -> dict:
    return {n: (None if est.get(n) is None else round(math.dist(est[n][:2], gt[n][:2]), 4)) for n in gt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--obs-dir", default=None, help="저장된 관찰(.json)을 쓸 폴더. 없으면 Isaac Sim에서 새로 관찰")
    ap.add_argument("--save-obs", default=str(ROOT / "logs" / "lab04-3"))
    ap.add_argument("--log", default=str(ROOT / "ch04" / "replay" / "lab04-3.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab04-3_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    save = Path(args.save_obs)
    save.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.unlink(missing_ok=True)
    backend = None
    if not args.obs_dir:
        from backends.http import HttpBackend
        backend = HttpBackend(args.url, timeout_s=120)

    for seed in range(args.seeds):
        if backend:
            backend.reset(seed=seed)
            raw = backend.observe()
            st = backend.get_state()
            gt = {n: list(p) for n, p in st.objects.items()}
            gt["blue_tray"] = list(TRAY["position"])
            save_files(save, f"obs_seed{seed}", raw, gt)  # PNG 두 장 + 카메라 파라미터 JSON
        else:
            raw, gt = load_files(args.obs_dir, f"obs_seed{seed}")
        obs = decode(raw)
        img = save / f"obs_seed{seed}_rgb.png"
        if not img.exists():
            img.write_bytes(obs.png_bytes())
        h, w = obs.depth.shape
        rec = {"seed": seed, "gt": gt}

        # A. 모델이 픽셀을 짚고 하네스가 3D로
        r = model.generate(ModelRequest(instructions=PIXEL_INSTR.format(w=w, h=h), prompt="Locate: " + ", ".join(NAMES),
                                        images=[ImageInput(img, detail="high")], output_schema=PixelAnswer,
                                        replay_key=f"lab04-3/pixel/seed{seed}"))
        pix = {p.name: (p.u, p.v) for p in r.parsed.points}
        est_a = {n: (deproject_top(obs, n, *pix[n]) if n in pix else None) for n in NAMES}
        true_pix = {n: [round(v, 1) for v in obs.project(np.array(gt[n][:2] + [TOP_Z[n]]))[:2]] for n in NAMES}
        rec["pixel"] = {"pixels": pix, "true_pixels": true_pix, "est": est_a, "err_m": errors(est_a, gt),
                        "latency_s": r.latency_s, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}

        # B. 모델이 3D를 바로
        cam_target = [0.50, -0.05, 0.0]
        instr = DIRECT_INSTR.format(pos=[round(v, 2) for v in obs.cam_pos], target=cam_target, w=w, h=h,
                                    fx=obs.fx, cx=obs.cx, cy=obs.cy)
        r = model.generate(ModelRequest(instructions=instr, prompt="Estimate: " + ", ".join(NAMES),
                                        images=[ImageInput(img, detail="high")], output_schema=WorldAnswer,
                                        replay_key=f"lab04-3/direct/seed{seed}"))
        est_b = {p.name: [p.x, p.y, p.z] for p in r.parsed.points}
        rec["direct"] = {"est": est_b, "err_m": errors(est_b, gt), "latency_s": r.latency_s,
                         "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}

        # C. 색 기반 (AI 없음)
        found = {n: locate_by_color(obs, n) for n in NAMES}
        est_c = {n: v[0] for n, v in found.items()}
        rec["color"] = {"pixel_count": {n: v[1] for n, v in found.items()}, "est": est_c, "err_m": errors(est_c, gt)}

        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        fmt = lambda e: " ".join(f"{n.split('_')[0]}={'-' if v is None else f'{v * 100:.1f}'}" for n, v in e.items())  # noqa: E731
        print(f"[seed {seed}] 오차(cm) A픽셀 {fmt(rec['pixel']['err_m'])} | B직접 {fmt(rec['direct']['err_m'])} "
              f"| C색 {fmt(rec['color']['err_m'])}")


if __name__ == "__main__":
    main()
