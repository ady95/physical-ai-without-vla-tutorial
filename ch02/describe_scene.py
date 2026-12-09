"""02-3 실습 (lab02-3): 장면 카메라 영상을 멀티모달 모델에 보내 물체 목록을 구조화 출력으로 받는다.

    python ch02/describe_scene.py --mode record --trials 3    # 실제 API 호출 + 응답 기록
    python ch02/describe_scene.py --mode replay               # 기록 재생 (API 키·비용 불필요, Free Mode)

입력: ch02/sample/camera_rgb.png, ch02/sample/scene_state.json (02-2 실행 결과)
정답: scene_state.json의 물체 좌표를 카메라에 투영한 픽셀, 로봇 기준 좌/우(y 부호)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import ImageInput, ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402

SAMPLE = ROOT / "ch02" / "sample"
LOG = ROOT / "ch02" / "replay" / "lab02-3.jsonl"


class SceneObject(BaseModel):
    name: str = Field(description="red_block, green_block, yellow_block, blue_tray 중 하나")
    pixel_u: int = Field(description="물체 중심의 가로 픽셀 (왼쪽 0)")
    pixel_v: int = Field(description="물체 중심의 세로 픽셀 (위쪽 0)")
    side_from_robot: Literal["robot_left", "robot_right"] = Field(description="로봇이 정면을 볼 때 물체가 어느 쪽에 있는가")


class SceneDescription(BaseModel):
    objects: list[SceneObject]


INSTRUCTIONS = "You are the perception module of a robot arm. Answer only with the requested JSON."
PROMPT = (
    "The image (640x480) is from a camera looking at a Franka robot arm on a floor. "
    "There are three 5 cm blocks (red, green, yellow) and one flat blue tray. "
    "For each object give its pixel center and whether it is on the robot's left or right side."
)
CAMERA_HINT = " The camera is in front of the robot and faces the robot, so the image left side is the robot's right side."


def ground_truth(state: dict) -> dict:
    cam = state["camera"]
    intr = cam["intrinsics"]
    w, x, y, z = cam["orientation_wxyz"]
    rot = np.array([  # 쿼터니언 → 회전행렬 (열 = 카메라 x, y, z축)
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    gt = {}
    for name, obj in state["objects"].items():
        p = rot.T @ (np.array(obj["position_m"]) - np.array(cam["position_m"]))
        u = intr["fx"] * p[0] / -p[2] + intr["cx"]
        v = intr["cy"] - intr["fy"] * p[1] / -p[2]
        gt[name] = {"u": u, "v": v, "side": "robot_left" if obj["position_m"][1] > 0 else "robot_right"}
    return gt


def evaluate(desc: SceneDescription, gt: dict) -> dict:
    found = {o.name: o for o in desc.objects}
    rows = {}
    for name, g in gt.items():
        o = found.get(name)
        if o is None:
            rows[name] = {"found": False}
            continue
        rows[name] = {"found": True, "pixel_error": round(float(np.hypot(o.pixel_u - g["u"], o.pixel_v - g["v"])), 1),
                      "side_ok": o.side_from_robot == g["side"]}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    state = json.loads((SAMPLE / "scene_state.json").read_text(encoding="utf-8"))
    gt = ground_truth(state)
    inner = None if args.mode == "replay" else OpenAIAdapter()
    adapter = ReplayAdapter(inner, LOG, mode=args.mode, model=None if inner else "gpt-6.2-astra")

    summary = []
    for cond, prompt in (("no_hint", PROMPT), ("camera_hint", PROMPT + CAMERA_HINT)):
        req = ModelRequest(instructions=INSTRUCTIONS, prompt=prompt,
                           images=[ImageInput(SAMPLE / "camera_rgb.png")], output_schema=SceneDescription)
        for trial in range(args.trials):
            resp = adapter.generate(req)
            ev = evaluate(resp.parsed, gt)
            summary.append({"condition": cond, "trial": trial, "replayed": resp.replayed, "latency_s": resp.latency_s,
                            "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "eval": ev})
            errs = [r["pixel_error"] for r in ev.values() if r.get("found")]
            sides = sum(r.get("side_ok", False) for r in ev.values())
            print(f"[{cond} #{trial}] {'replay' if resp.replayed else 'live'} {resp.latency_s:.2f}s "
                  f"tokens in/out={resp.input_tokens}/{resp.output_tokens} "
                  f"pixel_err mean={np.mean(errs):.1f}px max={np.max(errs):.1f}px side_ok={sides}/{len(gt)}")
    print("SUMMARY_JSON " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
