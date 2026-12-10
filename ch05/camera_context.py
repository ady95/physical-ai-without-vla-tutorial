"""05-2. 카메라 Geometry를 모델에 줄 때와 안 줄 때 — 04-3에서 저장한 관찰로 비교한다 (lab05-2).

    python ch05/camera_context.py --mode replay
    python ch05/camera_context.py --mode record --obs-dir logs/lab04-3

04-3의 결과와 합쳐 세 단계로 본다.
  B0 영상만          : 카메라 정보 없이 3D 좌표를 말한다 (이 스크립트)
  B  영상+카메라 정보 : 위치·시선·초점거리를 글로 주고 3D 좌표를 말한다 (04-3 방법 B)
  A  영상+계산 도구   : 모델은 픽셀만 짚고, 깊이와 카메라 파라미터로 하네스가 계산한다 (04-3 방법 A)
Isaac Sim이 필요 없다. 같은 관찰 파일(obs_seed*.json)을 쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from ch04.rgbd_locate import NAMES, WorldAnswer, errors  # noqa: E402
from harness.observation import decode, load_files  # noqa: E402
from models import ImageInput, ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402

NO_CAMERA_INSTR = """You see an image of a robot workspace. Estimate the 3D center of each object in the robot base frame
(meters; x forward from the robot, y to the robot's left, z up; origin at the base center on the floor).
Objects: red_block, green_block, yellow_block (5 cm cubes on the floor, center z = 0.025) and blue_tray
(20 x 20 x 1 cm plate on the floor). The robot base is visible in the image."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--obs-dir", default=str(ROOT / "ch04" / "sample"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--log", default=str(ROOT / "ch05" / "replay" / "lab05-2.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "logs" / "lab05-2_results.jsonl"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    out = Path(args.out)
    out.unlink(missing_ok=True)
    img_dir = ROOT / "logs" / "lab05-2"
    img_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        raw, gt = load_files(args.obs_dir, f"obs_seed{seed}")
        obs = decode(raw)
        img = img_dir / f"rgb_seed{seed}.png"
        img.write_bytes(obs.png_bytes())
        r = model.generate(ModelRequest(instructions=NO_CAMERA_INSTR, prompt="Estimate: " + ", ".join(NAMES),
                                        images=[ImageInput(img, detail="high")], output_schema=WorldAnswer,
                                        replay_key=f"lab05-2/no_camera/seed{seed}"))
        est = {p.name: [p.x, p.y, p.z] for p in r.parsed.points}
        rec = {"seed": seed, "est": est, "gt": gt, "err_m": errors(est, gt), "latency_s": r.latency_s,
               "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
        with out.open("a", encoding="utf-8") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        print(f"[seed {seed}] 오차(cm) " + " ".join(f"{n.split('_')[0]}={'-' if v is None else f'{v * 100:.1f}'}"
                                                 for n, v in rec["err_m"].items()))


if __name__ == "__main__":
    main()
