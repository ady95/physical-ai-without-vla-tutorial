"""8장 RoboLab 영상(lab08): RoboLab이 저장한 카메라 영상을 정책별로 이어 붙이고 결과를 표시한다.

    python tools/make_video_robolab.py <설정.json> <출력.mp4>

RoboLab 평가 스크립트(08-2·08-3)와 robolab_server.py --record(08-4)는 제어 스텝(1/15초)마다 카메라 영상을
가로로 이어 붙인 한 장을 저장한다. 정책마다 카메라 수가 달라(Astranomy 3대, RAH 2대) 왼쪽 외부 카메라와
오른쪽 손목 카메라만 잘라 같은 배치로 맞춘다.

설정 파일: {"title": ..., "segments": [{"video": 경로, "head": 제목, "lines": [표시할 줄...],
            "max_steps": 600, "slow": 2, "result": "성공"}, ...]}
필요: pillow, imageio-ffmpeg
"""
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_video import ACCENT, BG, DIM, FG, H, W, fit_font, font, title_card  # noqa: E402

CAM_W = 640  # RoboLab 영상 한 칸의 폭 (0.5배 크기)


def two_views(frame: np.ndarray) -> Image.Image:
    """외부 카메라(첫 칸) + 손목 카메라(마지막 칸) → 1280x360."""
    left, right = frame[:, :CAM_W], frame[:, -CAM_W:]
    return Image.fromarray(np.concatenate([left, right], axis=1))


def compose(view: Image.Image, seg: dict, step: int, title: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 30), title, font=font(30), fill=DIM)
    d.text((40, 70), seg["head"], font=fit_font(d, seg["head"], W - 80, 48), fill=ACCENT)
    img.paste(view.resize((W, int(W * view.height / view.width))), (0, 150))
    for x, name in ((12, "외부 카메라"), (W // 2 + 12, "손목 카메라")):
        d.rectangle([x, 162, x + 150, 196], fill=(0, 0, 0))
        d.text((x + 10, 166), name, font=font(22), fill=FG)
    y = 150 + 540 + 30
    done = step >= seg["frames"] - 1
    shown = round((step + 1) * seg["steps"] / seg["frames"])  # 영상 장 수와 기록된 스텝 수가 1장 차이 나는 경우가 있어 비례로 맞춘다
    status = f"제어 스텝 {shown} / {seg['max_steps']}" + (f"   →   {seg['result']}" if done else "")
    d.text((40, y), status, font=font(36), fill=FG if not done else ACCENT)
    for i, line in enumerate(seg["lines"]):
        d.text((40, y + 70 + i * 44), line, font=font(28), fill=DIM)
    if seg.get("slow", 1) > 1:
        d.text((W - 200, H - 60), f"{1 / seg['slow']:g}배속", font=font(26), fill=DIM)
    elif seg.get("fast", 1) > 1:
        d.text((W - 200, H - 60), f"{seg['fast']}배속", font=font(26), fill=DIM)
    return img


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = sys.argv[2]
    fps = 30
    writer = imageio_ffmpeg.write_frames(out, (W, H), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                         output_params=["-crf", "20"], macro_block_size=8)
    writer.send(None)
    card = np.asarray(title_card(cfg["lab"], cfg["title"], cfg.get("subtitle", "Agentic Physical AI 따라하기")))
    for _ in range(fps * 2):
        writer.send(card)
    n = fps * 2
    for seg in cfg["segments"]:
        reader = imageio_ffmpeg.read_frames(seg["video"])
        meta = next(reader)
        fw, fh = meta["size"]
        frames = [np.frombuffer(b, dtype=np.uint8).reshape(fh, fw, 3) for b in reader]
        seg["frames"] = len(frames)
        rep = 2 * seg.get("slow", 1)  # 원본 15fps → 30fps에서 1배속은 한 장을 2번
        skip = seg.get("fast", 1)
        last = None
        for i in range(0, len(frames), skip):
            last = np.asarray(compose(two_views(frames[i]), seg, min(i, len(frames) - 1) if i + skip < len(frames) else len(frames) - 1,
                                      f"{cfg['lab']} · {cfg['title']}"))
            for _ in range(rep if skip == 1 else 2):
                writer.send(last)
                n += 1
        for _ in range(fps * 3):  # 결과 화면 3초
            writer.send(last)
            n += 1
    writer.close()
    print(f"saved {out} ({n} frames, {n / fps:.1f}s)")


if __name__ == "__main__":
    main()
