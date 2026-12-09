"""저장된 프레임으로 4분할 실습 영상(1920x1080)을 만든다.

    python tools/make_video.py <frames 폴더> <출력.mp4> --lab lab02-2 --title "기본 작업 공간" [--slow 2]

화면 구성 (책 전체 공통)
  01 Simulation View  | 02 Agent Decision
  03 Robot Camera     | 04 Metrics

필요: pillow, ffmpeg(PATH 또는 imageio-ffmpeg)
frames 폴더: overview_NNNN.png, scene_NNNN.png, metrics.jsonl (RECORD=1 출력)
metrics.jsonl 한 줄에 "decision"(02 칸 세 줄)과 "rows"(04 칸 [이름, 값] 목록)가 있으면 그것을 쓰고,
없으면 02-2용 기본 표시(PHASE_TEXT, 그리퍼 간격 등)를 쓴다.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
PW, PH = 960, 540
BG = (18, 22, 28)
FG = (235, 238, 242)
DIM = (150, 158, 168)
ACCENT = (90, 170, 255)

# 02장은 에이전트가 없으므로 단계별 고정 명령을 Agent Decision 칸에 보여 준다
PHASE_TEXT = {
    "settle": ("장면 안착", "물리 시뮬레이션 1초", "블록이 바닥에 놓이는지 확인"),
    "close": ("그리퍼 닫기", "손가락 관절 목표 = 0.0 m", "고정 명령 (에이전트 없음)"),
    "open": ("그리퍼 열기", "손가락 관절 목표 = 0.04 m", "고정 명령 (에이전트 없음)"),
    "hold": ("정지", "준비 자세 유지", ""),
}


def font(size):
    for name in ("malgun.ttf", "malgunbd.ttf", "NanumGothic.ttf", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        for base in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/nanum", "/usr/share/fonts/opentype/noto", ""):
            try:
                return ImageFont.truetype(str(Path(base) / name) if base else name, size)
            except OSError:
                continue
    return ImageFont.load_default()


def fit(img, w, h):
    img = img.copy()
    img.thumbnail((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), BG)
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def fit_font(draw, text, max_w, size, min_size=20):
    """칸 너비에 맞을 때까지 글자 크기를 줄인다."""
    while size > min_size and draw.textlength(text, font=font(size)) > max_w:
        size -= 2
    return font(size)


def wrap(draw, text, max_w, f, max_lines=3):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=f) > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    lines.append(cur)
    return lines[:max_lines]


def label(draw, xy, num, title):
    x, y = xy
    draw.rectangle([x, y, x + 300, y + 34], fill=(0, 0, 0))
    draw.text((x + 10, y + 4), f"{num}  {title}", font=font(20), fill=FG)


def compose(ov, sc, m, lab, title, speed_note):
    frame = Image.new("RGB", (W, H), BG)
    frame.paste(fit(ov, PW, PH), (0, 0))
    frame.paste(fit(sc, PW, PH), (0, PH))
    d = ImageDraw.Draw(frame)
    label(d, (12, 12), "01", "Simulation View")
    label(d, (12, PH + 12), "03", "Robot Camera")

    # 02 Agent Decision
    x0, y0 = PW, 0
    label(d, (x0 + 12, y0 + 12), "02", "Agent Decision")
    head, cmd, note = m.get("decision") or PHASE_TEXT.get(m.get("phase", ""), (m.get("phase", ""), "", ""))
    d.text((x0 + 40, y0 + 110), head, font=fit_font(d, head, PW - 80, 56), fill=ACCENT)
    d.text((x0 + 40, y0 + 200), cmd, font=fit_font(d, cmd, PW - 80, 32), fill=FG)
    for i, line in enumerate(wrap(d, note, PW - 80, font(26))):
        d.text((x0 + 40, y0 + 250 + i * 36), line, font=font(26), fill=DIM)
    d.text((x0 + 40, y0 + PH - 60), f"{lab} · {title}", font=font(24), fill=DIM)

    # 04 Metrics
    x0, y0 = PW, PH
    label(d, (x0 + 12, y0 + 12), "04", "Metrics")
    rows = [("시뮬레이션 시간", f"{m['sim_time_s']:.2f} s")] + [tuple(r) for r in m["rows"]] if "rows" in m else [
        ("시뮬레이션 시간", f"{m['sim_time_s']:.2f} s"),
        ("프레임", f"{m['frame']:03d}"),
        ("그리퍼 간격", f"{m['gripper_width_m'] * 100:.2f} cm" if "gripper_width_m" in m else "-"),
        ("빨간 블록 높이", f"{m['red_block_z_m'] * 100:.2f} cm" if "red_block_z_m" in m else "-"),
        ("AI 호출", "0 (02장은 고정 명령)"),
    ]
    for i, (k, v) in enumerate(rows):
        gap = 70 if len(rows) <= 5 else 62
        d.text((x0 + 40, y0 + 80 + i * gap), k, font=font(28), fill=DIM)
        d.text((x0 + 380, y0 + 74 + i * gap), v, font=fit_font(d, v, PW - 420, 36), fill=FG)
    if speed_note:
        d.text((x0 + PW - 170, y0 + PH - 50), speed_note, font=font(24), fill=DIM)
    d.line([(PW, 0), (PW, H)], fill=(60, 66, 76), width=2)
    d.line([(0, PH), (W, PH)], fill=(60, 66, 76), width=2)
    return frame


def title_card(lab, title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((160, 380), lab, font=font(48), fill=ACCENT)
    d.text((160, 460), title, font=font(80), fill=FG)
    d.text((160, 580), subtitle, font=font(36), fill=DIM)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("out_mp4")
    ap.add_argument("--lab", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="VLA 없이 구현하는 Physical AI 따라하기")
    ap.add_argument("--slow", type=int, default=1, help="느리게 재생할 배수 (2 = 0.5배속)")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    src = Path(args.frames_dir)
    metrics = [json.loads(line) for line in (src / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    tmp = Path(args.out_mp4).with_suffix("")
    tmp = tmp.parent / (tmp.name + "_frames")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    n = 0
    card = title_card(args.lab, args.title, args.subtitle)
    for _ in range(args.fps * 2):
        card.save(tmp / f"{n:05d}.png"); n += 1
    speed_note = f"{1 / args.slow:g}배속" if args.slow > 1 else ""
    for m in metrics:
        ov = Image.open(src / f"overview_{m['frame']:04d}.png").convert("RGB")
        sc = Image.open(src / f"scene_{m['frame']:04d}.png").convert("RGB")
        img = compose(ov, sc, m, args.lab, args.title, speed_note)
        for _ in range(args.slow):
            img.save(tmp / f"{n:05d}.png"); n += 1
    for _ in range(args.fps):  # 마지막 장면 1초 유지
        img.save(tmp / f"{n:05d}.png"); n += 1

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out_mp4], check=True)
    shutil.rmtree(tmp)
    print(f"saved {args.out_mp4} ({n} frames, {n / args.fps:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
