"""02-4. Robot Control API 확인 (실습 ID lab02-4).

    python ch02/robot_api_demo.py --backend fake            # GPU 없이 가짜 로봇으로
    python ch02/robot_api_demo.py --backend http            # robot_server.py가 떠 있을 때

1) 검증: 단위 실수·작업 영역 밖 좌표가 로봇에 닿기 전에 거절되는지
2) 동작: 빨간 블록 위 → 내려가기 → 잡기 → 들기 → 내려놓기 → 빈손 잡기(실패 보고) → 준비 자세
모든 호출은 logs/lab02-4_<backend>.jsonl 에 남는다.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robots import RobotAPI  # noqa: E402

RED = (0.45, -0.30)  # 빨간 블록 중심 x, y [m] (02-2 작업 공간)
GRASP_Z = 0.025  # 블록 중심 높이 = 손가락 끝을 둘 높이
ABOVE_Z = 0.15
RELEASE_Z = 0.03  # 놓을 때는 5mm 띄워서 바닥에 부딪히지 않게


def make_backend(kind, url):
    if kind == "fake":
        from backends.fake import FakeBackend
        return FakeBackend()
    from backends.http import HttpBackend
    return HttpBackend(url)


def show(r):
    mark = "OK  " if r["ok"] else ("거절" if r["rejected"] else "실패")
    args = ", ".join(f"{k}={v}" for k, v in r["args"].items())
    st = r.get("state") or {}
    extra = ""
    if st:
        red = st["objects"].get("red_block", [0, 0, 0])
        extra = f" | tcp={st['tcp_position_m']} 간격={st['gripper_width_m']:.4f} 빨간블록z={red[2]:.3f}"
    print(f"[{mark}] {r['action']}({args}) {r['elapsed_s']:.2f}s : {r['message']}{extra}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--shutdown", action="store_true", help="끝나면 robot_server도 종료 (영상 녹화 마무리)")
    args = ap.parse_args()

    backend = make_backend(args.backend, args.url)
    log = Path(__file__).resolve().parents[1] / "logs" / f"lab02-4_{args.backend}.jsonl"
    log.unlink(missing_ok=True)
    robot = RobotAPI(backend, log_path=log)

    print("== 1) 검증: 로봇에 보내기 전에 거절")
    show(robot.move_to(450, -300, 150))  # mm로 준 실수
    show(robot.move_to(0.45, -0.30, -0.02))  # 바닥 아래
    show(robot.move_to(1.20, 0.0, 0.30))  # 팔이 닿지 않는 곳

    print("== 2) 동작: 빨간 블록 들었다 내려놓기")
    x, y = RED
    results = [  # 위에서부터 차례로 실행된다
        show(robot.move_to(x, y, ABOVE_Z)),
        show(robot.move_to(x, y, GRASP_Z)),
        show(robot.grasp()),
        show(robot.move_to(x, y, ABOVE_Z)),
        show(robot.move_to(x, y, RELEASE_Z)),
        show(robot.release()),
        show(robot.move_to(x, y, ABOVE_Z)),
        show(robot.grasp()),  # 빈손으로 잡기 → 실패를 보고해야 한다
        show(robot.home()),
    ]
    print(f"== 요약: 거절 3건, 실행 {len(results)}건 중 성공 {sum(r['ok'] for r in results)}건, 로그 {log}")
    if args.shutdown and args.backend == "http":
        backend.shutdown()


if __name__ == "__main__":
    main()
