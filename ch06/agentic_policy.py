"""06장. Direct Policy와 Agentic Policy를 같은 장면·같은 교란에서 비교한다 (lab06-1, lab06-4, lab06-5).

    python ch06/agentic_policy.py --mode replay                                       # 기록된 응답 + 가짜 로봇
    python ch06/agentic_policy.py --mode record --backend http                        # 실제 모델 + Isaac Sim
    python ch06/agentic_policy.py --mode record --backend http --scenarios normal --policies agentic --idle-physics off   # 06-2

과제: 빨간 블록을 파란 트레이에 넣는다. 성공은 끝난 뒤 시뮬레이터 상태로만 판정한다 (모델의 finish 주장과 별개).

정책
  direct  : 05-4 조건 E 컨텍스트 + EE Action Chunk. 처음 한 번 행동 목록을 받고 끝까지 실행한다 (피드백 없음)
  agentic : 같은 컨텍스트 + 도구 호출 루프 + Safety Guard (harness/agent.py)

시나리오 (교란은 실험자가 넣는다. 모델은 미리 알지 못한다)
  normal   : 교란 없음
  moved    : 빨간 블록 위에 멈춰 선 직후, 누군가 블록을 10cm 옮긴다
  drop     : 블록을 잡아 들어 올린 직후, 그리퍼가 열려 블록이 떨어진다
  obstacle : 블록을 잡은 직후, 블록과 트레이 사이에 높이 25cm 벽이 나타난다
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from backends.scene_spec import CUBE_SIZE, LAYOUT_X, LAYOUT_Y, TRAY  # noqa: E402
from ch04.direct_policy import ChunkOut, call_text, execute  # noqa: E402
from ch05.ablation import ACTIONS as CHUNK_ACTIONS  # noqa: E402
from ch05.ablation import state_text  # noqa: E402
from harness.agent import AgentLoop  # noqa: E402
from harness.context_manager import CONDITIONS, build  # noqa: E402
from harness.safety_guard import SafetyGuard  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

TASK = "빨간 블록을 파란 트레이에 넣어."
SCENARIOS = ("normal", "moved", "drop", "obstacle")
WALL = {"name": "wall", "center": [0.50, 0.04, 0.125], "size": [0.50, 0.04, 0.25]}  # 블록 영역과 트레이 사이, x 전체를 막는다
FIXED = {"blue_tray": {"position_m": list(TRAY["position"]), "size_m": list(TRAY["size"])}}
MOVE_OFFSETS = [(0.0, 0.10), (0.0, -0.10), (0.10, 0.0), (-0.10, 0.0)]


class Disturber:
    """행동이 끝날 때마다 불려, 조건이 맞으면 교란을 한 번 넣는다."""

    def __init__(self, backend, scenario, obj="red_block"):
        self.backend, self.scenario, self.obj = backend, scenario, obj
        self.fired, self.event = False, None
        self.n_actions = 0

    def _new_red_position(self, s):
        red = s["objects"][self.obj]
        others = [p for n, p in s["objects"].items() if n != self.obj]
        for dx, dy in MOVE_OFFSETS:
            x, y = red[0] + dx, red[1] + dy
            if LAYOUT_X[0] <= x <= LAYOUT_X[1] and LAYOUT_Y[0] <= y <= LAYOUT_Y[1] and \
                    all(math.dist((x, y), p[:2]) >= 0.08 for p in others):
                return round(x, 4), round(y, 4)
        return None

    def __call__(self, name, r):
        self.n_actions += 1
        if self.fired or self.scenario == "normal" or not r.get("ok"):
            return
        s = r.get("state") or {}
        tcp, red = s.get("tcp_position_m"), s.get("objects", {}).get(self.obj)
        if not tcp or not red:
            return
        if self.scenario == "moved" and name == "move_to" and not s["holding"] and tcp[2] >= 0.08 \
                and math.dist(tcp[:2], red[:2]) < 0.03:
            new = self._new_red_position(s)
            if new:
                self.backend.disturb("move_object", name=self.obj, x=new[0], y=new[1],
                                     yaw_deg=s["objects_yaw_deg"].get(self.obj, 0.0))
                self._fire({"red_from": red[:2], "red_to": list(new)})
        elif self.scenario == "drop" and name == "move_to" and s["holding"] and red[2] > 0.06:
            self.backend.disturb("drop")
            self._fire({"tcp": tcp})
        elif self.scenario == "obstacle" and name == "grasp" and s["holding"]:
            self.backend.disturb("add_obstacle", **WALL)
            self._fire({"wall": WALL})

    def _fire(self, info):
        self.fired, self.event = True, {"after_action": self.n_actions, **info}


def make_backend(kind, url):
    if kind == "fake":
        from backends.fake import FakeBackend
        return FakeBackend()
    from backends.http import HttpBackend
    return HttpBackend(url, timeout_s=180)


def run_direct(robot, backend, model, scenario, seed, instructions, key=None, task=TASK):
    dist = Disturber(backend, scenario)
    st = robot.get_state()
    res = model.generate(ModelRequest(instructions=instructions, prompt=f"Task: {task}\nState:\n{state_text(st)}",
                                      output_schema=ChunkOut, replay_key=key or f"lab06/direct/{scenario}/seed{seed}"))
    history = []
    for a in res.parsed.actions:
        if a.kind == "done":
            break
        r = execute(robot, a)
        dist(a.kind, r)
        history.append(f"{call_text(a)} -> ok={r.get('ok')} {r.get('message', '')}")
    return {"model_calls": 1, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
            "cached_input_tokens": res.cached_input_tokens or 0, "model_latency_s": res.latency_s, "actions": len(history), "history": history,
            "guard_rejections": 0, "claimed_success": None, "finished": True, "stop_reason": "chunk_done",
            "disturbance": dist.event}


def run_agentic(robot, backend, model, scenario, seed, instructions, max_calls, clock, task=TASK, obj="red_block",
                key=None, loop_cls=AgentLoop, on_runner=None, **loop_kw):
    """07장도 이 함수를 쓴다: task·obj로 과제를 바꾸고, extra_tools로 run_skill 같은 도구를 더한다.
    on_runner: Skill 실행기. Skill 안에서 실행되는 행동에도 같은 교란이 걸리도록 Disturber를 연결한다."""
    dist = Disturber(backend, scenario, obj)
    if on_runner is not None:
        on_runner.after_action = dist
    loop = loop_cls(model, robot, instructions, guard=SafetyGuard(), max_calls=max_calls, after_action=dist,
                    clock=clock, fixed_objects=FIXED, **loop_kw)
    r = loop.run(task, key=key or f"lab06/agentic/{scenario}/seed{seed}")
    steps = [asdict(s) for s in r.steps]
    sim_inf = [s["sim_during_inference_s"] for s in steps if s["sim_during_inference_s"] is not None]
    return {"model_calls": r.model_calls, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "cached_input_tokens": r.cached_input_tokens,
            "model_latency_s": r.model_latency_s, "actions": sum(s["tool"] in ("move_to", "grasp", "release") and not s["rejected"]
                                                                  for s in steps),
            "steps": steps, "guard_rejections": r.guard_rejections, "claimed_success": r.claimed_success,
            "finished": r.finished, "summary": r.summary, "stop_reason": r.stop_reason, "disturbance": dist.event,
            "sim_during_inference_s": round(sum(sim_inf), 2), "primitive_actions": dist.n_actions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--policies", default="direct,agentic")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--idle-physics", choices=["on", "off"], default="on",
                    help="off: 모델이 추론하는 동안 서버의 물리 엔진을 멈춘다 (06-2, http 백엔드만)")
    ap.add_argument("--log", default=str(ROOT / "ch06" / "replay" / "lab06.jsonl"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = make_backend(args.backend, args.url)
    if args.backend == "http":
        backend.configure(idle_physics=args.idle_physics == "on")
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab06_{args.backend}_actions.jsonl")
    tag = "" if args.idle_physics == "on" else "_idleoff"
    out = Path(args.out or ROOT / "logs" / f"lab06{tag}_results.jsonl")
    out.unlink(missing_ok=True)
    instructions = build(CONDITIONS["E"])
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731

    for scenario in args.scenarios.split(","):
        for policy in args.policies.split(","):
            for seed in range(args.seeds):
                backend.reset(seed=seed)
                st = backend.get_state()
                t0, sim0 = time.perf_counter(), st.sim_time_s
                if policy == "direct":
                    rec = run_direct(robot, backend, model, scenario, seed, instructions + "\n" + CHUNK_ACTIONS)
                else:
                    rec = run_agentic(robot, backend, model, scenario, seed, instructions, args.max_calls, clock)
                end = backend.get_state()
                ev = evaluate_block(asdict(end), "red_block")
                rec = {"policy": policy, "scenario": scenario, "seed": seed, "idle_physics": args.idle_physics,
                       "success": bool(ev["on_tray"]) and not end.holding, "red_end_m": end.objects["red_block"],
                       "wall_s": round(time.perf_counter() - t0, 2), "sim_s": round(end.sim_time_s - sim0, 2), **rec}
                with out.open("a", encoding="utf-8") as f:
                    print(json.dumps(rec, ensure_ascii=False), file=f)
                d = rec["disturbance"]
                print(f"[{policy} {scenario} seed={seed}] {'성공' if rec['success'] else '실패'} | 교란 {'있음' if d else '없음'} | "
                      f"모델 {rec['model_calls']}회 토큰 {rec['input_tokens']}/{rec['output_tokens']} | 행동 {rec['actions']} "
                      f"가드 거절 {rec['guard_rejections']} | 주장 {rec['claimed_success']} | 실제 {rec['wall_s']}s 시뮬 {rec['sim_s']}s",
                      flush=True)
                backend.home() if hasattr(backend, "home") else None


if __name__ == "__main__":
    main()
