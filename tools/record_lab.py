"""실습 영상 녹화 (lab03-4, lab06-5, lab09-2).

녹화 모드로 띄운 Robot API 서버(RECORD=1 ./run.sh robot_server.py)에 대고 실행합니다.
모델 응답은 책에 실린 기록을 재생하고(--mode replay, API 비용 0), 로봇은 Isaac Sim에서 실제로 움직입니다.
도구 호출마다 서버에 annotate를 보내 영상의 02 Agent Decision 칸에 AI 판단을 표시합니다.

    python tools/record_lab.py lab06-5      # Agentic: 벽 출현(obstacle seed 0) → 블록 떨어뜨림(drop seed 0)
    python tools/record_lab.py lab09-2      # drop seed 30: Direct → Agentic
    python tools/record_lab.py lab03-4      # Code as Policy: 쌓기(stack seed 0) → 한 줄 세우기(line seed 0, 실패 사례)
그다음 서버의 ch02/out/frames를 가져와 tools/make_video.py로 영상을 만듭니다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from ch05.ablation import ACTIONS as CHUNK_ACTIONS  # noqa: E402
from ch06.agentic_policy import TASK, make_backend, run_agentic, run_direct  # noqa: E402
from harness.context_manager import CONDITIONS, CRITERIA, build  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

SCENARIO_KO = {"normal": "교란 없음", "obstacle": "블록을 잡으면 벽이 나타남", "drop": "들어 올리면 그리퍼가 열림",
               "moved": "블록 위에 서면 블록이 옮겨짐"}
DISTURB_KO = {"drop": "교란: 그리퍼가 열려 블록이 떨어짐 (실험자가 넣음)",
              "add_obstacle": "교란: 블록과 트레이 사이에 높이 25cm 벽이 나타남",
              "move_object": "교란: 누군가 블록을 10cm 옮김"}

# (정책, 시나리오, seed, replay key) — key가 None이면 06장 기본 키. cap은 시나리오 자리에 지시 ID
LABS = {
    "lab03-4": {"log": "ch03/replay/lab03-4.jsonl", "criteria": None,
                "episodes": [("cap", "stack", 0, None), ("cap", "line", 0, None)]},
    "lab06-5": {"log": "ch06/replay/lab06.jsonl", "criteria": None,
                "episodes": [("agentic", "obstacle", 0, None), ("agentic", "drop", 0, None)]},
    "lab09-2": {"log": "ch09/replay/lab09-2.jsonl", "criteria": "tray",
                "episodes": [("direct", "drop", 30, "lab09/tray/direct/drop/seed30"),
                             ("agentic", "drop", 30, "lab09/tray/agentic/drop/seed30")]},
}


def args_text(name, a):
    if name in ("move_to", "check_move"):
        return f"{name}(x={a.get('x', 0):.3f}, y={a.get('y', 0):.3f}, z={a.get('z', 0):.3f}, yaw={a.get('yaw_deg', 0):g})"
    if name == "finish":
        return f"finish(success={a.get('success')})"
    return f"{name}()"


class Narrator:
    """에피소드 하나 동안 annotate로 영상 표시를 채운다."""

    def __init__(self, backend, title):
        self.backend, self.title = backend, title
        self.ai_calls, self.tokens_in = 0, 0
        self.last = {}

    def show(self, call_text, understanding, hold_s=0.0, **extra):
        info = {"instruction": self.title, "call_text": call_text, "understanding": understanding,
                "ai_calls": self.ai_calls, "tokens": f"누적 {self.tokens_in:,}", **self.last, **extra}
        if hold_s:
            info["hold_s"] = hold_s
        self.backend.annotate(**info)

    def on_call(self, k, name, args, resp, out):  # AgentLoop.on_call
        if self.ai_calls != k + 1:  # 이 AI 호출을 처음 보면 호출 수·토큰을 더한다 (finish는 실행 전 단계가 없다)
            self.ai_calls = k + 1
            self.tokens_in += resp.input_tokens or 0
            self.last = {"latency_s": resp.latency_s}
        if out is None:  # 도구 실행 전: 모델이 고른 도구를 표시
            moving = name in ("move_to", "grasp", "release")
            self.show(args_text(name, args), f"AI 호출 {k + 1}: 직전 결과를 보고 다음 도구를 고름",
                      hold_s=0.0 if moving else 0.8)
            return
        if out.get("rejected_by_safety_guard"):
            v = "; ".join(x.get("message", "") for x in out.get("violations", []))
            self.show("Safety Guard 거절: " + args_text(name, args), v[:80] or "가드 거절", hold_s=1.5)
        elif name == "finish":
            self.show(args_text(name, args), "모델이 작업 종료를 선언 (성공 판정은 시뮬레이터 상태로 따로 함)", hold_s=1.5)


class RecordingBackend:
    """disturb를 가로채 교란 순간을 영상에 표시한다. 나머지는 원래 백엔드로 넘긴다."""

    def __init__(self, inner):
        self._inner, self.narrator = inner, None

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def disturb(self, kind, **kw):
        r = self._inner.disturb(kind, **kw)
        if self.narrator:
            self.narrator.show(DISTURB_KO.get(kind, kind), "모델은 이 교란을 미리 알지 못함", hold_s=1.5)
        return r


class DirectModel:
    """Direct Policy는 모델을 한 번만 부른다. 응답을 받은 직후 행동 목록을 영상에 표시한다."""

    def __init__(self, inner, narrator):
        self.inner, self.narrator, self.model = inner, narrator, inner.model

    def generate(self, req):
        resp = self.inner.generate(req)
        acts = [a for a in resp.parsed.actions if a.kind != "done"]
        self.narrator.ai_calls, self.narrator.tokens_in = 1, resp.input_tokens or 0
        self.narrator.last = {"latency_s": resp.latency_s}
        self.narrator.show(f"행동 {len(acts)}개를 한 번에 받음", "Direct Policy: 받은 행동 목록을 끝까지 실행 (중간 확인 없음)",
                           hold_s=1.5)
        return resp


def run_cap_episode(backend, model, task_id, seed, url):
    """03-4와 같은 순서: 지시 → 코드 한 번 생성 → 검사 → 샌드박스에서 바로 실행. 채점도 03-4의 기준."""
    from ch03.code_as_policy import INSTRUCTIONS, SPEC, TASKS, PolicyCode
    from harness.code_sandbox import check_code, run_code
    from models import ModelRequest
    _, text, check = next(t for t in TASKS if t[0] == task_id)
    backend.reset(seed=seed)
    nar = Narrator(backend, f"Code as Policy · seed {seed}")
    nar.show(f"지시: {text}", "모델이 프로그램을 한 번 만들고, 테스트 없이 바로 실행", hold_s=2.5)
    res = model.generate(ModelRequest(instructions=INSTRUCTIONS, prompt=f"{SPEC}\n\n# Instruction\n{text}",
                                      output_schema=PolicyCode, replay_key=f"lab03-4/{task_id}/seed{seed}"))
    code = res.parsed.code
    nar.ai_calls, nar.tokens_in, nar.last = 1, res.input_tokens or 0, {"latency_s": res.latency_s}
    problems = check_code(code)
    nar.show(f"생성된 코드 {len(code.splitlines())}줄 · 제약 검사 " + ("통과" if not problems else "거절"),
             f"지시: {text}", hold_s=2.0)
    nar.show("", f"지시: {text} (생성 코드 실행 중)")  # 이후 로봇 호출마다 이 설명이 함께 표시된다
    r = run_code(code, "http", seed, url=url, timeout_s=600, log_path=str(ROOT / "logs" / "lab03-4_video_actions.jsonl"))
    ok, note = check(r["start"], r["end"]) if "start" in r else (False, r.get("error", ""))
    ok = bool(ok and r.get("ok"))
    nar.show("결과: " + ("성공" if ok else "실패") + f" · {note}"[:60], "채점은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    return {"success": ok, "note": note, "lines": len(code.splitlines()), "api_calls": r.get("api_calls"),
            "input_tokens": res.input_tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lab", choices=list(LABS))
    ap.add_argument("--mode", choices=["replay", "auto"], default="replay")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--max-calls", type=int, default=30)
    args = ap.parse_args()

    spec = LABS[args.lab]
    load_dotenv(ROOT / ".env")
    inner = OpenAIAdapter() if args.mode == "auto" else None
    model = ReplayAdapter(inner, ROOT / spec["log"], mode=args.mode, model=None if inner else "gpt-6.2-astra")
    backend = RecordingBackend(make_backend("http", args.url))
    backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"{args.lab}_video_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    extra = {"task_criteria": CRITERIA[spec["criteria"]]} if spec["criteria"] else None
    instructions = build(CONDITIONS["E"], extra) if extra else build(CONDITIONS["E"])

    for policy, scenario, seed, key in spec["episodes"]:
        if policy == "cap":
            t0 = time.perf_counter()
            rec = run_cap_episode(backend, model, scenario, seed, args.url)
            print(json.dumps({"lab": args.lab, "task": scenario, "seed": seed, **rec,
                              "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
            backend.home()
            continue
        backend.reset(seed=seed)
        title = f"{policy.capitalize()} · {scenario} ({SCENARIO_KO[scenario]}) · seed {seed}"
        nar = Narrator(backend, title)
        backend.narrator = nar
        nar.show("에피소드 시작", f"과제: {TASK}", hold_s=2.0)
        t0 = time.perf_counter()
        if policy == "direct":
            rec = run_direct(robot, backend, DirectModel(model, nar), scenario, seed,
                             instructions + "\n" + CHUNK_ACTIONS, key=key)
        else:
            rec = run_agentic(robot, backend, model, scenario, seed, instructions, args.max_calls, clock,
                              key=key, on_call=nar.on_call)
        end = backend.get_state()
        ev = evaluate_block(asdict(end), "red_block")
        ok = bool(ev["on_tray"]) and not end.holding
        nar.show("결과: " + ("성공 (블록이 트레이 안)" if ok else "실패 (블록이 트레이 밖)"),
                 "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
        backend.narrator = None
        print(json.dumps({"lab": args.lab, "policy": policy, "scenario": scenario, "seed": seed, "success": ok,
                          "model_calls": rec["model_calls"], "input_tokens": rec["input_tokens"],
                          "actions": rec["actions"], "guard_rejections": rec["guard_rejections"],
                          "disturbance": rec["disturbance"], "wall_s": round(time.perf_counter() - t0, 1)},
                         ensure_ascii=False), flush=True)
        backend.home()
    backend.get_state()  # 녹화 서버는 다음 명령 전까지 프레임을 계속 저장하므로, 상태 조회로 녹화를 멈춘다


if __name__ == "__main__":
    main()
