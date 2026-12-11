"""실습 영상 녹화 (lab03-4, lab05-4, lab06-1, lab06-5, lab07-2~4, lab09-2~5, lab10-1~3). lab04-1·2는 ch04/direct_policy.py로 녹화.

녹화 모드로 띄운 Robot API 서버(RECORD=1 ./run.sh robot_server.py)에 대고 실행합니다.
모델 응답은 책에 실린 기록을 재생하고(--mode replay, API 비용 0), 로봇은 Isaac Sim에서 실제로 움직입니다.
도구 호출마다 서버에 annotate를 보내 영상의 02 Agent Decision 칸에 AI 판단을 표시합니다.

    python tools/record_lab.py lab06-5      # Agentic: 벽 출현(obstacle seed 0) → 블록 떨어뜨림(drop seed 0)
    python tools/record_lab.py lab06-1      # 교란 없음 seed 1: Direct → Agentic (Safety Guard 거절 후 높이 바꿈)
    python tools/record_lab.py lab07-2      # Skill 검증 obstacle seed 1: v1(거절) → v2(승인), 모델 호출 없음
    python tools/record_lab.py lab07-3      # 초록 블록 obstacle seed 10: Agentic → Ontology → Hybrid
    python tools/record_lab.py lab09-2      # drop seed 30: Direct → Agentic
    python tools/record_lab.py lab09-3      # drop: Qwen3.8-27B(seed 30) → gpt-5.6-luna(seed 32) → Qwen3.5-9B(seed 31)
    python tools/record_lab.py lab09-4      # drop seed 30: Skill 재사용 → 도구 결과 요약(history window 3)
    python tools/record_lab.py lab09-5      # 쌓기(stack) seed 30: Agentic → Skill-based
    python tools/record_lab.py lab03-4      # Code as Policy: 쌓기(stack seed 0) → 한 줄 세우기(line seed 0, 실패 사례)
    python tools/record_lab.py lab05-4      # 트레이 seed 1: 조건 A(로봇 이름만) → 조건 F(+경험 교훈)
    python tools/record_lab.py lab07-4      # 작업 흐름 ep21(moved, 노랑, seed 41): static → accumulating(경험 21건)
    python tools/record_lab.py lab10-1      # 조합 규칙 seed 2: 규칙 프로그램 → Agentic
    python tools/record_lab.py lab10-2      # 크기 순 쌓기 drop seed 1: Direct → Agentic
    python tools/record_lab.py lab10-3      # 공을 트레이에 seed 4: Direct → Agentic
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
    "lab05-4": {"log": "ch05/replay/lab05-4.jsonl", "criteria": None,
                "episodes": [("ablation", "A", 1, None), ("ablation", "F", 1, None)]},
    "lab07-4": {"log": "ch07/replay/lab07-4.jsonl", "criteria": None,
                "episodes": [("stream07", "static", 21, None), ("stream07", "accumulating", 21, None)]},
    "lab06-5": {"log": "ch06/replay/lab06.jsonl", "criteria": None,
                "episodes": [("agentic", "obstacle", 0, None), ("agentic", "drop", 0, None)]},
    "lab06-1": {"log": "ch06/replay/lab06.jsonl", "criteria": None,
                "episodes": [("direct", "normal", 1, None), ("agentic", "normal", 1, None)]},
    # 07-2: 모델 호출 없이 Skill 후보만 실행하는 시뮬레이션 검증 ("skillval", (Skill 키, 시나리오), seed, None)
    "lab07-2": {"log": None, "criteria": None,
                "episodes": [("skillval", ("place_cube_on_surface_v1", "obstacle"), 1, None),
                             ("skillval", ("place_cube_on_surface_v2", "obstacle"), 1, None)]},
    # 07-3: ch07/compare.py와 같은 조건·같은 replay key ("ch07", (조건, 물체, 시나리오), seed, None)
    "lab07-3": {"log": "ch07/replay/lab07.jsonl", "criteria": None,
                "episodes": [("ch07", ("agentic", "green_block", "obstacle"), 10, None),
                             ("ch07", ("ontology", "green_block", "obstacle"), 10, None),
                             ("ch07", ("hybrid", "green_block", "obstacle"), 10, None)]},
    "lab09-2": {"log": "ch09/replay/lab09-2.jsonl", "criteria": "tray",
                "episodes": [("direct", "drop", 30, "lab09/tray/direct/drop/seed30"),
                             ("agentic", "drop", 30, "lab09/tray/agentic/drop/seed30")]},
    # 09-3~09-5: ("ch09", {방식·과제·시나리오·기록 파일·모델 ...}, seed, None). compare_all.py와 같은 replay key
    "lab09-3": {"log": None, "criteria": None,
                "episodes": [("ch09", {"method": "agentic", "task": "tray", "scenario": "drop", "model": "Qwen/Qwen3.8-27B-FP8",
                                       "log": "ch09/replay/lab09-3_27b.jsonl", "label": "Qwen3.8-27B-FP8 (로컬)"}, 30, None),
                             ("ch09", {"method": "agentic", "task": "tray", "scenario": "drop", "model": "gpt-5.6-luna",
                                       "log": "ch09/replay/lab09-3.jsonl", "label": "gpt-5.6-luna"}, 32, None),
                             ("ch09", {"method": "agentic", "task": "tray", "scenario": "drop", "model": "Qwen/Qwen3.5-9B",
                                       "log": "ch09/replay/lab09-3_9b.jsonl", "label": "Qwen3.5-9B FP8 (로컬)"}, 31, None)]},
    "lab09-4": {"log": None, "criteria": None,
                "episodes": [("ch09", {"method": "skill", "task": "tray", "scenario": "drop", "model": "gpt-6.2-astra",
                                       "log": "ch09/replay/lab09-2.jsonl", "label": "① Skill 재사용"}, 30, None),
                             ("ch09", {"method": "agentic", "task": "tray", "scenario": "drop", "model": "gpt-6.2-astra",
                                       "log": "ch09/replay/lab09-4_window.jsonl", "history_window": 3,
                                       "label": "② 오래된 도구 결과 요약 (최근 3개만 원문)"}, 30, None)]},
    "lab09-5": {"log": None, "criteria": None,
                "episodes": [("ch09", {"method": "agentic", "task": "stack", "scenario": "normal", "model": "gpt-6.2-astra",
                                       "log": "ch09/replay/lab09-5.jsonl", "label": "Agentic"}, 30, None),
                             ("ch09", {"method": "skill", "task": "stack", "scenario": "normal", "model": "gpt-6.2-astra",
                                       "log": "ch09/replay/lab09-5.jsonl", "label": "Skill-based (트레이용 Skill을 쌓기에 재사용)"}, 30, None)]},
    "lab10-1": {"log": "ch10/replay/lab10-1.jsonl", "criteria": None,
                "episodes": [("ch10", ("sort", "combo", "traditional", "normal"), 2, None),
                             ("ch10", ("sort", "combo", "agentic", "normal"), 2, None)]},
    "lab10-2": {"log": "ch10/replay/lab10-2.jsonl", "criteria": None,
                "episodes": [("ch10", ("tower", "tower", "direct", "drop"), 1, None),
                             ("ch10", ("tower", "tower", "agentic", "drop"), 1, None)]},
    "lab10-3": {"log": "ch10/replay/lab10-3.jsonl", "criteria": None,
                "episodes": [("ch10", ("zeroshot", "ball", "direct", "normal"), 4, None),
                             ("ch10", ("zeroshot", "ball", "agentic", "normal"), 4, None)]},
}


def run_ch10_episode(backend, robot, model, project, task, method, scenario, seed, clock):
    """10장 프로젝트 에피소드 하나 (ch10/projects.py와 같은 코드, 같은 replay key)."""
    from ch10.projects import PROJECTS, run_episode, task_text
    scene, *_, max_calls = PROJECTS[project]
    backend.reset(seed=seed, scene=scene)
    label = {"traditional": "규칙 프로그램", "direct": "Direct", "agentic": "Agentic"}[method]
    extra = {"drop": " · 교란: 옮기던 블록을 떨어뜨림", "normal": ""}[scenario]
    nar = Narrator(backend, f"{label} · {task_text(project, task)}{extra} · seed {seed}")
    backend.narrator = nar
    intro = {"traditional": "사람이 짠 규칙 함수로 트레이를 고른다 (AI 호출 0)",
             "direct": "모델을 한 번 불러 행동 목록 전체를 받고 끝까지 실행",
             "agentic": "도구를 하나씩 부르며 결과를 확인 (Safety Guard 통과 필요)"}[method]
    nar.show(f"지시: {task_text(project, task)}", intro, hold_s=2.5)

    def on_trad(name, info, tray):
        nar.show(f"{name} ({info['color']} {info['shape']}) → {tray}", "규칙 함수가 고른 트레이 (AI 호출 0)")

    m = DirectModel(model, nar) if method == "direct" else model
    rec = run_episode(project, task, method, scenario, seed, robot, backend, m, max_calls, clock,
                      on_call=nar.on_call, on_traditional=on_trad)
    nar.show("결과: " + ("성공" if rec["success"] else "실패") + f" · {rec['judge_note']}"[:70],
             "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    backend.narrator = None
    return {k: rec.get(k) for k in ("success", "judge_note", "model_calls", "input_tokens", "actions",
                                    "guard_rejections", "disturbance")}


CH07_KO = {"agentic": "Agentic (지식 없음)", "ontology": "Ontology (그래프에서 필요한 지식만)",
           "hybrid": "Hybrid (Ontology + Skill)", "prompt": "Prompt (지식 전체)", "skill": "Skill"}


def run_skillval_episode(backend, robot, skill_key, scenario, seed):
    """07-2 시뮬레이션 검증 한 번: 모델을 부르지 않고 Skill 후보 코드만 실행한다 (ch07/make_skill.py validate와 같음)."""
    from ch06.agentic_policy import Disturber
    from ch07.make_skill import TRAY_ARGS
    from harness.skill_registry import SkillRegistry, run_skill_code
    reg = SkillRegistry(str(ROOT / "ch07" / "skills" / "http"))
    meta = reg.index.get(skill_key)
    status = {"approved": "승인됨", "rejected": "거절됨"}.get((meta or {}).get("status"), "")
    backend.reset(seed=seed)
    nar = Narrator(backend, f"Skill 검증 · {skill_key} ({status}) · {scenario} ({SCENARIO_KO[scenario]}) · seed {seed}")
    backend.narrator = nar
    nar.show("시뮬레이션 검증: Skill 코드만 실행", "모델 호출 없음. 4 시나리오 × 3 seed를 모두 통과해야 등록", hold_s=2.5)
    nar.skill_note = "Skill 코드가 직접 낸 로봇 명령 (모델 호출 없음)"
    nar.show("Skill 실행 시작", nar.skill_note)
    dist = Disturber(backend, scenario, "red_block")
    res = run_skill_code(reg.code(skill_key), robot, {"object": "red_block", **TRAY_ARGS}, after_action=dist)
    nar.skill_note = None
    end = backend.get_state()
    ok = bool(evaluate_block(asdict(end), "red_block")["on_tray"]) and not end.holding
    nar.show(f"Skill 종료: ok={res['ok']} · {res['message']}"[:70], "Skill이 돌려준 결과", hold_s=2.0)
    nar.show("결과: " + ("성공 (블록이 트레이 안)" if ok else "실패 (블록이 트레이 밖)"),
             "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    backend.narrator = None
    return {"success": ok, "skill_ok": res["ok"], "message": res["message"], "robot_calls": res["robot_calls"],
            "disturbance": dist.event}


def run_ch07_episode(backend, robot, model, cond, obj, scenario, seed, clock, max_calls):
    """07-3 비교 한 에피소드 (ch07/compare.py episode를 그대로 부른다)."""
    from ch07.compare import episode, task_text
    from harness.memory import MemoryManager
    from harness.skill_registry import SkillRegistry
    memory = MemoryManager(str(ROOT / "ch07" / "memory" / "experiences.jsonl")) if cond != "agentic" else None
    registry = SkillRegistry(str(ROOT / "ch07" / "skills" / "http")) if cond in ("skill", "hybrid") else None
    nar = Narrator(backend, f"{CH07_KO.get(cond, cond)} · {scenario} ({SCENARIO_KO[scenario]}) · seed {seed}", watch=obj)
    backend.narrator = nar
    backend.reset(seed=seed)
    intro = {"agentic": "6장 Agentic 그대로: 경험·Skill 정보 없음",
             "ontology": "지식 그래프에서 이 과제에 필요한 제약·경험만 꺼내 지시문에 넣음",
             "hybrid": "Ontology 지식 + 검증된 Skill(run_skill) 도구"}.get(cond, cond)
    nar.show(f"과제: {task_text(obj)}", intro, hold_s=2.5)
    rec = episode(cond, robot, backend, model, scenario, seed, obj, max_calls, clock, memory, registry,
                  on_call=nar.on_call)
    nar.show("결과: " + ("성공" if rec["success"] else "실패"), "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    backend.narrator = None
    return {k: rec.get(k) for k in ("success", "model_calls", "input_tokens", "guard_rejections", "skill_calls",
                                    "disturbance", "instructions_chars")}


def run_ch09_episode(backend, robot, ep, seed, clock, max_calls, mode):
    """09장 에피소드 하나 (ch09/compare_all.py와 같은 코드, 같은 replay key). 모델과 기록 파일은 에피소드마다 다르다."""
    from ch09.compare_all import TASKS, judge
    method, task, scenario = ep["method"], ep["task"], ep["scenario"]
    model = ReplayAdapter(None, ROOT / ep["log"], mode="replay", model=ep["model"])
    instructions = build(CONDITIONS["E"], {"task_criteria": CRITERIA[task]})
    key = f"lab09/{task}/{method}/{scenario}/seed{seed}"
    backend.reset(seed=seed)
    start = backend.get_state()
    nar = Narrator(backend, f"{ep['label']} · {method} · {scenario} ({SCENARIO_KO[scenario]}) · seed {seed}")
    backend.narrator = nar
    intro = {"direct": "모델을 한 번 불러 행동 목록 전체를 받고 끝까지 실행",
             "agentic": "도구를 하나씩 부르며 결과를 확인 (Safety Guard 통과 필요)",
             "skill": "Agentic + 검증된 Skill(run_skill) 도구"}[method]
    nar.show(f"과제: {TASKS[task]} · 모델 {ep['model'].split('/')[-1]}", intro, hold_s=2.5)
    if method == "direct":
        rec = run_direct(robot, backend, DirectModel(model, nar), scenario, seed, instructions + "\n" + CHUNK_ACTIONS,
                         key=key, task=TASKS[task])
    else:
        instr, tools, runner = instructions, [], None
        if method == "skill":
            from harness.skill_registry import SkillRegistry
            registry = SkillRegistry(str(ROOT / "ch07" / "skills" / "http"))
            runner = registry.runner(robot, backend)
            tools = [runner.tool()]
            instr = instructions + "\n" + registry.describe()
        rec = run_agentic(robot, backend, model, scenario, seed, instr, max_calls, clock, task=TASKS[task], key=key,
                          extra_tools=tools, on_runner=runner, history_window=ep.get("history_window"),
                          on_call=nar.on_call)
    end = backend.get_state()
    ok, note = judge(task, asdict(start), asdict(end))
    nar.show("결과: " + ("성공" if ok else "실패") + f" · {note}"[:70], "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    backend.narrator = None
    return {"success": ok, "judge_note": note, "model_calls": rec["model_calls"], "input_tokens": rec["input_tokens"],
            "actions": rec.get("primitive_actions", rec.get("actions")), "guard_rejections": rec["guard_rejections"],
            "disturbance": rec.get("disturbance")}


def args_text(name, a):
    if name in ("move_to", "check_move"):
        return f"{name}(x={a.get('x', 0):.3f}, y={a.get('y', 0):.3f}, z={a.get('z', 0):.3f}, yaw={a.get('yaw_deg', 0):g})"
    if name == "finish":
        return f"finish(success={a.get('success')})"
    if name == "run_skill":  # 07-2 Skill: 이름과 대상 물체
        rest = ", ".join(f"{k}={v}" for k, v in a.items() if k != "name")
        return f"run_skill({a.get('name')}{', ' + rest if rest else ''})"[:90]
    return f"{name}()"


class Narrator:
    """에피소드 하나 동안 annotate로 영상 표시를 채운다."""

    def __init__(self, backend, title, watch=None):
        self.backend, self.title = backend, title
        self.watch = watch  # 영상 Metrics에 높이를 표시할 물체 (None이면 서버 기본값)
        self.ai_calls, self.tokens_in = 0, 0
        self.last = {}
        self.skill_note = None  # Skill 실행 중이면 그 안의 로봇 명령에 붙일 설명

    def show(self, call_text, understanding, hold_s=0.0, **extra):
        info = {"instruction": self.title, "call_text": call_text, "understanding": understanding,
                "ai_calls": self.ai_calls, "tokens": f"누적 {self.tokens_in:,}", **self.last, **extra}
        if hold_s:
            info["hold_s"] = hold_s
        if self.watch:
            info["watch"] = self.watch
        if hasattr(self.backend, "annotate"):  # 가짜 로봇(--backend fake)으로 미리 확인할 때는 표시 없음
            self.backend.annotate(**info)

    def on_call(self, k, name, args, resp, out):  # AgentLoop.on_call
        if self.ai_calls != k + 1:  # 이 AI 호출을 처음 보면 호출 수·토큰을 더한다 (finish는 실행 전 단계가 없다)
            self.ai_calls = k + 1
            self.tokens_in += resp.input_tokens or 0
            self.last = {"latency_s": resp.latency_s}
        if out is None:  # 도구 실행 전: 모델이 고른 도구를 표시
            if name == "run_skill":  # Skill 안의 로봇 명령은 모델이 아니라 Skill 코드가 낸다
                self.show(args_text(name, args), f"AI 호출 {k + 1}: 검증된 Skill 하나를 부름", hold_s=1.5)
                self.skill_note = "Skill 코드가 직접 낸 로봇 명령 (이 동안 모델 호출 없음)"
                self.show("Skill 실행 시작", self.skill_note)
                return
            moving = name in ("move_to", "grasp", "release")
            self.show(args_text(name, args), f"AI 호출 {k + 1}: 직전 결과를 보고 다음 도구를 고름",
                      hold_s=0.0 if moving else 0.8)
            return
        if name == "run_skill":
            self.skill_note = None
            self.show(f"Skill 종료: ok={out.get('ok')}", (out.get("message") or "")[:80], hold_s=1.5)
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
            if self.narrator.skill_note:  # Skill 실행 중의 교란: 이어지는 복구 동작은 Skill 코드가 한다
                self.narrator.show("Skill이 상태를 다시 읽고 처리", self.narrator.skill_note)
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


def run_ablation_episode(backend, robot, model, cond, seed):
    """05-4와 같은 순서: 조건별 지시문 + 상태 → EE Action Chunk 한 번 → 끝까지 실행. 트레이 과제."""
    from pydantic import BaseModel  # noqa: F401
    from ch04.direct_policy import ChunkOut, execute
    from ch05.ablation import ACTIONS, TASK as TRAY_TASK, Lessons, state_text
    from harness.context_manager import approx_tokens
    from models import ModelRequest
    extra = {}
    if cond == "F":  # 교훈은 05-4 실측 때 요약한 것을 재생한다 (replay_key가 같으면 같은 응답)
        les = model.generate(ModelRequest(
            instructions="You review robot pick-and-place executions and write lessons for the next attempts.",
            prompt="(replay)", output_schema=Lessons, replay_key="lab05-4/F/lessons"))
        extra["experience"] = "Lessons from past executions of this task:\n" + "\n".join(f"- {x}" for x in les.parsed.lessons)
    instructions = build(CONDITIONS[cond], extra) + "\n" + ACTIONS
    blocks = {"A": "로봇 이름만", "F": "로봇 이름 + 좌표계 + 작업 영역 + 물체 크기 + 성공 기준 + 경험 교훈 4개"}
    backend.reset(seed=seed)
    nar = Narrator(backend, f"조건 {cond} · 트레이 과제 · seed {seed}")
    nar.show(f"지시문: {blocks.get(cond, cond)} (약 {approx_tokens(instructions)}토큰)",
             "로봇 상태와 물체 위치는 모든 조건에서 같다. 다른 것은 지시문의 배경 지식뿐", hold_s=3.0)
    st = robot.get_state()
    res = DirectModel(model, nar).generate(ModelRequest(
        instructions=instructions, prompt=f"Task: {TRAY_TASK}\nState:\n{state_text(st)}",
        output_schema=ChunkOut, replay_key=f"lab05-4/{cond}/seed{seed}"))
    n_fail = 0
    for a in res.parsed.actions:
        if a.kind == "done":
            break
        r = execute(robot, a)
        if not r.get("ok", False):
            n_fail += 1
            nar.show("이동이 목표에 못 미쳐 멈춤", (r.get("message") or "")[:80] + " — 계획은 그대로 이어서 실행", hold_s=1.5)
    end = robot.get_state()
    ok = bool(evaluate_block(end, "red_block")["on_tray"]) and not end["holding"]
    nar.show("결과: " + ("성공" if ok else "실패") + f" · 도착 못 한 이동 {n_fail}회", "판정은 끝난 뒤 시뮬레이터 상태로만 함",
             hold_s=3.0)
    return {"success": ok, "failed_moves": n_fail, "input_tokens": res.input_tokens,
            "instruction_tokens": approx_tokens(instructions)}


def run_stream_episode(backend, robot, model, agent, ep, clock, max_calls):
    """07-4의 작업 흐름 중 ep번째 작업. accumulating은 0~ep-1번 실측 기록으로 Memory를 채운 뒤 실행한다."""
    from ch07.accumulate import stream
    from ch07.compare import COLORS, task_text
    from harness.memory import MemoryManager, to_experience
    _, scenario, obj, seed = stream(ep + 1)[ep]
    task = task_text(obj)
    extra, n_mem, retrieved = {}, 0, []
    cond = "agentic"
    if agent == "accumulating":
        cond = "memory"  # 07-4에서는 Skill이 승인되지 않아 끝까지 memory 조건이었다
        trace = ROOT / "ch07" / "replay" / "lab07-4_trace" / "accumulating_episodes.jsonl"
        recs = [json.loads(x) for x in trace.read_text(encoding="utf-8").splitlines() if x.strip()]
        mem = MemoryManager(":memory:")
        for r in recs[:ep]:
            mem.add(to_experience(r, source="lab07-4"))
        n_mem = len(mem)
        retrieved = mem.search(task, obj=obj, k=3)
        if retrieved:
            extra["experience"] = mem.format_for_prompt(retrieved)
    names = CONDITIONS["E"] + (["experience"] if "experience" in extra else [])
    instructions = build(names, extra)
    backend.reset(seed=seed)
    nar = Narrator(backend, f"{agent} · ep{ep} {scenario} ({SCENARIO_KO[scenario]}) · {COLORS[obj]} 블록 · seed {seed}")
    backend.narrator = nar
    if agent == "accumulating":
        found = ", ".join(f"{r['id'].split('/')[-2]} {'성공' if r['success'] else '실패'}" for r in retrieved)
        nar.show(f"Memory 경험 {n_mem}건 중 {len(retrieved)}건을 찾아 지시문에 붙임", f"찾은 경험: {found}", hold_s=3.0)
    else:
        nar.show("경험 없이 시작 (6장 Agentic Policy 그대로)", f"과제: {task}", hold_s=3.0)
    rec = run_agentic(robot, backend, model, scenario, seed, instructions, max_calls, clock, task=task, obj=obj,
                      key=f"lab07-4/{agent}/{cond}/{obj}/{scenario}/seed{seed}", on_call=nar.on_call)
    end = backend.get_state()
    ok = bool(evaluate_block(asdict(end), obj)["on_tray"]) and not end.holding
    nar.show("결과: " + ("성공" if ok else "실패") + f" · AI 호출 {rec['model_calls']}회 · 가드 거절 {rec['guard_rejections']}회",
             "판정은 끝난 뒤 시뮬레이터 상태로만 함", hold_s=3.0)
    backend.narrator = None
    return {"agent": agent, "episode": ep, "scenario": scenario, "object": obj, "seed": seed, "success": ok,
            "model_calls": rec["model_calls"], "input_tokens": rec["input_tokens"],
            "guard_rejections": rec["guard_rejections"], "memory": n_mem, "retrieved": [r["id"] for r in retrieved]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lab", choices=list(LABS))
    ap.add_argument("--mode", choices=["replay", "auto"], default="replay")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--backend", choices=["http", "fake"], default="http", help="fake: 녹화 전에 기록 재생이 되는지 확인")
    ap.add_argument("--max-calls", type=int, default=30)
    args = ap.parse_args()

    spec = LABS[args.lab]
    load_dotenv(ROOT / ".env")
    inner = OpenAIAdapter() if args.mode == "auto" else None
    model = (ReplayAdapter(inner, ROOT / spec["log"], mode=args.mode, model=None if inner else "gpt-6.2-astra")
             if spec["log"] else None)  # 09-3~09-5는 에피소드마다 모델·기록 파일을 따로 연다
    backend = RecordingBackend(make_backend(args.backend, args.url))
    if args.backend == "http":
        backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"{args.lab}_video_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    extra = {"task_criteria": CRITERIA[spec["criteria"]]} if spec["criteria"] else None
    instructions = build(CONDITIONS["E"], extra) if extra else build(CONDITIONS["E"])

    for policy, scenario, seed, key in spec["episodes"]:
        if policy in ("skillval", "ch07"):
            t0 = time.perf_counter()
            if policy == "skillval":
                rec = run_skillval_episode(backend, robot, *scenario, seed)
            else:
                rec = run_ch07_episode(backend, robot, model, *scenario, seed, clock, args.max_calls)
            print(json.dumps({"lab": args.lab, "case": list(scenario), "seed": seed, **rec,
                              "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
            backend.home()
            continue
        if policy == "ch09":
            t0 = time.perf_counter()
            rec = run_ch09_episode(backend, robot, scenario, seed, clock, args.max_calls, args.mode)
            print(json.dumps({"lab": args.lab, "case": {k: v for k, v in scenario.items() if k != "label"}, "seed": seed,
                              **rec, "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
            backend.home()
            continue
        if policy == "ch10":  # ("ch10", (프로젝트, 작업, 방식, 시나리오), seed, None)
            t0 = time.perf_counter()
            rec = run_ch10_episode(backend, robot, model, *scenario, seed, clock)
            print(json.dumps({"lab": args.lab, "case": list(scenario), "seed": seed, **rec,
                              "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
            backend.home()
            continue
        if policy in ("ablation", "stream07"):
            t0 = time.perf_counter()
            if policy == "ablation":
                rec = run_ablation_episode(backend, robot, model, scenario, seed)
            else:
                rec = run_stream_episode(backend, robot, model, scenario, seed, clock, args.max_calls)
            print(json.dumps({"lab": args.lab, "case": scenario, "seed": seed, **rec,
                              "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
            backend.home()
            continue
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
