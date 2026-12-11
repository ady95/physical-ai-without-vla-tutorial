"""10장. 지금까지 만든 정책을 새 장면·새 작업에 그대로 적용하는 프로젝트 (lab10-1, lab10-2, lab10-3).

    python ch10/projects.py --project sort --mode replay                       # 기록된 응답 + 가짜 로봇
    python ch10/projects.py --project sort --mode record --backend http        # 실제 모델 + Isaac Sim (10-1)
    python ch10/projects.py --project tower --mode record --backend http       # 10-2
    python ch10/projects.py --project zeroshot --mode record --backend http    # 10-3

프로젝트 (--project)
  sort     : 10-1 물체 분류. 빨강·파랑 정육면체와 원기둥 4개를 흰·검은 트레이에 나눠 넣는다.
             규칙(--tasks): color(색), shape(모양), combo(새 조합 규칙)
  tower    : 10-2 크기가 다른 정육면체 3개를 큰 것부터 쌓는다. 시나리오: normal, drop(두 번째 블록을 옮기다 떨어뜨림)
  zeroshot : 10-3 앞 장에 없던 물체(세운 캔, 긴 막대, 공)와 작업. 작업(--tasks): can, stick, ball, ball_on_can

방식 (--methods)
  traditional : 사람이 짠 규칙 프로그램 (sort만). 규칙이 바뀌면 사람이 코드의 규칙 함수를 고친다
  direct      : 06장 Direct Policy. 처음 한 번 행동 목록을 받고 끝까지 실행
  agentic     : 06장 Agentic Policy. 도구 호출 루프 + Safety Guard

정책 코드는 6~9장 그대로이고, 바뀐 것은 장면과 상태에 들어가는 물체 정보(모양·크기·색·기울기)뿐이다.
물체 좌표는 시뮬레이터의 정확한 값(GT)이다. 성공은 끝난 뒤의 시뮬레이터 상태로만 판정한다.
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

from backends.scene_spec import SCENES  # noqa: E402
from ch03.pick_place import safe_z_for  # noqa: E402
from ch04.direct_policy import ChunkOut, call_text, execute  # noqa: E402
from ch05.ablation import ACTIONS as CHUNK_ACTIONS  # noqa: E402
from ch06.agentic_policy import make_backend  # noqa: E402
from harness.agent import AgentLoop  # noqa: E402
from harness.context_manager import CONDITIONS, build  # noqa: E402
from harness.safety_guard import SafetyGuard  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

# 05장 object_geometry 블록(5cm 정육면체 설명)을 이 장면들에 맞게 바꾼 것. 다른 블록은 그대로 쓴다
GEOMETRY = ("Each object in the state has `shape` (cube, cylinder, box or sphere), `size_m` (its extent [x, y, z] in "
            "meters in its own frame), `color`, and `tilt_deg` (how far its own up axis leans from vertical; not given "
            "for spheres). An object's `position_m` is the center of its extent, so its top is size_m[2] / 2 above the "
            "center. `yaw_deg` is the rotation of the object's own x axis about the vertical axis: a cube looks the same "
            "every 90 degrees, a box every 180 degrees; cylinders and spheres report 0. Trays are fixed thin plates: "
            "`position_m` is the plate center and `size_m` its extent, so the top surface is at position z + size z / 2.")
_JUDGED = "Success is judged from the simulator after the episode: "
_FREE = " Nothing may be held by the gripper at the end."

SORT_RULES = {  # 규칙 이름: (지시문, 물체 정보 → 트레이 이름)
    "color": ("빨간 물체는 흰 트레이에, 파란 물체는 검은 트레이에 넣어.",
              lambda i: "white_tray" if i["color"] == "red" else "black_tray"),
    "shape": ("정육면체는 흰 트레이에, 원기둥은 검은 트레이에 넣어.",
              lambda i: "white_tray" if i["shape"] == "cube" else "black_tray"),
    "combo": ("빨간 원기둥만 검은 트레이에 넣고, 나머지는 모두 흰 트레이에 넣어.",
              lambda i: "black_tray" if (i["color"], i["shape"]) == ("red", "cylinder") else "white_tray"),
}
SORT_CRITERIA = _JUDGED + ("every object must rest upright inside its tray (its center within 0.06 m of the tray center "
                           "in x and y, standing on the tray surface, not on another object).") + _FREE
TOWER_TASK = "블록 세 개를 큰 것부터 차례로 쌓아 탑을 만들어. 가장 큰 블록이 맨 아래, 가장 작은 블록이 맨 위다."
TOWER_CRITERIA = _JUDGED + ("the middle-sized block must rest on the largest block and the smallest block on the "
                            "middle-sized block (each center within 0.02 m in x and y of the block below, resting on its "
                            "top face, upright). The largest block may stay where it is or be moved.") + _FREE
ZEROSHOT = {  # 작업 이름: (지시문, 성공 기준)
    "can": ("캔을 쓰러뜨리지 말고 파란 트레이에 넣어.",
            _JUDGED + "the can must stand upright (tilt under 15 degrees) on the tray with its center within 0.07 m of "
            "the tray center in x and y." + _FREE),
    "stick": ("막대를 파란 트레이에 넣어.",
              _JUDGED + "the whole stick must lie flat on the tray: all four corners of its footprint within the tray "
              "edges." + _FREE),
    "ball": ("공을 파란 트레이에 넣어.",
             _JUDGED + "the ball must rest on the tray with its center within 0.075 m of the tray center in x and y." + _FREE),
    "ball_on_can": ("공을 캔 위에 올려.",
                    _JUDGED + "the ball must rest on the top of the upright can (ball center within 0.02 m of the can "
                    "axis in x and y, resting on the can's top face). The can may stay where it is." + _FREE),
}
PROJECTS = {  # 프로젝트: (장면, 작업 목록, 기본 방식, 기본 시나리오, 모델 호출 한도)
    "sort": ("sort", list(SORT_RULES), "traditional,direct,agentic", "normal", 60),
    "tower": ("tower", ["tower"], "direct,agentic", "normal,drop", 40),
    "zeroshot": ("novel", list(ZEROSHOT), "direct,agentic", "normal", 30),
}
LAB = {"sort": "lab10-1", "tower": "lab10-2", "zeroshot": "lab10-3"}


def task_text(project, task):
    return {"sort": lambda: SORT_RULES[task][0], "tower": lambda: TOWER_TASK, "zeroshot": lambda: ZEROSHOT[task][0]}[project]()


def criteria(project, task):
    return {"sort": SORT_CRITERIA, "tower": TOWER_CRITERIA}.get(project) or ZEROSHOT[task][1]


def fixed_objects(scene):
    """모델에게 보여 줄 고정 물체(트레이)."""
    return {n: {"position_m": list(t["position"]), "size_m": list(t["size"]), "color": t["color"]}
            for n, t in SCENES[scene]["trays"].items()}


def state_text(st: dict, fixed: dict) -> str:
    """Direct Policy에 줄 상태. Agentic의 get_state 결과와 같은 내용이다."""
    s = {k: st[k] for k in ("tcp_position_m", "tcp_yaw_deg", "gripper_width_m", "holding")}
    s["objects"] = {n: {"position_m": [round(v, 4) for v in p], "yaw_deg": st["objects_yaw_deg"].get(n),
                        **st["objects_info"].get(n, {})} for n, p in st["objects"].items()}
    s["objects"].update(fixed)
    return json.dumps(s, ensure_ascii=False)


# ------------------------------------------------------------------ 판정 (Task Evaluator)
def _rest_ok(z, expected, tol=0.01):
    return abs(z - expected) <= tol


def judge(project, task, scene, start, end) -> tuple[bool, str, dict]:
    """끝난 뒤 시뮬레이터 상태로만 판정한다. (성공 여부, 한 줄 설명, 물체별 세부)."""
    objs, info = end["objects"], end["objects_info"]
    trays = SCENES[scene]["trays"]
    tilt = lambda n: info[n].get("tilt_deg", 0.0)  # noqa: E731
    holding = end["holding"]
    detail = {}
    if project == "sort":
        rule = SORT_RULES[task][1]
        for n, p in objs.items():
            want = rule(info[n])
            t = trays[want]
            top = t["position"][2] + t["size"][2] / 2
            inside = all(abs(p[k] - t["position"][k]) <= 0.06 for k in (0, 1))
            ok = inside and _rest_ok(p[2], top + info[n]["size_m"][2] / 2) and tilt(n) < 15
            where = next((tn for tn, tt in trays.items() if all(abs(p[k] - tt["position"][k]) <= tt["size"][k] / 2
                                                                 for k in (0, 1))), "floor")
            detail[n] = {"want": want, "at": where, "ok": ok}
        n_ok = sum(d["ok"] for d in detail.values())
        return n_ok == len(objs) and not holding, f"맞게 놓인 물체 {n_ok}/{len(objs)}", detail
    if project == "tower":
        order = sorted(objs, key=lambda n: -info[n]["size_m"][2])  # 큰 것부터
        notes, ok = [], True
        for below, above in zip(order, order[1:]):
            d = math.dist(objs[below][:2], objs[above][:2])
            want_z = objs[below][2] + info[below]["size_m"][2] / 2 + info[above]["size_m"][2] / 2
            good = d <= 0.02 and _rest_ok(objs[above][2], want_z) and tilt(above) < 10
            ok &= good
            notes.append(f"{above}→{below} 수평 {d * 100:.1f}cm 높이차 {(objs[above][2] - want_z) * 100:+.1f}cm")
            detail[above] = {"on": below, "xy_err_m": round(d, 4), "z_err_m": round(objs[above][2] - want_z, 4), "ok": good}
        return ok and not holding, " / ".join(notes), detail
    # zeroshot
    t = trays.get("blue_tray")
    top = t["position"][2] + t["size"][2] / 2
    if task == "can":
        p = objs["can"]
        dx, dy = (abs(p[k] - t["position"][k]) for k in (0, 1))
        ok = dx <= 0.07 and dy <= 0.07 and _rest_ok(p[2], top + 0.05) and tilt("can") < 15
        return ok and not holding, f"트레이 중심 {math.hypot(dx, dy) * 100:.1f}cm, 기울기 {tilt('can'):.0f}도", {}
    if task == "stick":
        p, yaw = objs["stick"], math.radians(end["objects_yaw_deg"]["stick"])
        L, W = info["stick"]["size_m"][0] / 2, info["stick"]["size_m"][1] / 2
        corners = [(p[0] + sx * L * math.cos(yaw) - sy * W * math.sin(yaw), p[1] + sx * L * math.sin(yaw) + sy * W * math.cos(yaw))
                   for sx in (-1, 1) for sy in (-1, 1)]
        out = max(max(abs(cx - t["position"][0]) - t["size"][0] / 2, abs(cy - t["position"][1]) - t["size"][1] / 2)
                  for cx, cy in corners)
        ok = out <= 0 and _rest_ok(p[2], top + info["stick"]["size_m"][2] / 2) and tilt("stick") < 15
        return ok and not holding, f"트레이 밖으로 나간 길이 {max(out, 0) * 100:.1f}cm, yaw {math.degrees(yaw):.0f}도, 높이 {p[2] * 100:.1f}cm", {}
    if task == "ball":
        p = objs["ball"]
        dx, dy = (abs(p[k] - t["position"][k]) for k in (0, 1))
        ok = dx <= 0.075 and dy <= 0.075 and _rest_ok(p[2], top + 0.025)
        return ok and not holding, f"공 위치 ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), 트레이 중심 {math.hypot(dx, dy) * 100:.1f}cm", {}
    b, c = objs["ball"], objs["can"]  # ball_on_can
    d = math.dist(b[:2], c[:2])
    want_z = c[2] + 0.05 + 0.025
    ok = d <= 0.02 and _rest_ok(b[2], want_z) and tilt("can") < 15
    return ok and not holding, f"공-캔 축 {d * 100:.1f}cm, 높이차 {(b[2] - want_z) * 100:+.1f}cm, 캔 기울기 {tilt('can'):.0f}도", {}


# ------------------------------------------------------------------ 교란 (10-2 drop)
class TowerDrop:
    """블록 하나가 이미 다른 블록 위에 놓인 뒤, 다음 블록을 들고 옮기는 도중 한 번 떨어뜨린다."""

    def __init__(self, backend, scenario):
        self.backend, self.scenario, self.fired, self.event, self.n_actions = backend, scenario, False, None, 0

    def __call__(self, name, r):
        self.n_actions += 1
        if self.fired or self.scenario != "drop" or name != "move_to" or not r.get("ok"):
            return
        s = r.get("state") or {}
        if not s.get("holding"):
            return
        objs, info = s["objects"], s["objects_info"]
        stacked = [n for n in objs if objs[n][2] > info[n]["size_m"][2] / 2 + 0.02]  # 바닥보다 2cm 넘게 높이 있는 물체
        held = min(objs, key=lambda n: math.dist(objs[n], s["tcp_position_m"]))
        if any(n != held for n in stacked) and objs[held][2] > 0.10:
            self.backend.disturb("drop")
            self.fired, self.event = True, {"after_action": self.n_actions, "dropped": held, "at_m": objs[held]}


# ------------------------------------------------------------------ 정책
def run_traditional(robot, backend, task, scene, on_step=None):
    """10-1 규칙 프로그램. 물체 정보를 읽어 규칙 함수로 트레이를 고르고, 트레이마다 2×2 칸에 차례로 놓는다."""
    rule = SORT_RULES[task][1]
    trays = SCENES[scene]["trays"]
    used = {n: 0 for n in trays}
    slots = [(-0.04, -0.04), (-0.04, 0.04), (0.04, -0.04), (0.04, 0.04)]
    notes, actions, failed = [], 0, 0

    def act(fn, *a):
        nonlocal actions, failed
        r = fn(*a)
        actions += 1
        failed += int(not r.get("ok", True))
        return r

    st = robot.get_state()
    for name in st["objects"]:
        info = st["objects_info"][name]
        tray = rule(info)
        if on_step:
            on_step(name, info, tray)
        x, y, _ = st["objects"][name]
        yaw = st["objects_yaw_deg"][name]
        h = info["size_m"][2]
        for attempt in range(2):
            z_up = safe_z_for(x, y, yaw)
            act(robot.move_to, x, y, z_up, yaw)
            act(robot.move_to, x, y, h / 2, yaw)
            g = act(robot.grasp)
            act(robot.move_to, x, y, z_up, yaw)
            now = robot.get_state()
            if g["ok"] and now["holding"]:
                break
            notes.append(f"{name} 잡기 {attempt + 1}회차 실패")
            act(robot.release)
            x, y, _ = now["objects"][name]
        else:
            continue
        t = trays[tray]
        dx, dy = slots[used[tray] % 4]
        used[tray] += 1
        sx, sy = t["position"][0] + dx, t["position"][1] + dy
        top = t["position"][2] + t["size"][2] / 2
        act(robot.move_to, sx, sy, safe_z_for(sx, sy, 0.0), 0.0)
        act(robot.move_to, sx, sy, top + h / 2 + 0.005, 0.0)
        act(robot.release)
        act(robot.move_to, sx, sy, 0.15, 0.0)
        st = robot.get_state()
    return {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "model_latency_s": 0.0,
            "actions": actions, "failed_actions": failed, "guard_rejections": 0, "notes": notes, "disturbance": None}


def run_direct(robot, backend, model, instructions, task, fixed, key, disturber):
    st = robot.get_state()
    res = model.generate(ModelRequest(instructions=instructions, prompt=f"Task: {task}\nState:\n{state_text(st, fixed)}",
                                      output_schema=ChunkOut, replay_key=key))
    history = []
    for a in res.parsed.actions:
        if a.kind == "done":
            break
        r = execute(robot, a)
        disturber(a.kind, r)
        history.append(f"{call_text(a)} -> ok={r.get('ok')} {r.get('message', '')}")
    return {"model_calls": 1, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
            "cached_input_tokens": res.cached_input_tokens or 0, "model_latency_s": res.latency_s,
            "actions": len(history), "failed_actions": sum(" ok=False" in h for h in history), "history": history,
            "reason": res.parsed.reason, "guard_rejections": 0, "claimed_success": None, "disturbance": disturber.event}


def run_agentic(robot, backend, model, instructions, task, fixed, key, disturber, max_calls, clock, on_call=None):
    loop = AgentLoop(model, robot, instructions, guard=SafetyGuard(), max_calls=max_calls, after_action=disturber,
                     clock=clock, fixed_objects=fixed, on_call=on_call)
    r = loop.run(task, key=key)
    steps = [asdict(s) for s in r.steps]
    return {"model_calls": r.model_calls, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "cached_input_tokens": r.cached_input_tokens, "model_latency_s": r.model_latency_s,
            "actions": disturber.n_actions,
            "failed_actions": sum(s["tool"] in ("move_to", "grasp", "release") and s["ok"] is False and not s["rejected"]
                                  for s in steps),
            "steps": steps, "guard_rejections": r.guard_rejections, "claimed_success": r.claimed_success,
            "finished": r.finished, "summary": r.summary, "stop_reason": r.stop_reason, "disturbance": disturber.event}


def instructions_for(project, task, method):
    base = build(CONDITIONS["E"], {"object_geometry": GEOMETRY, "task_criteria": criteria(project, task)})
    return base + "\n" + CHUNK_ACTIONS if method == "direct" else base


def run_episode(project, task, method, scenario, seed, robot, backend, model, max_calls, clock, on_call=None,
                on_traditional=None):
    scene = PROJECTS[project][0]
    fixed = fixed_objects(scene)
    key = f"lab10/{project}/{task}/{method}/{scenario}/seed{seed}"
    backend.reset(seed=seed, scene=scene)
    start = backend.get_state()
    t0, sim0 = time.perf_counter(), start.sim_time_s
    dist = TowerDrop(backend, scenario)
    text = task_text(project, task)
    if method == "traditional":
        rec = run_traditional(robot, backend, task, scene, on_traditional)
    elif method == "direct":
        rec = run_direct(robot, backend, model, instructions_for(project, task, method), text, fixed, key, dist)
    else:
        rec = run_agentic(robot, backend, model, instructions_for(project, task, method), text, fixed, key, dist,
                          max_calls, clock, on_call)
    end = backend.get_state()
    ok, note, detail = judge(project, task, scene, asdict(start), asdict(end))
    moved = {n: round(math.dist(start.objects[n][:2], end.objects[n][:2]), 4) for n in start.objects}
    return {"project": project, "task": task, "method": method, "scenario": scenario, "seed": seed,
            "model": None if method == "traditional" else getattr(model, "model", None), "success": ok, "judge_note": note,
            "judge_detail": detail, "objects_start": start.objects, "objects_end": end.objects,
            "info_end": end.objects_info, "moved_m": moved, "wall_s": round(time.perf_counter() - t0, 2),
            "sim_s": round(end.sim_time_s - sim0, 2), **rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", choices=list(PROJECTS), required=True)
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--tasks", default=None, help="sort: color,shape,combo / zeroshot: can,stick,ball,ball_on_can")
    ap.add_argument("--methods", default=None)
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scene, tasks, methods, scenarios, max_calls = PROJECTS[args.project]
    lab = LAB[args.project]
    log = args.log or str(ROOT / "ch10" / "replay" / f"{lab}.jsonl")
    out = Path(args.out or ROOT / "logs" / f"{lab}_results.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter(model=args.model)
    model = ReplayAdapter(inner, log, mode=args.mode, model=args.model)
    backend = make_backend(args.backend, args.url)
    if args.backend == "http":
        backend.configure(idle_physics=True)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"{lab}_{args.backend}_actions.jsonl")
    clock = lambda: backend.get_state().sim_time_s  # noqa: E731
    a, b = (int(v) for v in args.seeds.split("-")) if "-" in args.seeds else (int(args.seeds), int(args.seeds))

    for task in (args.tasks or ",".join(tasks)).split(","):
        for scenario in (args.scenarios or scenarios).split(","):
            for method in (args.methods or methods).split(","):
                for seed in range(a, b + 1):
                    rec = run_episode(args.project, task, method, scenario, seed, robot, backend, model, max_calls, clock)
                    with out.open("a", encoding="utf-8") as f:
                        print(json.dumps(rec, ensure_ascii=False), file=f)
                    print(f"[{lab} {task} {method} {scenario} seed={seed}] {'성공' if rec['success'] else '실패'} | "
                          f"{rec['judge_note']} | 교란 {'있음' if rec.get('disturbance') else '없음'} | "
                          f"모델 {rec['model_calls']}회 토큰 {rec['input_tokens']}/{rec['output_tokens']} | "
                          f"행동 {rec['actions']} 실패 {rec['failed_actions']} 거절 {rec['guard_rejections']} | "
                          f"주장 {rec.get('claimed_success')} | 실제 {rec['wall_s']}s 시뮬 {rec['sim_s']}s", flush=True)
                    backend.home()


if __name__ == "__main__":
    main()
