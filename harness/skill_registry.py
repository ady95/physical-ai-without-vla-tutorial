"""Skill Registry: 검증을 통과한 Skill만 등록하고, 에이전트가 도구로 부를 수 있게 한다 (책 07-2).

Skill은 성공 경험을 바탕으로 만든 파이썬 함수 하나다.

    def skill(robot, guard, obj, x, y, surface_z) -> dict      # {"ok": bool, "message": str}

- robot : get_state, move_to, grasp, release 만 있는 객체. move_to는 Safety Guard를 거친다 (Skill도 예외 없음)
- guard : check_move(x, y, z, yaw_deg) 하나. 현재 상태에서 판정만 돌려준다
- obj   : 옮길 물체 이름. x, y, surface_z: 내려놓을 곳의 중심과 그 표면 높이

등록 절차: 후보(candidate) → 정적 검사(03-3과 같은 규칙) → 시뮬레이션 검증 → 승인(approved)만 에이전트에게 보인다.
실행은 같은 프로세스에서 하되 허용된 내장 함수만 주고, robot 호출 횟수에 상한을 둔다. 보안 경계가 아니라 실수를
막는 장치이므로, 신뢰할 수 없는 코드는 03-3의 별도 프로세스 실행이나 운영체제 수준의 격리를 써야 한다.
"""
from __future__ import annotations

import builtins
import json
import time
import traceback
from pathlib import Path

from pydantic import BaseModel, Field

from models import ToolSpec

from .code_sandbox import SAFE_BUILTINS, _safe_import, check_code
from .safety_guard import SafetyGuard

ENTRY = "skill"
OBJECTS = {"robot": {"get_state", "move_to", "grasp", "release"}, "guard": {"check_move"}}
MAX_SKILL_ROBOT_CALLS = 60


class RunSkillArgs(BaseModel):
    name: str = Field(description="name of an approved skill")
    object: str = Field(description="object to move, e.g. red_block")
    x: float = Field(description="place location center x [m]")
    y: float = Field(description="place location center y [m]")
    surface_z: float = Field(description="height of the surface to place on [m], e.g. tray top")


def check_skill(code: str) -> list[str]:
    return check_code(code, entry=ENTRY, objects=OBJECTS)


class SkillRobot:
    """Skill에 넘기는 robot. 모든 이동은 Safety Guard를 거치고, 행동마다 after_action을 부른다."""

    __slots__ = ("_api", "_guard", "_after", "_calls", "_events")

    def __init__(self, api, guard, after_action=None):
        self._api, self._guard, self._after, self._calls, self._events = api, guard, after_action, 0, []

    def _count(self):
        self._calls += 1
        if self._calls > MAX_SKILL_ROBOT_CALLS:
            raise RuntimeError(f"Skill의 robot 호출이 {MAX_SKILL_ROBOT_CALLS}회를 넘었습니다")

    def get_state(self):
        self._count()
        return self._api.get_state()

    def move_to(self, x, y, z, yaw_deg=0.0):
        self._count()
        v = self._guard.check_move(self._api.get_state(), x, y, z, yaw_deg)
        if not v.ok:
            self._events.append({"action": "move_to", "args": [x, y, z, yaw_deg], "rejected": True,
                                 "message": v.message()})
            return {"ok": False, "rejected_by_safety_guard": True, "violations": v.violations,
                    "suggestion": v.suggestion, "message": v.message()}
        return self._act("move_to", x, y, z, yaw_deg)

    def grasp(self):
        self._count()
        return self._act("grasp")

    def release(self):
        self._count()
        return self._act("release")

    def _act(self, name, *args):
        r = getattr(self._api, name)(*args)
        if not r.get("ok"):
            self._events.append({"action": name, "args": list(args), "message": r.get("message")})
        if self._after:
            self._after(name, r)
        if name in ("move_to", "grasp", "release"):
            r = {**r, "state": self._api.get_state()}  # 교란이 있었다면 그 뒤의 상태
        return r


class GuardView:
    """Skill에 넘기는 guard. 현재 상태에서 판정만 한다."""

    __slots__ = ("_api", "_guard")

    def __init__(self, api, guard):
        self._api, self._guard = api, guard

    def check_move(self, x, y, z, yaw_deg=0.0):
        return self._guard.check_move(self._api.get_state(), x, y, z, yaw_deg).to_dict()


def run_skill_code(code: str, api, args: dict, guard: SafetyGuard | None = None, after_action=None) -> dict:
    """검사를 통과한 Skill 코드를 실행한다. 반환: ok, message, robot_calls, events, error."""
    problems = check_skill(code)
    if problems:
        return {"ok": False, "message": "정적 검사 실패: " + "; ".join(problems), "robot_calls": 0, "events": []}
    guard = guard or SafetyGuard()
    robot = SkillRobot(api, guard, after_action)
    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS}
    safe["print"] = lambda *a, **k: None
    safe["__import__"] = _safe_import
    g = {"__builtins__": safe, "__name__": "skill_program"}
    t0 = time.perf_counter()
    try:
        exec(compile(code, "skill_program.py", "exec"), g)  # noqa: S102 — check_skill을 통과한 코드만 온다
        out = g[ENTRY](robot, GuardView(api, guard), args["object"], args["x"], args["y"], args["surface_z"])
        out = out if isinstance(out, dict) else {"ok": bool(out), "message": str(out)}
        res = {"ok": bool(out.get("ok")), "message": str(out.get("message", ""))[:300]}
    except Exception as e:  # noqa: BLE001
        tb = traceback.extract_tb(e.__traceback__)
        where = next((f"{f.lineno}행" for f in reversed(tb) if f.filename == "skill_program.py"), "")
        res = {"ok": False, "message": f"Skill 실행 오류 {type(e).__name__} {where}: {e}"[:300]}
    res.update({"robot_calls": robot._calls, "events": robot._events[:10],
                "wall_s": round(time.perf_counter() - t0, 2)})
    return res


class SkillRegistry:
    """ch07/skills/ 폴더: registry.json(메타데이터) + 이름_v버전.py(코드)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "registry.json"
        self.index = json.loads(self.index_path.read_text(encoding="utf-8")) if self.index_path.exists() else {}

    def save(self):
        self.index_path.write_text(json.dumps(self.index, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_candidate(self, name: str, code: str, description: str, meta: dict) -> dict:
        versions = [v for v in self.index.values() if v["name"] == name]
        ver = len(versions) + 1
        key = f"{name}_v{ver}"
        (self.folder / f"{key}.py").write_text(code, encoding="utf-8")
        self.index[key] = {"name": name, "version": ver, "file": f"{key}.py", "description": description,
                           "status": "candidate", "static_check": check_skill(code), **meta}
        self.save()
        return self.index[key]

    def set_status(self, key: str, status: str, validation: list | None = None):
        self.index[key]["status"] = status
        if validation is not None:
            self.index[key]["validation"] = validation
        self.save()

    def code(self, key: str) -> str:
        return (self.folder / self.index[key]["file"]).read_text(encoding="utf-8")

    def approved(self) -> dict:
        """이름마다 승인된 가장 최신 버전."""
        best = {}
        for key, v in self.index.items():
            if v["status"] == "approved" and (v["name"] not in best or v["version"] > best[v["name"]][1]["version"]):
                best[v["name"]] = (key, v)
        return dict(best.values())

    def describe(self) -> str:
        ok = self.approved()
        if not ok:
            return ""
        lines = ["Approved skills (verified in simulation). Call them with run_skill; a skill runs many robot "
                 "actions in one call and returns ok and a message. If a skill fails, observe and continue with "
                 "the basic tools."]
        for key, v in ok.items():
            lines.append(f"- {v['name']} (version {v['version']}): {v['description']}")
        return "\n".join(lines)

    def runner(self, api, backend=None):
        return SkillRunner(self, api)


class SkillRunner:
    """에이전트 루프에 붙이는 run_skill 도구. after_action은 실험에서 교란을 넣을 때 연결한다."""

    def __init__(self, registry: SkillRegistry, api):
        self.registry, self.api = registry, api
        self.after_action = None
        self.calls, self.log = 0, []

    def tool(self):
        spec = ToolSpec("run_skill", "Act: run an approved skill (see the instructions for the list). "
                        "Returns ok, a message and the new state.", RunSkillArgs)
        return spec, self.handle

    def handle(self, args: dict):
        self.calls += 1
        ok = self.registry.approved()
        key = next((k for k, v in ok.items() if v["name"] == args["name"]), None)
        if key is None:
            return {"ok": False, "message": f"no approved skill named {args['name']}"}, False
        res = run_skill_code(self.registry.code(key), self.api, args, after_action=self.after_action)
        self.log.append({"skill": key, "args": args, **res})
        return {"ok": res["ok"], "message": res["message"], "skill": key, "robot_calls": res["robot_calls"],
                "problems": [e["message"] for e in res["events"]][:5]}, False
