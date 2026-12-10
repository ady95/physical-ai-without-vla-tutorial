"""AI가 만든 로봇 프로그램을 검사하고 별도 프로세스에서 실행한다 (책 03-3, 03-4).

1. check_code : 실행 전에 코드를 읽어서(AST) 규칙 위반을 찾는다
               - import는 허용 목록만, 파일·프로세스·동적 실행 함수 금지, 밑줄(_)로 시작하는 속성 접근 금지
               - robot 객체에서는 Robot API 다섯 메서드만 부를 수 있다
2. run_code   : 새 Python 프로세스에서 실행하고 시간 제한을 건다. robot 호출은 모두 02-4 Robot API를 거치므로
               좌표·작업 영역 검증과 실행 로그가 그대로 적용된다. 끝나면 Task Evaluator로 채점한다.

주의: 이 검사는 실수와 흔한 위험을 막는 장치이지 보안 경계가 아니다. 신뢰할 수 없는 코드를 실제 장비에서
돌리려면 컨테이너·권한 분리 같은 운영체제 수준의 격리를 더해야 한다.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_IMPORTS = {"math", "numpy", "robots.kinematics", "robots.franka"}
ROBOT_METHODS = {"get_state", "move_to", "grasp", "release", "home"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "type"}
FORBIDDEN_ATTRS = {"load", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
                   "ctypeslib", "system"}  # numpy의 파일 입출력 등
SAFE_BUILTINS = ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list",
                 "max", "min", "print", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
                 "Exception", "RuntimeError", "ValueError", "KeyError", "IndexError", "ZeroDivisionError"]
MAX_ROBOT_CALLS = 200  # 한 에피소드에서 robot 메서드를 부를 수 있는 최대 횟수 (무한 반복 방지)
ENTRY = "run_episode"


def check_code(code: str, entry: str = ENTRY, objects: dict | None = None) -> list[str]:
    """규칙 위반 목록. 빈 목록이면 실행해도 된다.

    entry: 반드시 있어야 할 함수 이름. objects: {변수 이름: 부를 수 있는 메서드} (07-2의 Skill은 robot과 guard)
    """
    objects = objects or {"robot": ROBOT_METHODS}
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"문법 오류 {e.lineno}행: {e.msg}"]
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            problems += [f"{line}행: import {a.name} 허용 안 됨" for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_IMPORTS:
                problems.append(f"{line}행: from {node.module} import 허용 안 됨")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{line}행: {node.id} 사용 금지")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                problems.append(f"{line}행: .{node.attr} 사용 금지 (파일·시스템 접근)")
            elif node.attr.startswith("_"):
                problems.append(f"{line}행: 밑줄로 시작하는 속성 {node.attr} 접근 금지")
            elif isinstance(node.value, ast.Name) and node.value.id in objects and \
                    node.attr not in objects[node.value.id]:
                problems.append(f"{line}행: robot.{node.attr}는 Robot API에 없음" if node.value.id == "robot"
                                else f"{line}행: {node.value.id}.{node.attr}는 허용된 메서드가 아님")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"{line}행: global/nonlocal 사용 금지")
    if not any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
        problems.append(f"{entry}(robot) 함수가 없음" if entry == ENTRY else f"{entry} 함수가 없음")
    return problems


def run_code(code: str, backend: str = "fake", seed: int = 0, url: str = "http://127.0.0.1:8800",
             timeout_s: float = 300.0, log_path: str | None = None, scenario: str = "normal",
             obj: str = "red_block") -> dict:
    """새 프로세스에서 한 에피소드를 실행하고 채점 결과를 돌려준다.
    scenario: 06장의 교란(moved·drop·obstacle)을 생성 코드 실행 중에도 똑같이 넣는다 (09-2)."""
    job = {"code": code, "backend": backend, "seed": seed, "url": url, "log_path": log_path,
           "scenario": scenario, "obj": obj}
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-m", "harness.code_sandbox"], input=json.dumps(job), text=True,
                           capture_output=True, timeout=timeout_s, cwd=ROOT, env=env, encoding="utf-8")
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"시간 제한 {timeout_s:.0f}초 초과로 중단", "placed": 0,
                "wall_s": round(time.perf_counter() - t0, 2)}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("@@RESULT ")]
    if not lines:
        return {"ok": False, "error": "실행기가 결과를 남기지 못함: " + p.stderr[-800:], "placed": 0,
                "wall_s": round(time.perf_counter() - t0, 2)}
    out = json.loads(lines[-1][len("@@RESULT "):])
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------- 자식 프로세스
class SafeRobot:
    """생성 코드에 넘기는 robot. Robot API 다섯 메서드만 있고, 실패한 호출을 기록한다."""

    __slots__ = ("_api", "_calls", "_failures", "_after")

    def __init__(self, api, after=None):
        self._api, self._calls, self._failures, self._after = api, 0, [], after

    def _call(self, name, *args, **kwargs):
        self._calls += 1
        if self._calls > MAX_ROBOT_CALLS:
            raise RuntimeError(f"robot 호출이 {MAX_ROBOT_CALLS}회를 넘었습니다")
        r = getattr(self._api, name)(*args, **kwargs)
        if name != "get_state" and not r.get("ok", True):
            st = r.get("state") or {}
            self._failures.append({"action": name, "args": r.get("args"), "message": r.get("message"),
                                   "detail": r.get("detail"), "tcp": st.get("tcp_position_m"),
                                   "joints": [round(v, 3) for v in (st.get("joint_positions_rad") or [])[:7]]})
        if self._after is not None and name != "get_state":
            self._after(name, r)
        return r

    def get_state(self):
        return self._call("get_state")

    def move_to(self, x, y, z, yaw_deg=0.0):
        return self._call("move_to", x, y, z, yaw_deg)

    def grasp(self):
        return self._call("grasp")

    def release(self):
        return self._call("release")

    def home(self):
        return self._call("home")


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if name not in ALLOWED_IMPORTS:
        raise ImportError(f"import {name} 허용 안 됨")
    return __import__(name, globals, locals, fromlist, level)


def _child() -> None:
    import builtins

    from harness.task_evaluator import evaluate_episode
    from robots import RobotAPI

    job = json.loads(sys.stdin.read())
    if job["backend"] == "fake":
        from backends.fake import FakeBackend
        backend = FakeBackend()
    else:
        from backends.http import HttpBackend
        backend = HttpBackend(job["url"], timeout_s=120)
    backend.reset(seed=job["seed"])
    api = RobotAPI(backend, log_path=job.get("log_path"))
    dist = None
    if job.get("scenario", "normal") != "normal":
        from ch06.agentic_policy import Disturber
        dist = Disturber(backend, job["scenario"], job.get("obj", "red_block"))
    robot = SafeRobot(api, after=dist)
    start = api.get_state()
    printed = []
    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS}
    safe["print"] = lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    safe["__import__"] = _safe_import
    g = {"__builtins__": safe, "__name__": "agent_program"}
    error = None
    try:
        exec(compile(job["code"], "agent_program.py", "exec"), g)  # noqa: S102 — 검사를 통과한 코드만 온다
        g[ENTRY](robot)
    except Exception as e:  # noqa: BLE001
        tb = traceback.extract_tb(e.__traceback__)
        where = next((f"{f.lineno}행" for f in reversed(tb) if f.filename == "agent_program.py"), "")
        error = f"{type(e).__name__} {where}: {e}"
    end = api.get_state()
    res = {"ok": error is None, "error": error, "seed": job["seed"], "api_calls": robot._calls,
           "failures": robot._failures[:10], "printed": printed[-20:],
           "sim_s": round(end["sim_time_s"] - start["sim_time_s"], 2), **evaluate_episode(end),
           "disturbance": dist.event if dist else None,
           "start": {"objects": start["objects"], "yaws": start.get("objects_yaw_deg", {})},
           "end": {"objects": end["objects"], "yaws": end.get("objects_yaw_deg", {}), "holding": end["holding"]}}
    print("@@RESULT " + json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    _child()
