"""Agentic Policy: 모델이 도구를 하나씩 불러 관찰·행동·확인을 반복한다 (책 06-1, 06-2).

Direct Policy(04장)는 모델이 행동을 내면 끝이었다. 여기서는
    모델 → 도구 호출 하나 → 하네스가 검사·실행 → 결과(성공 여부, 메시지, 새 상태) → 모델 → ...
을 모델이 finish를 부르거나 호출 한도에 닿을 때까지 반복한다.

도구는 세 종류로 나눈다.
    관찰  get_state                     지금 로봇과 물체 상태 (시뮬레이터에서 읽는다)
    계산  check_move                    움직이지 않고 Safety Guard 판정만 받는다
    행동  move_to, grasp, release       Safety Guard를 통과해야 실행된다
    종료  finish                        모델이 끝났다고 판단할 때. 성공 여부는 하네스가 따로 판정한다
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from models import ModelRequest, ToolSpec

from .safety_guard import SafetyGuard


class NoArgs(BaseModel):
    pass


class MoveArgs(BaseModel):
    x: float = Field(description="TCP x [m], robot base frame")
    y: float = Field(description="TCP y [m]")
    z: float = Field(description="TCP z [m]")
    yaw_deg: float = Field(description="gripper rotation about the vertical axis [deg]")


class FinishArgs(BaseModel):
    success: bool = Field(description="true if you believe the task is complete")
    summary: str = Field(description="one or two sentences: what was done, what went wrong if anything")


TOOLS = [
    ToolSpec("get_state", "Observe: current gripper pose, whether an object is held, object positions and yaw, "
             "and known obstacles (axis-aligned boxes: center and size in meters).", NoArgs),
    ToolSpec("check_move", "Compute only, the robot does not move: ask the safety guard whether move_to with these "
             "arguments would be allowed from the current state. Returns violations and a suggestion.", MoveArgs),
    ToolSpec("move_to", "Act: move the TCP in a straight line to (x, y, z) with the gripper pointing down and rotated "
             "by yaw_deg. The safety guard may reject the move. Returns ok, a message and the new state.", MoveArgs),
    ToolSpec("grasp", "Act: close the gripper. ok=false if nothing ended up between the fingers.", NoArgs),
    ToolSpec("release", "Act: open the gripper.", NoArgs),
    ToolSpec("finish", "End the episode when the task is done or cannot be done.", FinishArgs),
]

AGENT_RULES = """You control the robot by calling tools, one tool per turn.
Every action returns ok, a message and the new state. Check each result before the next step:
an action can fail, and the scene can change while you work (objects may be moved, obstacles may appear,
a held object may slip). When something is not as expected, observe again and re-plan.
Moves go through a safety guard that may reject them; read its reason and suggestion.
When the task is complete, or cannot be completed, call finish."""


def compact_state(s: dict, fixed: dict | None = None) -> dict:
    """도구 결과로 돌려줄 상태 (관절 각도 등 모델에게 필요 없는 값은 뺀다). fixed는 움직이지 않는 물체(트레이)."""
    objects = {n: {"position_m": [round(v, 4) for v in p], "yaw_deg": s["objects_yaw_deg"].get(n)}
               for n, p in s["objects"].items()}
    for n, box in (s.get("objects_bbox_m") or {}).items():  # 08장: 모양이 제각각인 물체는 경계 상자도 준다
        if n in objects:
            objects[n]["bbox_min_m"], objects[n]["bbox_max_m"] = box["min_m"], box["max_m"]
            if box.get("grasp_hint"):
                objects[n]["grasp_hint"] = box["grasp_hint"]
    for n, info in (s.get("objects_info") or {}).items():  # 10장: 모양·크기·색·기울기
        if n in objects:
            objects[n].update(info)
    objects.update(fixed or {})
    return {"tcp_position_m": s["tcp_position_m"], "tcp_yaw_deg": s["tcp_yaw_deg"],
            "gripper_width_m": s["gripper_width_m"], "holding": s["holding"],
            "objects": objects, "obstacles": s.get("obstacles") or {}}


@dataclass
class StepLog:
    call: int
    tool: str
    args: dict
    ok: bool | None
    rejected: bool
    message: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    sim_during_inference_s: float | None = None


@dataclass
class AgentResult:
    finished: bool
    claimed_success: bool | None
    summary: str
    steps: list[StepLog] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0  # 09-4: 입력 중 프롬프트 캐시에서 읽은 양
    model_latency_s: float = 0.0
    guard_rejections: int = 0
    stop_reason: str = ""


class AgentLoop:
    """모델 + 도구 + Safety Guard. after_action(name, result)는 실험에서 교란을 넣는 데 쓴다 (06-4).

    extra_tools: [(ToolSpec, handler)] — 07장의 run_skill처럼 도구를 더한다. handler(args) -> (모델에게 줄 결과, 가드 거절 여부)
    """

    def __init__(self, model, robot, instructions: str, guard: SafetyGuard | None = None, max_calls: int = 30,
                 after_action=None, clock=None, fixed_objects: dict | None = None, extra_tools=None,
                 history_window: int | None = None, on_call=None):
        self.model, self.robot, self.guard = model, robot, guard or SafetyGuard()
        self.instructions = instructions + "\n" + AGENT_RULES
        self.max_calls, self.after_action = max_calls, after_action
        self.clock = clock  # 시뮬레이션 시간을 읽는 함수 (06-2: 추론하는 동안 시뮬레이션이 흐르는가)
        self.fixed = fixed_objects or {}
        self.extra = {spec.name: handler for spec, handler in (extra_tools or [])}
        self.tools = TOOLS[:-1] + [spec for spec, _ in (extra_tools or [])] + TOOLS[-1:]  # finish는 맨 끝
        self.history_window = history_window  # 09-4: 최근 도구 결과 N개만 그대로 보내고, 그 앞은 한 줄 요약으로
        self.on_call = on_call  # 영상 녹화용: on_call(k, name, args, resp, result) — 도구를 실행하기 전(result=None)과 후에 불린다

    def _windowed(self, history: list[dict]) -> list[dict]:
        """오래된 도구 결과(장면 상태가 통째로 들어 있다)를 한 줄 요약으로 바꿔 입력 토큰을 줄인다."""
        if self.history_window is None:
            return history
        pairs = [i for i, h in enumerate(history) if h["type"] == "tool_call"]
        if len(pairs) <= self.history_window:
            return history
        cut = pairs[-self.history_window]
        lines = []
        for i, h in enumerate(history[:cut]):
            if h["type"] == "tool_call":
                res = next((r for r in history[i + 1:cut] if r["type"] == "tool_result" and r["id"] == h["id"]), None)
                ok = json.loads(res["output"]).get("ok") if res else None
                lines.append(f"- {h['name']}({json.dumps(h['arguments'], ensure_ascii=False)}) -> ok={ok}")
        note = {"type": "text", "role": "user",
                "text": "Earlier steps (details trimmed; the latest tool result has the current state):\n" + "\n".join(lines)}
        return [note] + history[cut:]

    def _act(self, name: str, args: dict) -> tuple[dict, bool]:
        """도구 하나를 실행하고 (모델에게 줄 결과, 가드 거절 여부)."""
        if name in self.extra:
            out, rejected = self.extra[name](args)
            out["state"] = compact_state(self.robot.get_state(), self.fixed)
            return out, rejected
        if name == "get_state":
            return {"ok": True, "state": compact_state(self.robot.get_state(), self.fixed)}, False
        if name in ("check_move", "move_to"):
            a = (args["x"], args["y"], args["z"], args["yaw_deg"])
            verdict = self.guard.check_move(self.robot.get_state(), *a)
            if name == "check_move":
                return {"ok": verdict.ok, "allowed": verdict.ok, "violations": verdict.violations,
                        "suggestion": verdict.suggestion}, False
            if not verdict.ok:
                return {"ok": False, "rejected_by_safety_guard": True, "violations": verdict.violations,
                        "suggestion": verdict.suggestion}, True
            r = self.robot.move_to(*a)
        elif name == "grasp":
            r = self.robot.grasp()
        elif name == "release":
            r = self.robot.release()
        else:
            return {"ok": False, "message": f"unknown tool {name}"}, False
        if self.after_action:
            self.after_action(name, r)
        state = self.robot.get_state()  # 교란이 있었다면 그 뒤의 상태를 보여 준다
        return {"ok": r.get("ok"), "message": r.get("message", ""), "state": compact_state(state, self.fixed)}, bool(r.get("rejected"))

    def run(self, task: str, key: str) -> AgentResult:
        res = AgentResult(finished=False, claimed_success=None, summary="")
        history: list[dict] = []
        for k in range(self.max_calls):
            t_sim = self.clock() if self.clock else None
            resp = self.model.generate(ModelRequest(instructions=self.instructions, prompt=f"Task: {task}",
                                                    tools=self.tools, history=self._windowed(history),
                                                    replay_key=f"{key}/call{k}"))
            sim_inf = round(self.clock() - t_sim, 3) if self.clock else None
            res.model_calls += 1
            res.input_tokens += resp.input_tokens or 0
            res.output_tokens += resp.output_tokens or 0
            res.cached_input_tokens += resp.cached_input_tokens or 0
            res.model_latency_s += resp.latency_s
            if not resp.tool_calls:  # 도구 없이 글만 쓰면 도구를 쓰라고 한 번 알려 준다
                history += [{"type": "text", "role": "assistant", "text": resp.text or "(empty)"},
                            {"type": "text", "role": "user", "text": "Call a tool (or finish)."}]
                res.steps.append(StepLog(k, "(text)", {}, None, False, (resp.text or "")[:200], resp.latency_s,
                                         resp.input_tokens or 0, resp.output_tokens or 0, sim_inf))
                continue
            call = resp.tool_calls[0]
            history.append({"type": "tool_call", "id": call.id, "name": call.name, "arguments": call.arguments})
            if call.name == "finish":
                res.finished, res.claimed_success = True, bool(call.arguments.get("success"))
                res.summary = call.arguments.get("summary", "")
                if self.on_call:
                    self.on_call(k, call.name, call.arguments, resp, {"ok": True})
                res.steps.append(StepLog(k, "finish", call.arguments, None, False, res.summary, resp.latency_s,
                                         resp.input_tokens or 0, resp.output_tokens or 0, sim_inf))
                res.stop_reason = "finish"
                break
            if self.on_call:
                self.on_call(k, call.name, call.arguments, resp, None)
            try:
                out, rejected = self._act(call.name, call.arguments)
            except (KeyError, TypeError, ValueError) as e:  # 09-3: 인자가 빠지거나 틀린 호출 (strict 출력이 없는 로컬 모델)
                out, rejected = {"ok": False, "message": f"invalid arguments for {call.name}: {e!r}"}, False
            if self.on_call:
                self.on_call(k, call.name, call.arguments, resp, out)
            res.guard_rejections += int(rejected)
            history.append({"type": "tool_result", "id": call.id, "output": json.dumps(out, ensure_ascii=False)})
            msg = out.get("message") or ("; ".join(v["message"] for v in out.get("violations", [])))
            res.steps.append(StepLog(k, call.name, call.arguments, out.get("ok"), rejected, msg[:200], resp.latency_s,
                                     resp.input_tokens or 0, resp.output_tokens or 0, sim_inf))
        else:
            res.stop_reason = "max_calls"
        res.model_latency_s = round(res.model_latency_s, 2)
        return res
