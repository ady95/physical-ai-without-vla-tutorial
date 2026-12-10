"""Memory Manager: 성공·실패 경험을 저장하고, 새 과제와 비슷한 경험을 찾아 준다 (책 07-1).

경험 레코드는 에피소드 기록(도구 호출 순서, 결과, 판정)에서 **규칙으로** 뽑는다. 모델에게 교훈을 쓰게 하지 않는다.
05-4에서 모델이 쓴 교훈은 특정 장면의 좌표를 담거나 실제 문제(특이 자세 정지)를 "문제없음"으로 정리했다.
여기서는 일어난 사건(가드 거절, 이동 정지, 관찰된 변화)과 그 뒤에 통한 행동을 그대로 적는다.

    저장소   SQLite 한 파일 (검색용 열 + 레코드 전체 JSON). JSONL로 내보내고 다시 읽을 수 있다
    검색     같은 목표(트레이)만 후보. 같은 물체·성공·사건이 있음·사건 종류가 다양함에 점수를 주고, 이동 정지와 모델 호출 수만큼 깎는다.
             이미 고른 경험과 사건 종류가 겹치면 점수를 깎아, 서로 다른 상황의 경험이 함께 나오게 한다
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from backends.scene_spec import TRAY

RULE_WORDS = {"특이 자세": "singularity", "장애물": "collision", "닿는 관절": "reach", "작업 영역": "workspace"}


def _rule(message: str) -> str:
    return next((r for w, r in RULE_WORDS.items() if w in message), "other")


def _xyz(a: dict) -> list:
    return [round(a["x"], 3), round(a["y"], 3), round(a["z"], 3)]


def extract_events(rec: dict) -> list[dict]:
    """에피소드 기록 → 사건 목록. 06장 결과 형식(steps, disturbance)을 읽는다."""
    events = []
    steps = rec.get("steps") or []
    for i, s in enumerate(steps):
        if s["tool"] == "move_to" and s["rejected"]:
            nxt = next((t for t in steps[i + 1:] if t["tool"] == "move_to" and not t["rejected"]), None)
            q2 = re.search(r"관절 2가 (-?[\d.]+) rad", s["message"])
            events.append({"type": "guard_reject", "rule": _rule(s["message"]), "target": _xyz(s["args"]),
                           "q2_rad": float(q2.group(1)) if q2 else None,
                           "then": _xyz(nxt["args"]) if nxt else None, "then_ok": nxt["ok"] if nxt else None})
        elif s["tool"] == "move_to" and s["ok"] is False:
            events.append({"type": "move_stopped", "target": _xyz(s["args"]), "message": s["message"]})
        elif s["tool"] == "grasp" and s["ok"] is False:
            events.append({"type": "grasp_failed", "message": s["message"]})
    for h in rec.get("history") or []:  # Direct Policy 기록: "robot.move_to(...) -> ok=False 메시지"
        call, _, result = h.partition(" -> ")
        if result.startswith("ok=False"):
            msg = result[len("ok=False "):]
            if call.startswith("robot.grasp"):
                events.append({"type": "grasp_failed", "message": msg})
            elif call.startswith("robot.move_to"):
                nums = [float(v) for v in re.findall(r"[xyz]=([-\d.]+)", call)]
                events.append({"type": "move_stopped", "target": nums[:3], "message": msg})
    d = rec.get("disturbance")
    if d:  # 교란은 실험자가 넣었지만, 에이전트가 받은 상태에도 그대로 드러난 변화다
        kind = {"moved": "object_moved", "drop": "object_dropped", "obstacle": "obstacle_appeared"}[rec["scenario"]]
        tcp = d.get("tcp")
        if kind == "object_dropped" and tcp and abs(tcp[0] - TRAY["position"][0]) <= TRAY["size"][0] / 2 \
                and abs(tcp[1] - TRAY["position"][1]) <= TRAY["size"][1] / 2:
            kind = "object_dropped_over_target"  # 06-4 drop seed 3: 트레이 위에서 떨어져 그대로 성공 (복구가 아님)
        ev = {"type": kind, "after_action": d.get("after_action")}
        if kind == "obstacle_appeared":
            ev["obstacle"] = {"center_m": d["wall"]["center"], "size_m": d["wall"]["size"]}
        if kind == "object_moved":
            ev["moved_m"] = round(sum((a - b) ** 2 for a, b in zip(d["red_from"], d["red_to"])) ** 0.5, 3)
        events.append(ev)
    return events


def plan_outline(rec: dict) -> list[str]:
    """실행된 행동만 짧게 (예: move_to z=0.15, grasp ...). 좌표는 높이만 남긴다 — x, y는 장면마다 다르다."""
    out = []
    for s in rec.get("steps") or []:
        if s["tool"] == "move_to" and not s["rejected"]:
            out.append(f"move_to z={s['args']['z']:.3g}" + ("" if s["ok"] else " (stopped)"))
        elif s["tool"] == "check_move":
            out.append("check_move" + (" (rejected)" if s["ok"] is False else " (allowed)"))
        elif s["tool"] in ("grasp", "release", "get_state", "run_skill"):
            out.append(s["tool"] + ("" if s["ok"] is not False else " (failed)"))
    if not out and rec.get("history"):  # Direct Policy 기록
        for h in rec["history"]:
            call, _, result = h.partition(" -> ")
            z = re.search(r"z=([-\d.]+)", call)
            name = call.replace("robot.", "").split("(")[0]
            ok = result.startswith("ok=True")
            out.append(f"{name} z={float(z.group(1)):.3g}" if z else name)
            out[-1] += "" if ok else (" (stopped)" if z else " (failed)")
    return out


def to_experience(rec: dict, source: str) -> dict:
    obj = rec.get("object", "red_block")
    return {"id": f"{source}/{rec['policy'] if 'policy' in rec else rec['condition']}/{rec['scenario']}/seed{rec['seed']}",
            "task": rec.get("task", "빨간 블록을 파란 트레이에 넣어."), "object": obj, "target": "blue_tray",
            "policy": rec.get("policy") or rec.get("condition"), "success": bool(rec["success"]),
            "model_calls": rec["model_calls"], "input_tokens": rec["input_tokens"],
            "events": extract_events(rec), "plan": plan_outline(rec), "summary": rec.get("summary", "")}


def describe(exp: dict) -> str:
    """경험 한 건 → 모델에게 줄 문장 몇 줄."""
    head = (f"- [{exp['id']}] {exp['task']} → {'success' if exp['success'] else 'FAILED'} "
            f"({exp['policy']}, {exp['model_calls']} model calls)")
    lines = [head]
    for e in exp["events"]:
        t = e["type"]
        if t == "guard_reject":
            then = f"; then move_to {e['then']} {'worked' if e['then_ok'] else 'stopped short'}" if e["then"] else ""
            q2 = f", joint2 {e['q2_rad']} rad" if e["q2_rad"] is not None else ""
            lines.append(f"  * safety guard rejected move_to {e['target']} ({e['rule']}{q2}){then}")
        elif t == "move_stopped":
            lines.append(f"  * move_to {e['target']} stopped: {e['message']}")
        elif t == "grasp_failed":
            lines.append(f"  * grasp failed: {e['message']}")
        elif t == "object_moved":
            lines.append(f"  * the object was moved by someone ({e['moved_m']} m) before grasping")
        elif t == "object_dropped":
            lines.append("  * the held object slipped out after lifting (holding became empty)")
        elif t == "object_dropped_over_target":
            lines.append("  * the held object slipped out above the target and happened to land on it (no recovery)")
        elif t == "obstacle_appeared":
            lines.append(f"  * an obstacle appeared after grasping: center {e['obstacle']['center_m']}, "
                         f"size {e['obstacle']['size_m']}")
    lines.append("  * executed: " + ", ".join(exp["plan"]))
    return "\n".join(lines)


class MemoryManager:
    def __init__(self, path=":memory:"):
        """path: SQLite 파일 경로. ":memory:"면 메모리에만 둔다. .jsonl을 주면 메모리 DB를 만들고 그 파일을 읽어 온다."""
        path = str(path)
        jsonl = path if path.endswith(".jsonl") else None
        if jsonl is None and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(":memory:" if jsonl else path)
        self.db.execute("CREATE TABLE IF NOT EXISTS experiences (id TEXT PRIMARY KEY, task TEXT, object TEXT, "
                        "target TEXT, success INTEGER, event_types TEXT, json TEXT)")
        if jsonl and Path(jsonl).exists():
            self.import_jsonl(jsonl)

    def add(self, exp: dict) -> None:
        types = ",".join(sorted({e["type"] for e in exp["events"]}))
        self.db.execute("INSERT OR REPLACE INTO experiences VALUES (?,?,?,?,?,?,?)",
                        (exp["id"], exp["task"], exp["object"], exp["target"], int(exp["success"]), types,
                         json.dumps(exp, ensure_ascii=False)))
        self.db.commit()

    def all(self) -> list[dict]:
        return [json.loads(r[0]) for r in self.db.execute("SELECT json FROM experiences ORDER BY id")]

    def __len__(self):
        return self.db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]

    def search(self, task: str, obj: str | None = None, target: str = "blue_tray", k: int = 3) -> list[dict]:
        """비슷한 경험 k건. 같은 목표만 후보로 하고, 고른 경험과 사건 종류가 겹치면 점수를 깎는다."""
        rows = self.db.execute("SELECT json FROM experiences WHERE target = ?", (target,)).fetchall()
        cands = [json.loads(r[0]) for r in rows]

        def kinds(e):
            return {ev["type"] for ev in e["events"]} - {"move_stopped"}

        def base(e):  # 같은 물체, 성공, 다양한 사건, 적은 정지·호출. 우연한 성공은 크게 깎는다
            stops = sum(ev["type"] == "move_stopped" for ev in e["events"])
            return 2.0 * (e["object"] == obj) + 2.0 * e["success"] + 1.0 * bool(kinds(e)) + 0.5 * len(kinds(e)) \
                - 0.5 * stops - 0.05 * e["model_calls"] - 3.0 * ("object_dropped_over_target" in kinds(e))

        picked, seen = [], set()
        while cands and len(picked) < k:
            best = max(cands, key=lambda e: (base(e) - 1.0 * len(kinds(e) & seen), e["id"]))
            picked.append(best)
            seen |= kinds(best)
            cands.remove(best)
        return picked

    @staticmethod
    def format_for_prompt(exps: list[dict]) -> str:
        return ("Past experiences from earlier episodes (scene layouts differ; use them as hints, the current "
                "state is what counts):\n" + "\n".join(describe(e) for e in exps))

    def export_jsonl(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in self.all():
                print(json.dumps(e, ensure_ascii=False), file=f)

    def import_jsonl(self, path) -> int:
        n = 0
        for line in open(path, encoding="utf-8"):
            if line.strip():
                self.add(json.loads(line))
                n += 1
        return n
