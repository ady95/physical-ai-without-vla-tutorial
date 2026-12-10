"""05-4. 실습: Body Knowledge Ablation — 정보를 하나씩 더하며 같은 작업을 측정한다 (lab05-4).

    python ch05/ablation.py --mode replay                          # 기록된 응답 + 가짜 로봇
    python ch05/ablation.py --mode record --backend http           # 실제 모델 + Isaac Sim

과제: 빨간 블록을 파란 트레이에 넣는다 (04장과 같다). 정책은 04-2의 EE Action Chunk(한 번에 행동 목록).
조건 (harness/context_manager.py의 CONDITIONS, 앞 조건에 블록을 하나씩 더한다)
  A 로봇 이름 → B +좌표계·TCP → C +작업 영역·그리퍼 → D +물체 크기 → E +성공 기준 → F +과거 실행 경험
F의 경험은 E를 다른 seed(10~14)에서 실행한 기록을 모델이 교훈으로 요약한 것이다 (측정 seed 0~9와 겹치지 않는다).

--task stack: 과제를 "빨간 블록을 초록 블록 위에 쌓아"로 바꾼다. 놓는 높이를 정하려면 블록 크기를 알아야 한다.
              성공 기준 블록도 이 과제의 기준(context_manager.CRITERIA["stack"])으로 바꾼다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backends.scene_spec import TRAY  # noqa: E402
from ch04.direct_policy import ChunkOut, call_text, execute  # noqa: E402
from ch03.code_as_policy import check_stack  # noqa: E402
from harness.context_manager import CONDITIONS, CRITERIA, approx_tokens, build  # noqa: E402
from harness.task_evaluator import evaluate_block  # noqa: E402
from models import ModelRequest, OpenAIAdapter, ReplayAdapter  # noqa: E402
from robots import RobotAPI  # noqa: E402

TASK = "빨간 블록을 파란 트레이에 넣어."
STACK_TASK = "빨간 블록을 초록 블록 위에 쌓아."
ACTIONS = ("Answer with a list of actions executed in order without further feedback. "
           "Action kinds: move_to (x, y, z, yaw_deg), grasp, release.")
TRAIN_SEEDS = list(range(10, 15))


class Lessons(BaseModel):
    lessons: list[str] = Field(description="3 to 6 short, concrete lessons for future attempts")


def state_text(st: dict) -> str:
    """조건과 상관없이 같은 상태 표현. 숫자의 뜻(중심인지, 단위가 m인지)은 컨텍스트 블록이 설명한다."""
    s = {k: st[k] for k in ("tcp_position_m", "tcp_yaw_deg", "gripper_width_m", "holding")}
    s["objects"] = {n: {"position_m": [round(v, 4) for v in p], "yaw_deg": st["objects_yaw_deg"].get(n)}
                    for n, p in st["objects"].items()}
    s["objects"]["blue_tray"] = {"position_m": list(TRAY["position"])}
    return json.dumps(s, ensure_ascii=False)


def episode(robot, backend, model, cond, seed, instructions, key_prefix, task="tray"):
    backend.reset(seed=seed)
    st = robot.get_state()
    t0, sim0 = time.perf_counter(), st["sim_time_s"]
    res = model.generate(ModelRequest(instructions=instructions, prompt=f"Task: {STACK_TASK if task == 'stack' else TASK}\nState:\n{state_text(st)}",
                                      output_schema=ChunkOut, replay_key=f"{key_prefix}/{cond}/seed{seed}"))
    history, n_rej, n_fail = [], 0, 0
    for a in res.parsed.actions:
        if a.kind == "done":
            break
        r = execute(robot, a)
        n_rej += bool(r.get("rejected"))
        n_fail += not r.get("ok", False)
        history.append(f"{call_text(a)} -> ok={r.get('ok')} {r.get('message', '')}")
    end = robot.get_state()
    if task == "stack":
        ok, note = check_stack({"objects": st["objects"]}, {"objects": end["objects"]})
    else:
        ok, note = evaluate_block(end, "red_block")["on_tray"], ""
    rec = {"task": task, "condition": cond, "seed": seed, "success": bool(ok) and not end["holding"], "note": note,
           "red_start_m": st["objects"]["red_block"], "red_end_m": end["objects"]["red_block"],
           "green_end_m": end["objects"]["green_block"],
           "tray_center_err_m": round(math.dist(end["objects"]["red_block"][:2], TRAY["position"][:2]), 4),
           "holding_at_end": end["holding"], "actions": len(history), "rejected": n_rej, "failed": n_fail,
           "reason": res.parsed.reason, "history": history, "input_tokens": res.input_tokens,
           "output_tokens": res.output_tokens, "latency_s": res.latency_s,
           "sim_s": round(end["sim_time_s"] - sim0, 2), "wall_s": round(time.perf_counter() - t0, 2)}
    robot.home()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "replay", "auto"], default="replay")
    ap.add_argument("--backend", choices=["fake", "http"], default="fake")
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--conditions", default="A,B,C,D,E,F")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--task", choices=["tray", "stack"], default="tray")
    ap.add_argument("--log", default=str(ROOT / "ch05" / "replay" / "lab05-4.jsonl"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    inner = None if args.mode == "replay" else OpenAIAdapter()
    model = ReplayAdapter(inner, args.log, mode=args.mode, model=None if inner else "gpt-6.2-astra")
    if args.backend == "fake":
        from backends.fake import FakeBackend
        backend = FakeBackend()
    else:
        from backends.http import HttpBackend
        backend = HttpBackend(args.url, timeout_s=120)
    robot = RobotAPI(backend, log_path=ROOT / "logs" / f"lab05-4_{args.backend}_actions.jsonl")
    out = Path(args.out or ROOT / "logs" / ("lab05-4_results.jsonl" if args.task == "tray" else "lab05-4_stack_results.jsonl"))
    out.unlink(missing_ok=True)
    # tray는 05-4를 처음 기록할 때의 키를 그대로 쓴다 (기록된 응답 재생)
    prefix = "lab05-4" if args.task == "tray" else "lab05-4/stack"
    extra = {} if args.task == "tray" else {"task_criteria": CRITERIA["stack"]}

    for cond in args.conditions.split(","):
        if cond == "F":  # E 조건을 학습용 seed에서 실행하고, 그 기록을 교훈으로 요약한다
            instr_e = build(CONDITIONS["E"], extra) + "\n" + ACTIONS
            train = [episode(robot, backend, model, "E-train", s, instr_e, prefix, args.task) for s in TRAIN_SEEDS]
            report = "\n\n".join(f"Episode {i + 1}: {'SUCCESS' if r['success'] else 'FAILURE'} "
                                 f"(block ended at {r['red_end_m']}, gripper holding={r['holding_at_end']})"
                                 + (f" green block at {r['green_end_m']}, {r['note']}" if args.task == "stack" else "") + "\n"
                                 + "\n".join(r["history"]) for i, r in enumerate(train))
            les = model.generate(ModelRequest(
                instructions="You review robot pick-and-place executions and write lessons for the next attempts.",
                prompt=f"Task: {STACK_TASK if args.task == 'stack' else TASK}\nContext the robot policy had:\n{instr_e}\n\nPast executions:\n{report}",
                output_schema=Lessons, replay_key=f"{prefix}/F/lessons"))
            extra["experience"] = "Lessons from past executions of this task:\n" + "\n".join(f"- {x}" for x in les.parsed.lessons)
            with out.open("a", encoding="utf-8") as f:
                print(json.dumps({"condition": "F-lessons", "train": [{k: r[k] for k in ("seed", "success", "red_end_m")} for r in train],
                                  "lessons": les.parsed.lessons, "input_tokens": les.input_tokens,
                                  "output_tokens": les.output_tokens}, ensure_ascii=False), file=f)
            print(f"[F 준비] 학습 seed 성공 {sum(r['success'] for r in train)}/{len(train)}, 교훈 {len(les.parsed.lessons)}개")
        instructions = build(CONDITIONS[cond], extra) + "\n" + ACTIONS
        print(f"== 조건 {cond}: 블록 {CONDITIONS[cond]} (지시문 약 {approx_tokens(instructions)}토큰)")
        for seed in range(args.seeds):
            rec = episode(robot, backend, model, cond, seed, instructions, prefix, args.task)
            rec["instruction_tokens_approx"] = approx_tokens(instructions)
            with out.open("a", encoding="utf-8") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            print(f"[{cond} seed={seed}] {'성공' if rec['success'] else '실패'} | 행동 {rec['actions']} (거절 {rec['rejected']}, "
                  f"실패 {rec['failed']}) | {rec['note'] or '트레이 중심 %.1fcm' % (rec['tray_center_err_m'] * 100)} | 토큰 {rec['input_tokens']}/{rec['output_tokens']}")


if __name__ == "__main__":
    main()
