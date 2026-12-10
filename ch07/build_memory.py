"""07-1. 06장 실험 결과에서 경험 레코드를 뽑아 Memory에 저장한다 (lab07-1).

    python ch07/build_memory.py                                   # logs/lab06_results.jsonl → ch07/memory/experiences.jsonl
    python ch07/build_memory.py --sqlite ch07/memory/experiences.sqlite --query "초록 블록을 파란 트레이에 넣어."

저장소에는 저자가 Isaac Sim에서 얻은 결과로 만든 experiences.jsonl이 들어 있다. 가짜 로봇 결과로 다시 만들면
내용이 달라지므로, 책의 수치를 재현하려면 이 파일을 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.memory import MemoryManager, to_experience  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "logs" / "lab06_results.jsonl"))
    ap.add_argument("--jsonl", default=str(ROOT / "ch07" / "memory" / "experiences.jsonl"))
    ap.add_argument("--sqlite", default=":memory:")
    ap.add_argument("--query", default=None, help="저장한 뒤 이 과제로 검색해 본다")
    ap.add_argument("--obj", default="red_block")
    args = ap.parse_args()
    mem = MemoryManager(args.sqlite)
    if Path(args.results).exists():
        for line in open(args.results, encoding="utf-8"):
            mem.add(to_experience(json.loads(line), source="lab06"))
        mem.export_jsonl(args.jsonl)
        print(f"경험 {len(mem)}건 저장 → {args.jsonl}")
    else:
        print(f"{args.results} 없음 — 저장소의 {args.jsonl}을 읽습니다")
        mem.import_jsonl(args.jsonl)
    ok = sum(e["success"] for e in mem.all())
    print(f"성공 {ok}건, 실패 {len(mem) - ok}건")
    if args.query:
        hits = mem.search(args.query, obj=args.obj, k=3)
        print(mem.format_for_prompt(hits))


if __name__ == "__main__":
    main()
