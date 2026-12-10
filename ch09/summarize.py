"""09장 결과 파일을 방식·시나리오별 표로 요약한다.

    python ch09/summarize.py logs/lab09-2_results.jsonl
    python ch09/summarize.py logs/lab09-3_results.jsonl --by model,method,scenario
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    out = []
    for g, rs in groups.items():
        n = len(rs)
        ok = sum(r["success"] for r in rs)
        calls = sum(r["model_calls"] for r in rs)
        tin = sum(r["input_tokens"] or 0 for r in rs)
        tout = sum(r["output_tokens"] or 0 for r in rs)
        lat = sum(r["model_latency_s"] or 0 for r in rs)
        dist = [r for r in rs if r.get("disturbance")]
        out.append({
            **dict(zip(keys, g)), "n": n, "success": ok,
            "calls_per_ep": round(calls / n, 1),
            "in_tok_per_ep": round(tin / n), "out_tok_per_ep": round(tout / n),
            "in_tok_per_success": round(tin / ok) if ok else None,
            "cached_share": round(sum(r.get("cached_input_tokens") or 0 for r in rs) / tin, 2) if tin else None,
            "latency_per_call_s": round(lat / calls, 2) if calls else None,
            "wall_s": round(sum(r["wall_s"] for r in rs) / n, 1), "sim_s": round(sum(r["sim_s"] for r in rs) / n, 1),
            "actions": round(sum(r.get("actions") or 0 for r in rs) / n, 1),
            "failed_actions": sum(r.get("failed_actions") or 0 for r in rs),
            "guard_rejections": sum(r["guard_rejections"] for r in rs),
            "disturbed": len(dist), "recovered": sum(r["success"] for r in dist),
            "others_moved_eps": sum(any(v > 0.01 for v in (r.get("others_moved_m") or {}).values()) for r in rs),
            "skill_eps": sum((r.get("skill_calls") or 0) > 0 for r in rs),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--by", default="method,scenario")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    for s in summarize(rows, args.by.split(",")):
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
