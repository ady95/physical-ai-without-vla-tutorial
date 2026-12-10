"""09-4. 결과 파일에서 에피소드당·성공당 토큰과 비용을 계산한다.

    python ch09/cost.py logs/lab09-2_results.jsonl
    python ch09/cost.py logs/lab09-2_results.jsonl --price-in 1.25 --price-out 10   # 100만 토큰당 단가(달러)

단가는 실험 시점의 공식 가격표에서 직접 넣는다. 캐시 적중 입력에 할인 단가가 있으면 --price-cached로 따로 준다.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--by", default="method")
    ap.add_argument("--price-in", type=float, default=None, help="입력 100만 토큰당 단가")
    ap.add_argument("--price-out", type=float, default=None, help="출력 100만 토큰당 단가")
    ap.add_argument("--price-cached", type=float, default=None, help="캐시 적중 입력 100만 토큰당 단가 (없으면 입력 단가)")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in args.by.split(","))].append(r)
    for g, rs in groups.items():
        n, ok = len(rs), sum(r["success"] for r in rs)
        tin = sum(r["input_tokens"] or 0 for r in rs)
        tcached = sum(r.get("cached_input_tokens") or 0 for r in rs)
        tout = sum(r["output_tokens"] or 0 for r in rs)
        line = {"group": "/".join(map(str, g)), "episodes": n, "success": ok,
                "in_per_ep": round(tin / n), "in_per_success": round(tin / ok) if ok else None,
                "out_per_ep": round(tout / n), "out_per_success": round(tout / ok) if ok else None}
        if args.price_in is not None and args.price_out is not None:
            pc = args.price_cached if args.price_cached is not None else args.price_in
            usd = ((tin - tcached) * args.price_in + tcached * pc + tout * args.price_out) / 1e6
            line.update(usd_total=round(usd, 4), usd_per_ep=round(usd / n, 5),
                        usd_per_success=round(usd / ok, 5) if ok else None)
        print(json.dumps(line, ensure_ascii=False))


if __name__ == "__main__":
    main()
