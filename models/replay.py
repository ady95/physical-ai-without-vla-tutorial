"""Record & Replay 어댑터 (책 02-3).

다른 어댑터를 감싸서, 모델 응답을 JSONL 파일에 기록하거나(record) 기록된 응답을 재생한다(replay).
- record: 실제 모델을 호출하고 응답을 파일에 추가한다
- replay: 모델을 호출하지 않고 같은 요청의 기록된 응답을 돌려준다 (Free Mode, API 비용 0)
- auto  : 기록이 있으면 재생, 없으면 호출 후 기록

요청이 같은지는 모델 이름, 지시문, 질문, 이미지 내용, 출력 스키마의 해시로 판단한다.
request.replay_key가 있으면 질문과 이미지 대신 그 키를 쓴다. 질문에 로봇 상태처럼 실행마다 조금씩 달라지는
값이 들어가도 같은 단계의 기록을 재생할 수 있게 하기 위해서다 (책 02-5).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .base import ModelAdapter, ModelRequest, ModelResponse, T, ToolCall


def request_key(model: str, request: ModelRequest) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(request.instructions.encode())
    if request.replay_key is not None:
        h.update(b"replay_key:" + request.replay_key.encode())
    else:
        h.update(request.prompt.encode())
    for img in ([] if request.replay_key is not None else request.images):
        h.update(hashlib.sha256(Path(img.path).read_bytes()).digest())
        h.update(img.detail.encode())
    if request.output_schema is not None:
        h.update(json.dumps(request.output_schema.model_json_schema(), sort_keys=True).encode())
    if request.tools:  # 06-1. 도구가 없는 요청의 키는 예전과 같다
        h.update(("tools:" + ",".join(t.name for t in request.tools)).encode())
    return h.hexdigest()[:16]


class ReplayAdapter:
    def __init__(self, inner: ModelAdapter | None, log_path: str | Path, mode: str = "auto", model: str | None = None):
        if mode not in ("record", "replay", "auto"):
            raise ValueError(mode)
        if inner is None and mode != "replay":
            raise ValueError("record/auto 모드에는 실제 어댑터가 필요합니다")
        self.inner = inner
        self.model = model or inner.model
        self.mode = mode
        self.log_path = Path(log_path)
        self._cache = self._load()

    def _load(self) -> dict[str, dict]:
        cache = {}
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["key"]] = rec
        return cache

    def generate(self, request: ModelRequest[T]) -> ModelResponse[T]:
        key = request_key(self.model, request)
        if self.mode in ("replay", "auto") and key in self._cache:
            rec = self._cache[key]
            parsed = request.output_schema.model_validate_json(rec["text"]) if request.output_schema and rec["text"] else None
            calls = [ToolCall(**c) for c in rec.get("tool_calls", [])]
            return ModelResponse(text=rec["text"], parsed=parsed, model=rec["model"], latency_s=rec["latency_s"],
                                 input_tokens=rec["input_tokens"], output_tokens=rec["output_tokens"], replayed=True,
                                 tool_calls=calls, cached_input_tokens=rec.get("cached_input_tokens"))
        if self.mode == "replay":
            raise KeyError(f"기록된 응답이 없습니다 (key={key}). record 모드로 먼저 실행하세요.")

        resp = self.inner.generate(request)
        rec = {
            "key": key,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": resp.model,
            "prompt": request.prompt,
            "text": resp.text,
            "latency_s": resp.latency_s,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
        }
        if resp.cached_input_tokens is not None:  # 09-4
            rec["cached_input_tokens"] = resp.cached_input_tokens
        if resp.tool_calls:  # 06-1: 도구 호출도 함께 기록해야 재생할 수 있다
            rec["tool_calls"] = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._cache[key] = rec
        return resp
