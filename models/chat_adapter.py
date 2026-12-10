"""OpenAI 호환 Chat Completions API용 Model Adapter (책 09-3).

vLLM·SGLang·Ollama 같은 로컬 서빙 서버는 대부분 /v1/chat/completions를 제공합니다.
Responses API용 OpenAIAdapter와 요청 형식만 다르고, Harness가 쓰는 ModelRequest·ModelResponse는 같습니다.
그래서 Harness 코드를 고치지 않고 어댑터만 바꿔 끼우면 로컬 모델로 같은 실험을 돌릴 수 있습니다.

    from models import ChatAdapter
    model = ChatAdapter("Qwen/Qwen3.5-4B", base_url="http://127.0.0.1:8000/v1")

extra_body: 서버별 옵션. 예) vLLM에서 Qwen 계열의 생각 모드를 끄려면
    {"chat_template_kwargs": {"enable_thinking": False}}
"""
from __future__ import annotations

import json
import time

from openai import OpenAI

from .base import ModelRequest, ModelResponse, T, ToolCall
from .openai_adapter import image_to_data_url, strict_schema


class ChatAdapter:
    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", extra_body: dict | None = None,
                 temperature: float | None = None, client: OpenAI | None = None):
        self.model = model
        self.client = client or OpenAI(base_url=base_url, api_key=api_key)
        self.extra_body = extra_body or {}
        self.temperature = temperature

    def build_messages(self, request: ModelRequest) -> list[dict]:
        content = [{"type": "text", "text": request.prompt}]
        for img in request.images:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(img.path)}})
        msgs = [{"role": "system", "content": request.instructions},
                {"role": "user", "content": content if request.images else request.prompt}]
        for h in request.history:  # 중립 형식 → Chat Completions 메시지
            if h["type"] == "text":
                msgs.append({"role": h["role"], "content": h["text"]})
            elif h["type"] == "tool_call":
                msgs.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": h["id"], "type": "function",
                     "function": {"name": h["name"], "arguments": json.dumps(h["arguments"], ensure_ascii=False)}}]})
            elif h["type"] == "tool_result":
                msgs.append({"role": "tool", "tool_call_id": h["id"], "content": h["output"]})
        return msgs

    def generate(self, request: ModelRequest[T]) -> ModelResponse[T]:
        kwargs = {"model": self.model, "messages": self.build_messages(request)}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if request.tools:
            kwargs["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                 "parameters": strict_schema(t.parameters)}}
                               for t in request.tools]
            kwargs["tool_choice"] = "auto"
            kwargs["parallel_tool_calls"] = False
        if request.output_schema is not None:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": request.output_schema.__name__, "schema": strict_schema(request.output_schema), "strict": True}}
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs, extra_body=self.extra_body or None)
        latency = time.perf_counter() - t0

        msg = resp.choices[0].message
        text = msg.content or ""
        parsed = None
        if request.output_schema is not None and text:
            parsed = request.output_schema.model_validate_json(text)
        calls = []
        for i, c in enumerate(msg.tool_calls or []):
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:  # 작은 모델은 깨진 JSON을 낼 수 있다. 빈 인자로 넘기면 도구가 오류를 돌려준다
                args = {"_invalid_json": c.function.arguments}
            calls.append(ToolCall(id=c.id or f"call_{i}", name=c.function.name, arguments=args))
        usage = resp.usage
        return ModelResponse(text=text, parsed=parsed, model=resp.model or self.model, latency_s=round(latency, 3),
                             input_tokens=getattr(usage, "prompt_tokens", None),
                             output_tokens=getattr(usage, "completion_tokens", None), tool_calls=calls)
