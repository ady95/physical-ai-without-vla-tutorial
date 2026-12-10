"""OpenAI Responses API용 Model Adapter (책 02-3).

환경변수
- OPENAI_API_KEY : API 키 (필수)
- OPENAI_MODEL   : 모델 이름 (기본 gpt-6.2-astra)
- OPENAI_BASE_URL: 다른 OpenAI 호환 엔드포인트를 쓸 때만 지정
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time

from openai import OpenAI

from .base import ModelRequest, ModelResponse, T, ToolCall

DEFAULT_MODEL = "gpt-6.2-astra"


def image_to_data_url(path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


class OpenAIAdapter:
    def __init__(self, model: str | None = None, client: OpenAI | None = None, reasoning_effort: str | None = None):
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        self.client = client or OpenAI()
        self.reasoning_effort = reasoning_effort  # 09-4: "low" | "medium" | "high". None이면 API 기본값

    def build_input(self, request: ModelRequest) -> list[dict]:
        content = [{"type": "input_text", "text": request.prompt}]
        for img in request.images:
            content.append({"type": "input_image", "image_url": image_to_data_url(img.path), "detail": img.detail})
        items = [{"role": "user", "content": content}]
        for h in request.history:  # 06-1: 중립 형식의 대화를 Responses API 항목으로 바꾼다
            if h["type"] == "text":
                items.append({"role": h["role"], "content": h["text"]})
            elif h["type"] == "tool_call":
                items.append({"type": "function_call", "call_id": h["id"], "name": h["name"],
                              "arguments": json.dumps(h["arguments"], ensure_ascii=False)})
            elif h["type"] == "tool_result":
                items.append({"type": "function_call_output", "call_id": h["id"], "output": h["output"]})
        return items

    def generate(self, request: ModelRequest[T]) -> ModelResponse[T]:
        kwargs = {"model": self.model, "instructions": request.instructions, "input": self.build_input(request)}
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if request.tools:
            kwargs["tools"] = [{"type": "function", "name": t.name, "description": t.description,
                                "parameters": strict_schema(t.parameters), "strict": True} for t in request.tools]
            kwargs["parallel_tool_calls"] = False  # 한 번에 도구 하나: 결과를 보고 다음을 정하게 한다
        if request.output_schema is not None:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.output_schema.__name__,
                    "schema": strict_schema(request.output_schema),
                    "strict": True,
                }
            }
        t0 = time.perf_counter()
        resp = self.client.responses.create(**kwargs)
        latency = time.perf_counter() - t0

        text = resp.output_text
        parsed = request.output_schema.model_validate_json(text) if request.output_schema and text else None
        calls = [ToolCall(id=o.call_id, name=o.name, arguments=json.loads(o.arguments or "{}"))
                 for o in resp.output if getattr(o, "type", "") == "function_call"]
        usage = resp.usage
        return ModelResponse(
            text=text,
            parsed=parsed,
            model=getattr(resp, "model", self.model),
            latency_s=round(latency, 3),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            tool_calls=calls,
            cached_input_tokens=getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None),
        )


def strict_schema(model_cls) -> dict:
    """Pydantic JSON Schema를 strict 구조화 출력 규칙에 맞춘다.

    strict 모드는 모든 object에 additionalProperties=false와 모든 속성의 required를 요구한다.
    """
    schema = model_cls.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema
