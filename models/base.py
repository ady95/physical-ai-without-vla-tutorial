"""Model Adapter 공통 인터페이스 (책 02-3).

하네스는 이 인터페이스만 알고, 어떤 회사의 어떤 모델인지는 모른다.
모델을 바꾸려면 어댑터만 바꾸면 된다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class ImageInput:
    """모델에 보낼 이미지 한 장."""

    path: Path
    detail: str = "auto"  # "low" | "high" | "auto"


@dataclass
class ToolSpec:
    """모델에게 보여 줄 도구 하나 (06-1). 인자는 Pydantic 모델로 정의한다."""

    name: str
    description: str
    parameters: type[BaseModel]


@dataclass
class ToolCall:
    """모델이 요청한 도구 호출 하나."""

    id: str
    name: str
    arguments: dict


@dataclass
class ModelRequest(Generic[T]):
    """모델 호출 한 번에 필요한 모든 것."""

    instructions: str  # 시스템 지시 (역할, 규칙)
    prompt: str  # 이번 호출의 질문 (history가 있으면 대화의 첫 질문)
    images: list[ImageInput] = field(default_factory=list)
    output_schema: type[T] | None = None  # Pydantic 모델 → JSON Schema 구조화 출력
    replay_key: str | None = None  # Record & Replay 키를 직접 정할 때 (02-5: 프롬프트에 매번 다른 로봇 상태가 들어가는 경우)
    tools: list[ToolSpec] = field(default_factory=list)  # 06-1: 모델이 부를 수 있는 도구
    # 06-1: prompt 뒤에 이어지는 대화. 회사마다 형식이 다르므로 중립 형식으로 적고 어댑터가 바꾼다.
    #   {"type": "text", "role": "assistant"|"user", "text": ...}
    #   {"type": "tool_call", "id": ..., "name": ..., "arguments": {...}}
    #   {"type": "tool_result", "id": ..., "output": "..."}
    history: list[dict] = field(default_factory=list)


@dataclass
class ModelResponse(Generic[T]):
    """모델 응답 + 실험 기록에 필요한 메타데이터."""

    text: str
    parsed: T | None
    model: str
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None
    replayed: bool = False  # Record & Replay로 재생된 응답이면 True
    raw: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)  # 06-1: 모델이 요청한 도구 호출 (없으면 빈 목록)
    cached_input_tokens: int | None = None  # 09-4: 입력 토큰 중 프롬프트 캐시에서 읽은 양 (API가 알려 줄 때만)


class ModelAdapter(Protocol):
    """모든 Model Adapter가 구현하는 메서드."""

    model: str

    def generate(self, request: ModelRequest[T]) -> ModelResponse[T]: ...
