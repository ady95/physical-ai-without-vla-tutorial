"""실행 로그: Robot API 호출 하나를 JSONL 한 줄로 남긴다 (책 02-4).

검증에서 거절된 호출도 남긴다. 07장의 경험 메모리와 10장의 벤치마크가 이 로그를 읽는다.
"""
import json
import time
from pathlib import Path


class ActionLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if not self.path:
            return
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with self.path.open("a", encoding="utf-8") as f:
            print(json.dumps(line, ensure_ascii=False), file=f)
