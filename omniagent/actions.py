from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ActionName = Literal["tap", "type", "swipe", "press", "wait", "done"]


@dataclass(frozen=True)
class AgentAction:
    name: ActionName
    args: dict[str, Any]
    thought: str = ""

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "AgentAction":
        name = payload.get("action")
        if name not in {"tap", "type", "swipe", "press", "wait", "done"}:
            raise ValueError(f"Unsupported action: {name!r}")

        args = payload.get("args", {})
        if not isinstance(args, dict):
            raise ValueError("Action args must be an object")

        thought = payload.get("thought", "")
        return cls(name=name, args=args, thought=str(thought))
