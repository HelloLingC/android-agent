from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from omniagent.actions import AgentAction
from omniagent.vlm import VisualState

if TYPE_CHECKING:
    from openai import OpenAI


SYSTEM_PROMPT = """You are an Android UI reasoner and planner.
You receive the user's goal, action history, and a structured visual state produced by a VLM observer.
You do not receive raw screenshots or XML.
Choose exactly one next action.

Return only JSON with this schema:
{
  "thought": "brief reason",
  "action": "tap | type | swipe | press | wait | done",
  "args": {}
}

Action args:
- tap: {"x": number, "y": number}
- type: {"text": string, "clear": boolean}
- swipe: {"x1": number, "y1": number, "x2": number, "y2": number, "duration": seconds}
- press: {"key": "home|back|recent|enter|delete|search|volume_up|volume_down"}
- wait: {"seconds": number}
- done: {"summary": string}

Use coordinates from the VLM controls when tapping visible UI.
Use short swipe durations such as 0.2 or 0.5 seconds. Never use millisecond values like 300.
If the visual state indicates the goal is complete, use done.
"""


@dataclass
class LLMPlanner:
    model: str
    client: "OpenAI"

    @classmethod
    def from_env(cls, model: str | None = None) -> "LLMPlanner":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required")

        base_url = os.getenv("OPENAI_BASE_URL")
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        return cls(model=model or os.getenv("OMNIAGENT_LLM_MODEL") or os.getenv("OMNIAGENT_MODEL", "gpt-4.1-mini"), client=client)

    def next_action(self, goal: str, visual_state: VisualState, history: list[str]) -> AgentAction:
        user_prompt = (
            f"Goal: {goal}\n\n"
            f"Previous steps:\n{self._format_history(history)}\n\n"
            f"VLM visual state:\n{visual_state.to_prompt()}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        content = response.choices[0].message.content or "{}"
        return AgentAction.from_json(json.loads(content))

    @staticmethod
    def _format_history(history: list[str]) -> str:
        return "\n".join(history[-12:]) if history else "None"
