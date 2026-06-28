from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from omniagent.device import DeviceObservation
    from openai import OpenAI


SYSTEM_PROMPT = """You are an Android visual observer.
You receive a screenshot of the current Android screen.
Describe only what is visible. Do not choose the next action.

Return only JSON with this schema:
{
  "screen_summary": "brief description of the current screen",
  "visible_text": ["text visible on screen"],
  "controls": [
    {
      "label": "visible label or icon description",
      "type": "button | switch | text_field | list_item | tab | icon | other",
      "center_x": number,
      "center_y": number,
      "state": "on | off | selected | disabled | unknown"
    }
  ],
  "notes": ["short observation notes"]
}

Coordinates must be absolute pixels in the screenshot.
If a coordinate is uncertain, estimate the center of the visible control.
Do not infer hidden settings or off-screen content.
"""


@dataclass
class VisualState:
    screen_size: tuple[int, int]
    current_app: str
    screen_summary: str
    visible_text: list[str]
    controls: list[dict[str, Any]]
    notes: list[str]

    @classmethod
    def from_json(cls, payload: dict[str, Any], observation: "DeviceObservation") -> "VisualState":
        return cls(
            screen_size=observation.screen_size,
            current_app=observation.current_app,
            screen_summary=str(payload.get("screen_summary", "")),
            visible_text=cls._string_list(payload.get("visible_text", [])),
            controls=cls._control_list(payload.get("controls", [])),
            notes=cls._string_list(payload.get("notes", [])),
        )

    def to_prompt(self) -> str:
        width, height = self.screen_size
        return json.dumps(
            {
                "screen_size": {"width": width, "height": height},
                "current_app": self.current_app,
                "screen_summary": self.screen_summary,
                "visible_text": self.visible_text,
                "controls": self.controls,
                "notes": self.notes,
            },
            ensure_ascii=True,
            indent=2,
        )

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if str(item).strip()]

    @staticmethod
    def _control_list(value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)]


@dataclass
class VLMObserver:
    model: str
    client: "OpenAI"

    @classmethod
    def from_env(cls, model: str | None = None) -> "VLMObserver":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required")

        base_url = os.getenv("OPENAI_BASE_URL")
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        return cls(model=model or os.getenv("OMNIAGENT_VLM_MODEL") or os.getenv("OMNIAGENT_MODEL", "gpt-4.1-mini"), client=client)

    def observe(self, goal: str, observation: "DeviceObservation", history: list[str]) -> VisualState:
        user_prompt = (
            f"Goal: {goal}\n\n"
            f"Previous steps:\n{self._format_history(history)}\n\n"
            f"Device metadata:\n{observation.to_prompt()}\n\n"
            "Describe the visible screen for a separate planner."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": observation.image_data_url()},
                        },
                    ],
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        content = response.choices[0].message.content or "{}"
        return VisualState.from_json(json.loads(content), observation)

    @staticmethod
    def _format_history(history: list[str]) -> str:
        return "\n".join(history[-12:]) if history else "None"
