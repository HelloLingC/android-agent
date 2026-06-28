from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from omniagent.actions import AgentAction

if TYPE_CHECKING:
    from omniagent.device import DeviceObservation
    from omniagent.vlm import VisualState


@dataclass(frozen=True)
class TerminalStateDisplay:
    def show_observation(self, step: int, max_steps: int, observation: "DeviceObservation") -> None:
        width, height = observation.screen_size
        print("\n" + "=" * 72, flush=True)
        print(f"Step {step}/{max_steps}", flush=True)
        print(f"App: {observation.current_app}", flush=True)
        print(f"Screen: {width}x{height}", flush=True)
        print("Observation: VLM screenshot only", flush=True)
        print(f"Screenshot: {len(observation.screenshot_png_base64)} base64 chars", flush=True)

    def show_visual_state(self, visual_state: "VisualState") -> None:
        print("VLM State:", flush=True)
        if visual_state.screen_summary:
            print(f"  Summary: {visual_state.screen_summary}", flush=True)

        if visual_state.visible_text:
            text = ", ".join(visual_state.visible_text[:8])
            suffix = "" if len(visual_state.visible_text) <= 8 else f" ... {len(visual_state.visible_text) - 8} more"
            print(f"  Text: {text}{suffix}", flush=True)

        if visual_state.controls:
            print("  Controls:", flush=True)
            for control in visual_state.controls[:8]:
                label = control.get("label", "unknown")
                kind = control.get("type", "other")
                x = control.get("center_x", "?")
                y = control.get("center_y", "?")
                state = control.get("state", "unknown")
                print(f"    - {label} ({kind}) at ({x}, {y}) state={state}", flush=True)
            if len(visual_state.controls) > 8:
                print(f"    ... {len(visual_state.controls) - 8} more", flush=True)

    def show_action(self, action: AgentAction) -> None:
        if action.thought:
            print(f"Thought: {action.thought}", flush=True)
        print(f"Action: {action.name} {action.args}", flush=True)

    def show_result(self, completed: bool, steps: int) -> None:
        status = "completed" if completed else "stopped"
        print("=" * 72, flush=True)
        print(f"State: {status} after {steps} step(s)", flush=True)
