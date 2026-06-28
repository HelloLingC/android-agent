from __future__ import annotations

from dataclasses import dataclass

from omniagent.actions import AgentAction
from omniagent.device import AndroidDevice
from omniagent.llm import LLMPlanner
from omniagent.state_display import TerminalStateDisplay
from omniagent.vlm import VLMObserver


@dataclass
class AgentResult:
    completed: bool
    steps: int
    history: list[str]


class AndroidAgent:
    def __init__(
        self,
        device: AndroidDevice,
        observer: VLMObserver,
        planner: LLMPlanner,
        max_steps: int = 20,
        state_display: TerminalStateDisplay | None = None,
    ) -> None:
        self.device = device
        self.observer = observer
        self.planner = planner
        self.max_steps = max_steps
        self.state_display = state_display

    def run(self, goal: str) -> AgentResult:
        history: list[str] = []

        for step in range(1, self.max_steps + 1):
            observation = self.device.observe()
            if self.state_display:
                self.state_display.show_observation(step, self.max_steps, observation)

            visual_state = self.observer.observe(goal, observation, history)
            if self.state_display:
                self.state_display.show_visual_state(visual_state)

            action = self.planner.next_action(goal, visual_state, history)
            if self.state_display:
                self.state_display.show_action(action)

            history.append(self._history_line(step, action))
            if not self.state_display:
                print(history[-1], flush=True)

            should_continue = self.device.perform(action)
            if not should_continue:
                result = AgentResult(completed=True, steps=step, history=history)
                if self.state_display:
                    self.state_display.show_result(result.completed, result.steps)
                return result

        result = AgentResult(completed=False, steps=self.max_steps, history=history)
        if self.state_display:
            self.state_display.show_result(result.completed, result.steps)
        return result

    @staticmethod
    def _history_line(step: int, action: AgentAction) -> str:
        detail = f"step={step} action={action.name} args={action.args}"
        if action.thought:
            return f"{detail} thought={action.thought}"
        return detail
