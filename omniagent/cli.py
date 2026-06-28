from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an Android AI agent using uiautomator2, a VLM observer, and an LLM planner.")
    parser.add_argument("goal", help="Task for the Android agent to complete.")
    parser.add_argument("--device", help="ADB serial, device IP, or uiautomator2 URL.")
    parser.add_argument("--model", help="Default model for both VLM and LLM. Defaults to OMNIAGENT_MODEL or gpt-4.1-mini.")
    parser.add_argument("--vlm-model", help="Model for screenshot observation. Defaults to OMNIAGENT_VLM_MODEL or --model.")
    parser.add_argument("--llm-model", help="Model for text planning. Defaults to OMNIAGENT_LLM_MODEL or --model.")
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum action steps before stopping.")
    parser.add_argument("--no-state", action="store_true", help="Disable terminal state display.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        from omniagent.agent import AndroidAgent
        from omniagent.device import AndroidDevice
        from omniagent.llm import LLMPlanner
        from omniagent.state_display import TerminalStateDisplay
        from omniagent.vlm import VLMObserver

        device = AndroidDevice(args.device)
        observer = VLMObserver.from_env(args.vlm_model or args.model)
        planner = LLMPlanner.from_env(args.llm_model or args.model)
        state_display = None if args.no_state else TerminalStateDisplay()
        result = AndroidAgent(
            device=device,
            observer=observer,
            planner=planner,
            max_steps=args.max_steps,
            state_display=state_display,
        ).run(args.goal)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if result.completed:
        print(f"completed in {result.steps} step(s)")
        return 0

    print(f"stopped after max steps: {result.steps}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
