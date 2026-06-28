# OmniAgent Android

An Android AI agent that observes a device with screenshots, converts the screenshot into structured state with a VLM, asks an LLM planner for the next step, then executes structured UI actions with `uiautomator2`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python3 -m uiautomator2 init
```

Set an API key for any OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY="..."
# Optional:
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OMNIAGENT_MODEL="gpt-4.1-mini"
export OMNIAGENT_VLM_MODEL="gpt-4.1-mini"
export OMNIAGENT_LLM_MODEL="gpt-4.1-mini"
```

Use a VLM model that supports image input. The LLM planner only receives text produced by the VLM observer.

Connect a device or emulator with ADB enabled, then run:

```bash
omniagent-android "Open Settings and turn on dark mode"
```

For a specific device:

```bash
omniagent-android "Open YouTube and search for lo-fi" --device SERIAL_OR_IP
```

To use different observer and planner models:

```bash
omniagent-android "enable dark mode in settings" --vlm-model IMAGE_MODEL --llm-model TEXT_MODEL
```

The terminal displays each step's current app, screen size, screenshot observation status, VLM state, planner thought, and selected action. Use `--no-state` to return to compact one-line step logs.

## Supported Actions

- `tap`
- `type`
- `swipe`
- `press`
- `wait`
- `done`

The agent intentionally does not dump or send XML/accessibility hierarchy. The VLM observes only screenshots; the LLM planner receives only the VLM's structured text state and chooses coordinate-based actions.
