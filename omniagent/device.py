from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omniagent.actions import AgentAction


@dataclass(frozen=True)
class DeviceObservation:
    screen_size: tuple[int, int]
    current_app: str
    screenshot_png_base64: str
    screenshot_mime: str = "image/png"

    def to_prompt(self) -> str:
        width, height = self.screen_size
        return (
            f"Screen size: {width}x{height}\n"
            f"Current app: {self.current_app}\n"
            "Observation: screenshot only. No XML/accessibility hierarchy is available.\n"
            "Use the image to infer visible controls and choose screen coordinates."
        )

    def image_data_url(self) -> str:
        return f"data:{self.screenshot_mime};base64,{self.screenshot_png_base64}"


class AndroidDevice:
    def __init__(self, serial_or_url: str | None = None) -> None:
        import uiautomator2 as u2

        self.device = u2.connect(serial_or_url) if serial_or_url else u2.connect()

    def observe(self) -> DeviceObservation:
        info = self.device.info
        screen_size = (int(info.get("displayWidth", 0)), int(info.get("displayHeight", 0)))
        app = self.device.app_current() or {}
        package = app.get("package", "unknown")
        activity = app.get("activity", "unknown")
        return DeviceObservation(
            screen_size=screen_size,
            current_app=f"{package}/{activity}",
            screenshot_png_base64=self._screenshot_png_base64(),
        )

    def perform(self, action: AgentAction) -> bool:
        handler = getattr(self, f"_perform_{action.name}")
        return bool(handler(**action.args))

    def _perform_tap(self, x: int | float, y: int | float, **_: Any) -> bool:
        self.device.click(float(x), float(y))
        return True

    def _perform_type(self, text: str, clear: bool = False, **_: Any) -> bool:
        if clear:
            self.device.clear_text()
        self.device.send_keys(text)
        return True

    def _perform_swipe(
        self,
        x1: int | float,
        y1: int | float,
        x2: int | float,
        y2: int | float,
        duration: float = 0.2,
        **_: Any,
    ) -> bool:
        self.device.swipe(float(x1), float(y1), float(x2), float(y2), duration=self._gesture_seconds(duration))
        return True

    def _perform_press(self, key: str, **_: Any) -> bool:
        self.device.press(key)
        return True

    def _perform_wait(self, seconds: float = 1.0, **_: Any) -> bool:
        time.sleep(max(0.0, float(seconds)))
        return True

    def _perform_done(self, **_: Any) -> bool:
        return False

    def _screenshot_png_base64(self) -> str:
        screenshot = self._take_screenshot()
        png_bytes = self._screenshot_to_png_bytes(screenshot)
        return base64.b64encode(png_bytes).decode("ascii")

    def _take_screenshot(self) -> Any:
        try:
            return self.device.screenshot(format="pillow")
        except TypeError:
            return self.device.screenshot()

    @staticmethod
    def _screenshot_to_png_bytes(screenshot: Any) -> bytes:
        if isinstance(screenshot, bytes):
            return screenshot

        if isinstance(screenshot, str):
            return Path(screenshot).read_bytes()

        if hasattr(screenshot, "save"):
            buffer = io.BytesIO()
            screenshot.save(buffer, format="PNG")
            return buffer.getvalue()

        raise TypeError(f"Unsupported screenshot type: {type(screenshot).__name__}")

    @staticmethod
    def _gesture_seconds(duration: int | float) -> float:
        value = float(duration)
        if value > 10:
            value = value / 1000.0
        return min(max(value, 0.05), 2.0)
