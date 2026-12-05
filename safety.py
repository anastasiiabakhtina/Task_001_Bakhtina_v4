import time
import json
from dataclasses import dataclass, field
from typing import Any

MEDICAL_DISCLAIMER = (
    "⚠️ **Медичне застереження:** Надана інформація має виключно довідковий та "
    "освітній характер і не є медичним діагнозом чи призначенням лікування. "
    "Для встановлення точного діагнозу та підбору терапії обов'язково зверніться до лікаря."
)


def ensure_disclaimer(response_text: str) -> str:
    """Output Guardrail: гарантує наявність стандартного медичного дисклеймера наприкінці відповіді."""
    text = (response_text or "").strip()
    if "⚠️ **Медичне застереження:**" in text:
        return text
    return f"{text}\n\n---\n{MEDICAL_DISCLAIMER}"


class LoopDetector:
    """Виявляє повторювані виклики одного й того ж інструмента з ідентичними аргументами."""

    def __init__(self, max_repeats: int = 2) -> None:
        self.max_repeats = max_repeats
        self._counts: dict[str, int] = {}

    def record_and_check(self, tool_name: str, args: dict[str, Any]) -> bool:
        key = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key] > self.max_repeats


@dataclass
class StopController:
    """Контролює обмеження кроків, часу виконання та зациклення агента."""

    max_steps: int = 10
    timeout_sec: float = 120.0
    max_repeats: int = 2
    steps: int = 0
    start_time: float = field(default_factory=time.monotonic)
    loop_detector: LoopDetector = field(init=False)
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        self.loop_detector = LoopDetector(max_repeats=self.max_repeats)

    def step(self) -> tuple[bool, str | None]:
        """Фіксує черговий крок і перевіряє ліміти."""
        self.steps += 1
        elapsed = time.monotonic() - self.start_time

        if elapsed > self.timeout_sec:
            self.stop_reason = f"Перевищено ліміт часу ({self.timeout_sec:.0f} с)"
            return False, self.stop_reason

        if self.steps > self.max_steps:
            self.stop_reason = f"Перевищено максимальну кількість кроків ({self.max_steps})"
            return False, self.stop_reason

        return True, None

    def check_tool_loop(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str | None]:
        """Перевіряє, чи не зациклився агент на одному й тому ж виклику."""
        if self.loop_detector.record_and_check(tool_name, args):
            self.stop_reason = f"Виявлено зациклення на інструменті '{tool_name}'"
            return False, self.stop_reason
        return True, None