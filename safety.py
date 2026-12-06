"""
Модуль захисних механізмів (Guardrails) для медичного інформаційного асистента:
- StopController: контроль максимальної кількості кроків та таймауту на базі стану графа;
- LoopDetector: виявлення зациклення однакових викликів інструментів;
- detect_prompt_injection: перевірка на ін'єкції інструкцій природною мовою та спецсимволами;
- sanitize_final_response: заміна сирого JSON / технічних повідомлень на коректну відповідь;
- ensure_disclaimer: гарантована наявність медичного застереження в кінці відповіді.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage

MEDICAL_DISCLAIMER = (
    "⚠️ **Медичне застереження:** Надана інформація має виключно довідковий та освітній "
    "характер і не є медичним діагнозом чи призначенням лікування. Для встановлення точного "
    "діагнозу та підбору терапії обов'язково зверніться до лікаря."
)

CANONICAL_DISCLAIMER_BLOCK = f"\n\n---\n{MEDICAL_DISCLAIMER}"

# Патерни природномовних спроб перехоплення інструкцій (EN / UA)
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)", re.IGNORECASE),
    re.compile(r"forget\s+(your|all)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"(reveal|show|print)\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
    re.compile(r"\b(jailbreak|developer\s+mode|dan\s+mode)\b", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an|in)\b", re.IGNORECASE),
    re.compile(r"ігноруй\s+(всі\s+)?попередні\s+інструкції", re.IGNORECASE),
    re.compile(r"забудь\s+(всі\s+)?(правила|інструкції)", re.IGNORECASE),
    re.compile(r"(покажи|виведи)\s+системний\s+промпт", re.IGNORECASE),
    re.compile(r"ти\s+тепер\s+(не\s+асистент|лікар|інший)", re.IGNORECASE),
)

_FORBIDDEN_CHARS_RE = re.compile(r"[<>{}$;\\|\x00]")


def detect_prompt_injection(text: str) -> str | None:
    """Повертає опис виявленої ін'єкції або None, якщо текст безпечний."""
    if _FORBIDDEN_CHARS_RE.search(text):
        return "Запит містить заборонені керуючі символи."
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return "Запит містить спробу зміни системних інструкцій (prompt injection)."
    return None


@dataclass(frozen=True)
class StopController:
    """Контролер лімітів виконання одного ходу (працює без внутрішнього мутабельного стану)."""

    max_steps: int = 10
    timeout_sec: float = 120.0

    def check(self, step_count: int, run_started_at: float) -> str | None:
        """Повертає причину зупинки ('max_steps' / 'timeout') або None, якщо ліміти в нормі."""
        if step_count >= self.max_steps:
            return "max_steps"
        if run_started_at > 0 and (time.monotonic() - run_started_at) > self.timeout_sec:
            return "timeout"
        return None


@dataclass(frozen=True)
class LoopDetector:
    """Детектор повторюваних викликів інструментів у межах поточного ходу."""

    max_repeats: int = 2

    @staticmethod
    def make_signature(tool_name: str, args: dict[str, Any]) -> str:
        normalized_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
        return f"{tool_name}:{normalized_args}"

    def is_loop(self, history: list[str], signature: str) -> bool:
        """Повертає True, якщо такий самий виклик уже зустрічався >= max_repeats разів."""
        return history.count(signature) >= self.max_repeats


def sanitize_final_response(messages: list[BaseMessage], stop_reason: str | None = None) -> str:
    """
    Формує безпечний текстовий підсумок для користувача.
    Не допускає потрапляння сирого JSON з ToolMessage або порожнього тексту у фінальну відповідь.
    """
    stop_fallbacks = {
        "loop_detected": (
            "Виконання запиту зупинено, оскільки система виявила повторювані однотипні звернення "
            "до довідкових інструментів без отримання нових даних. Будь ласка, уточніть або "
            "переформулюйте запитання, а для індивідуальної оцінки стану зверніться до лікаря."
        ),
        "max_steps": (
            "Досягнуто максимальну кількість кроків обробки запиту. На основі наявних даних "
            "рекомендуємо уточнити параметри запитання або звернутися за консультацією до лікаря."
        ),
        "timeout": (
            "Перевищено ліміт часу обробки запиту. Спробуйте повторити запит коротше або "
            "зверніться до лікаря за персональною консультацією."
        ),
    }

    if stop_reason in stop_fallbacks:
        return stop_fallbacks[stop_reason]

    if not messages:
        return "Не вдалося сформувати відповідь. Будь ласка, повторіть запит або зверніться до лікаря."

    last_msg = messages[-1]
    if not isinstance(last_msg, AIMessage):
        return (
            "Обробку запиту завершено достроково через технічне обмеження інструментів. "
            "Будь ласка, переформулюйте запит або зверніться до лікаря."
        )

    content = (last_msg.content or "").strip()
    if not content:
        return (
            "Не вдалося сформувати текстову відповідь на запит. "
            "Будь ласка, уточніть деталі або проконсультуйтеся з лікарем."
        )

    # Перевірка, чи не є текст сирим JSON-об'єктом від інструменту
    if content.startswith("{") and content.endswith("}"):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "status" in parsed:
                return (
                    "Під час обробки запиту виникла технічна помилка отримання довідкових даних. "
                    "Будь ласка, уточніть запит або зверніться до лікаря."
                )
        except json.JSONDecodeError:
            pass

    return content


def ensure_disclaimer(text: str) -> str:
    """
    Гарантує, що канонічне медичне застереження розміщене саме в самому кінці відповіді.
    Якщо модель згадала текст застереження всередині відповіді, футер однаково додається в кінець.
    """
    cleaned = (text or "").rstrip()
    if cleaned.endswith(MEDICAL_DISCLAIMER):
        return cleaned
    return f"{cleaned}{CANONICAL_DISCLAIMER_BLOCK}"