"""
Логування траєкторії виконання агентів (виклики LLM, інструментів, плани та фінальна відповідь)
у файл trajectory.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRAJECTORY_PATH = Path(__file__).parent / "trajectory.json"


class TrajectoryLogger:
    def __init__(
        self,
        agent_type: str,
        query: str,
        model: str | None = None,
        model_name: str | None = None,
        log_path: str | Path = TRAJECTORY_PATH,
    ) -> None:
        self.agent_type = agent_type
        self.query = query
        self.model = model or model_name or "unknown"
        self.log_path = Path(log_path)
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.events: list[dict[str, Any]] = []

    def log_llm_call(self, node: str, summary: str) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "llm_call",
                "node": node,
                "summary": summary,
            }
        )

    def log_tool_call(self, tool_name: str, args: dict[str, Any], status: str, output_preview: str) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "tool_call",
                "tool": tool_name,
                "args": args,
                "status": status,
                "output_preview": output_preview[:400],
            }
        )

    def finish(self, final_answer: str, stop_reason: str = "completed") -> None:
        record = {
            "agent_type": self.agent_type,
            "model": self.model,
            "query": self.query,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "events": self.events,
            "final_answer": final_answer,
        }

        existing: list[dict[str, Any]] = []
        if self.log_path.exists():
            try:
                loaded = json.loads(self.log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []

        existing.append(record)
        self.log_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")