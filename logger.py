import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRAJECTORY_FILE = Path(__file__).parent / "trajectory.json"


class TrajectoryLogger:
    """Логує кроки, виклики інструментів, час та результат виконання агента у trajectory.json."""

    def __init__(self, agent_type: str, model_name: str, query: str) -> None:
        self.agent_type = agent_type
        self.model_name = model_name
        self.query = query
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._t0 = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.llm_calls: int = 0
        self.stop_reason: str = "completed"
        self.final_answer: str = ""

    def log_llm_call(self, node: str, summary: str = "") -> None:
        self.llm_calls += 1
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": round(time.monotonic() - self._t0, 3),
                "type": "llm_call",
                "node": node,
                "summary": summary,
            }
        )

    def log_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        output_preview: str,
        status: str = "ok",
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.monotonic() - self._t0, 3),
            "type": "tool_call",
            "tool": tool_name,
            "args": args,
            "status": status,
            "output_preview": output_preview[:400],
        }
        self.tool_calls.append(record)
        self.events.append(record)

    def log_event(self, event_type: str, details: dict[str, Any]) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": round(time.monotonic() - self._t0, 3),
                "type": event_type,
                **details,
            }
        )

    def build_summary(self, final_answer: str, stop_reason: str = "completed") -> dict[str, Any]:
        self.final_answer = final_answer
        self.stop_reason = stop_reason
        duration_sec = round(time.monotonic() - self._t0, 3)

        return {
            "agent_type": self.agent_type,
            "model": self.model_name,
            "started_at": self.started_at,
            "duration_sec": duration_sec,
            "llm_calls": self.llm_calls,
            "tool_calls_count": len(self.tool_calls),
            "tools_used": [t["tool"] for t in self.tool_calls],
            "stop_reason": self.stop_reason,
            "query": self.query,
            "final_answer": self.final_answer,
            "events": self.events,
        }

    def finalize(self, final_answer: str, stop_reason: str = "completed") -> dict[str, Any]:
        run_summary = self.build_summary(final_answer=final_answer, stop_reason=stop_reason)

        existing: list[dict[str, Any]] = []
        if TRAJECTORY_FILE.exists():
            try:
                content = json.loads(TRAJECTORY_FILE.read_text(encoding="utf-8"))
                if isinstance(content, list):
                    existing = content
            except Exception:
                existing = []

        existing.append(run_summary)
        TRAJECTORY_FILE.write_text(
            json.dumps(existing[-20:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return run_summary