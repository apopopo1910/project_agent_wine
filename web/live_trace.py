"""Read only allowlisted, session-correlated events from a local Harness trace."""
from __future__ import annotations
import math
import json
import re
from pathlib import Path

EVENT_LABELS = {
    "task_created": "Tâche créée",
    "routing_decision": "Skill sélectionné",
    "pairing_constraints": "Contraintes vérifiées",
    "llm_call": "Appel au modèle",
    "llm_operation_duration": "Opération LLM terminée",
    "llm_retry": "Nouvelle tentative LLM",
    "tool_requested": "Appel outil",
    "tool_result": "Résultat outil",
    "stock_report_selection": "Sélection des stocks",
    "pairing_selection": "Vins éligibles sélectionnés",
    "output_checked": "Réponse contrôlée",
    "clarification_required": "Clarification nécessaire",
    "clarification_received": "Clarification reçue",
    "approval_required": "Validation humaine nécessaire",
    "human_decision": "Décision humaine enregistrée",
    "workflow_resumed": "Reprise du workflow",
    "request_rejected": "Demande refusée",
    "task_failed": "Tâche interrompue",
    "task_finished": "Tâche terminée",
}


def identifier(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value) else None


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def safe_event(row):
    event = row.get("event")
    if not isinstance(event, str) or event not in EVENT_LABELS:
        return None
    details = row.get("details")
    if not isinstance(details, dict):
        details = {}
    result = {"event": event, "label": EVENT_LABELS[event]}
    stamp = row.get("timestamp")
    if isinstance(stamp, str) and re.fullmatch(r"[0-9T:+.Z-]{10,40}", stamp):
        result["timestamp"] = stamp
    if event in ("tool_requested", "tool_result"):
        source = details if event == "tool_requested" else details.get("result") or {}
        if isinstance(source, dict):
            result["tool"] = identifier(source.get("tool_name"))
            if type(source.get("success")) is bool:
                result["success"] = source["success"]
    if event == "llm_operation_duration":
        result["operation"] = identifier(details.get("operation"))
        for key in ("rate_limit_wait_ms", "api_duration_ms", "duration_ms"):
            result[key] = number(details.get(key))
        usage = details.get("usage")
        if isinstance(usage, dict):
            result["tokens"] = number(usage.get("total_tokens"))
        if type(details.get("success")) is bool:
            result["success"] = details["success"]
    if event == "llm_call":
        result["iteration"] = number(details.get("iteration"))
    if event == "task_finished":
        result["status"] = identifier(details.get("status"))
    return result


class TraceCursor:
    """A cursor starts at the job's recorded file offset; historical data is excluded."""
    def __init__(self, path, offset, session_id, task_id=None):
        self.path = Path(path)
        self.offset = offset
        self.session_id = session_id
        self.task_id = task_id
        self.skipping = False
        self.unavailable = False

    def read(self, limit=1024*1024):
        events = []
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, 2)
                if handle.tell() < self.offset:
                    self.unavailable = True
                    return events, False
                handle.seek(self.offset)
                chunk = handle.read(limit)
        except FileNotFoundError:
            return events, False
        except OSError:
            self.unavailable = True
            return events, False

        pos = 0
        for line in chunk.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                # Leave an incomplete line for the next iteration, unless it
                # exceeds the bounded read size (then skip that entire line).
                if len(chunk) == limit and pos == 0:
                    self.skipping = True
                    pos += len(line)
                break
            pos += len(line)
            if self.skipping:
                self.skipping = False
                continue
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeError, ValueError):
                continue
            if not isinstance(row, dict):
                continue
            tid = row.get("task_id")
            details = row.get("details")
            if not isinstance(details, dict):
                details = {}
            if (self.task_id is None and row.get("event") == "task_created"
                    and details.get("session_id") == self.session_id and identifier(tid)):
                self.task_id = tid
            if self.task_id is None or tid != self.task_id:
                continue
            event = safe_event(row)
            if event is not None:
                events.append(event)
        self.offset += pos
        return events, len(chunk) == limit and pos > 0
