"""Tests for the SSE adapter; uses synthetic traces, no LLM calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from fastapi.testclient import TestClient
from web.api import create_app
from web.live_trace import TraceCursor
from web.test_api import FakeWorkflow


def emit(path, event, task, details):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "task_id": task, "details": details}) + "\n")


class LiveTraceTests(unittest.TestCase):
    def test_partial_lines_and_session_filter(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "trace.jsonl"
            emit(path, "task_created", "old", {"session_id": "session"})
            cursor = TraceCursor(path, path.stat().st_size, "session")
            emit(path, "task_created", "foreign", {"session_id": "other"})
            emit(path, "tool_requested", "foreign", {"tool_name": "foreign_tool"})
            emit(path, "task_created", "new", {"session_id": "session"})
            with path.open("ab") as f:
                f.write(b'{"event":"tool_requested","task_id":"new","details":')
            events, _ = cursor.read()
            self.assertEqual([e["event"] for e in events], ["task_created"])
            with path.open("ab") as f:
                f.write(b'{"tool_name":"check_stock","arguments":{"secret":"PRIVATE"}}}\n')
            events, _ = cursor.read()
            self.assertEqual(events[0]["tool"], "check_stock")
            self.assertNotIn("PRIVATE", str(events))

    def test_resume_reads_only_new_events(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "trace.jsonl"
            emit(path, "task_created", "existing", {"session_id": "session"})
            cursor = TraceCursor(path, path.stat().st_size, "session", "existing")
            emit(path, "human_decision", "existing", {"decided_by": "PRIVATE"})
            events, _ = cursor.read()
            self.assertEqual([e["event"] for e in events], ["human_decision"])
            self.assertNotIn("PRIVATE", str(events))

    def test_sse_ownership_and_safe_event_payload(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "trace.jsonl"
            emit(path, "task_created", "prior", {"session_id": "OTHER", "request": "PRIVATE PRIOR"})

            class Writer(FakeWorkflow):
                def run(self, user_request, session_id, *, write_authorized=False):
                    task = super().run(user_request, session_id, write_authorized=write_authorized)
                    emit(path, "task_created", task.task_id, {"session_id": session_id, "request": "SECRET INPUT"})
                    emit(path, "tool_requested", task.task_id, {"tool_name": "check_stock", "arguments": {"secret": "SECRET ARGS"}})
                    emit(path, "tool_result", "other-task", {"result": {"tool_name": "SECRET_OTHER"}})
                    emit(path, "llm_operation_duration", task.task_id, {"operation": "tool_calling",
                         "rate_limit_wait_ms": 59800, "usage": {"total_tokens": 123}, "raw": "SECRET RAW"})
                    emit(path, "output_checked", task.task_id, {"final_response": "SECRET RESPONSE"})
                    emit(path, "task_finished", task.task_id, {"status": "completed"})
                    return task

            with TestClient(create_app(Writer, trace_path=path), base_url="http://127.0.0.1:8000") as c:
                sid = c.post("/api/sessions").json()["session_id"]
                jid = c.post(f"/api/sessions/{sid}/chat", json={"message": "test"}).json()["job_id"]
                response = c.get(f"/api/sessions/{sid}/jobs/{jid}/events")
                self.assertEqual(response.status_code, 200)
                self.assertIn("check_stock", response.text)
                self.assertIn("59800", response.text)
                self.assertIn("event: end", response.text)
                self.assertNotIn("SECRET", response.text)
                other = c.post("/api/sessions").json()["session_id"]
                self.assertEqual(c.get(f"/api/sessions/{other}/jobs/{jid}/events").status_code, 404)


if __name__ == "__main__":
    unittest.main()
