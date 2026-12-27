"""Adapter tests using an in-memory fake Harness; no Groq or SQLite writes."""
from types import SimpleNamespace as NS
from threading import Event
from time import monotonic, sleep
import unittest

from fastapi.testclient import TestClient
from web.api import create_app


class FakeWorkflow:
    def __init__(self):
        self.tasks = {}
        self.audits = {}
        self.calls = []
        self.gate = Event()
        self.state_manager = NS(load_task=lambda tid: self.tasks[tid])
        self.approval_manager = NS(get_approval_history=lambda oid: self.audits.get(oid, []))

    def run(self, user_request, session_id, *, write_authorized=False):
        self.calls.append(("run", user_request, write_authorized))
        if user_request == "slow":
            if not self.gate.wait(timeout=5):
                raise RuntimeError("test gate expired")
        if user_request == "crash":
            raise RuntimeError("test exception")
        tid = str(len(self.tasks) + 1)
        t = NS(task_id=tid, session_id=session_id, status="completed", skill="wine_pairing",
               context=NS(clarification_question=None, final_response="Verified answer",
                          iteration_count=2, tool_call_count=1, pending_order_ids=[]))
        if user_request == "ambiguous":
            t.status = "waiting_clarification"
            t.context.clarification_question = "Which wine?"
        if user_request == "order" and write_authorized:
            t.status = "waiting_approval"
            t.context.pending_order_ids = [int(tid)]
            t.context.final_response = "Approval required"
        self.tasks[tid] = t
        return t

    def resume_after_clarification(self, tid, sid, answer):
        t = self.tasks[tid]
        assert t.session_id == sid
        self.calls.append(("clarify", answer))
        t.status = "completed"
        t.context.final_response = "Clarification answered"
        return t

    def decide_order(self, tid, sid, oid, decision, actor, role, comment):
        t = self.tasks[tid]
        assert t.session_id == sid and oid in t.context.pending_order_ids and role == "manager"
        assert oid not in self.audits
        self.calls.append(("decision", decision))
        self.audits[oid] = [{"decision": decision, "decided_by": actor}]

    def resume_after_approval(self, tid, sid):
        t = self.tasks[tid]
        assert t.session_id == sid and all(oid in self.audits for oid in t.context.pending_order_ids)
        self.calls.append(("resume", sid))
        t.status = "completed"
        t.context.pending_order_ids = []
        t.context.final_response = "Human decision recorded. Nothing sent."
        return t


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.w = FakeWorkflow()
        self.client = TestClient(create_app(lambda: self.w), base_url="http://127.0.0.1:8000")
        self.client.__enter__()
        self.sid = self.new_session()
        self.base = "/api/sessions/" + self.sid

    def tearDown(self):
        self.w.gate.set()
        self.client.__exit__(None, None, None)

    def new_session(self):
        return self.client.post("/api/sessions").json()["session_id"]

    def post_chat(self, text, **kwargs):
        return self.client.post(self.base + "/chat", json={"message": text, **kwargs})

    def finish(self, response):
        self.assertEqual(response.status_code, 202, response.text)
        job_id = response.json()["job_id"]
        deadline = monotonic() + 5
        while monotonic() < deadline:
            job = self.client.get(self.base + "/jobs/" + job_id).json()
            if job["status"] in ("finished", "error"):
                return job
            sleep(.01)
        self.fail("Job did not finish")

    def test_health_and_read_only_chat(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        result = self.finish(self.post_chat("stock"))["result"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.w.calls, [("run", "stock", False)])
        self.assertEqual(len(self.client.get(self.base).json()["history"]), 2)

    def test_clarification_is_read_only(self):
        self.assertEqual(self.finish(self.post_chat("ambiguous"))["result"]["status"], "waiting_clarification")
        self.assertEqual(self.post_chat("ID 15", write_authorized=True).status_code, 409)
        self.assertEqual(self.finish(self.post_chat("ID 15"))["result"]["status"], "completed")
        self.assertEqual(self.w.calls[-1], ("clarify", "ID 15"))

    def test_approval_and_rejection(self):
        for decision in ("approved", "rejected"):
            pending = self.finish(self.post_chat("order", write_authorized=True))["result"]
            self.assertEqual(pending["status"], "waiting_approval")
            oid = pending["pending_orders"][0]["order_id"]
            payload = {"order_id": oid, "decision": decision, "actor": "Demo manager", "manager_confirmed": False}
            self.assertEqual(self.post_chat("another").status_code, 409)
            self.assertEqual(self.client.post(self.base + "/resume").status_code, 409)
            self.assertEqual(self.client.post(self.base + "/decisions", json=payload).status_code, 403)
            payload["manager_confirmed"] = True
            wrong = dict(payload, order_id=999)
            self.assertEqual(self.client.post(self.base + "/decisions", json=wrong).status_code, 404)
            result = self.finish(self.client.post(self.base + "/decisions", json=payload))["result"]
            self.assertEqual(result["pending_orders"][0]["decision"], decision)
            self.assertEqual(self.client.post(self.base + "/decisions", json=payload).status_code, 409)
            self.assertEqual(self.finish(self.client.post(self.base + "/resume"))["result"]["status"], "completed")

    def test_concurrent_duplicate_and_session_isolation(self):
        response = self.post_chat("slow")
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.post_chat("duplicate").status_code, 409)
        other_sid = self.new_session()
        self.assertEqual(self.client.get(f"/api/sessions/{other_sid}/jobs/{response.json()['job_id']}").status_code, 404)
        self.w.gate.set()
        self.finish(response)

    def test_unexpected_failure_prevents_automatic_repeat(self):
        self.assertEqual(self.finish(self.post_chat("crash"))["status"], "error")
        self.assertTrue(self.client.get(self.base).json()["requires_review"])
        self.assertEqual(self.post_chat("crash").status_code, 409)

    def test_invalid_payload_and_origin(self):
        self.assertEqual(self.post_chat(" ").status_code, 422)
        self.assertEqual(self.post_chat("test", write_authorized="true").status_code, 422)
        self.assertEqual(self.client.post("/api/sessions", headers={"origin": "https://example.org"}).status_code, 403)
        self.assertEqual(self.client.get("/api/health", headers={"host": "example.org"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
