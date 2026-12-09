"""Real workflow/SQLite, simulated LLM and API failures. No API requests."""
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from groq import RateLimitError

import data.database as database
from config import MAX_ITERATIONS, MAX_RETRIES
from harness.rate_limiter import RateLimitBudgetError
from models.llm_provider import to_groq_messages
from tests.test_approval_workflow import (
    FakeMessage, make_workflow, create_pending, decide, orders, stock,
    order_call, assert_status, expect_approval_error,
)


def rate_error():
    body = {"error": {"message": "Rate limit reached. Please try again in 1s."}}
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"),
                              headers={"Retry-After": "1"}, json=body)
    return RateLimitError("Rate limit reached", response=response, body=body)


def exhausted(trace, task, error_factory):
    workflow = make_workflow(trace, *[error_factory() for _ in range(MAX_RETRIES + 1)])
    with patch("harness.retry.time.sleep"):
        paused = workflow.resume_after_approval(task.task_id, task.session_id)
    return workflow, paused


def check_pause(workflow, original, paused):
    assert_status(paused, "waiting_approval")
    assert paused.task_id == original.task_id
    assert paused.context.pending_order_ids == original.context.pending_order_ids
    assert paused.context.error_message
    assert paused.context.tool_call_count == original.context.tool_call_count
    assert "sans nouvelle approbation" in paused.context.final_response
    assert workflow.router.route.call_count == 0
    assert len(orders()) == len(original.context.pending_order_ids)
    # The checkpoint is durable and compatible with the Groq message protocol.
    persisted = workflow.state_manager.load_task(original.task_id)
    assert persisted.context.pending_order_ids == paused.context.pending_order_ids
    to_groq_messages(persisted.context.messages)


def test_429_then_resume(trace):
    w, task = create_pending(trace)
    order_id = task.context.pending_order_ids[0]
    decide(w, task, order_id)
    broken, paused = exhausted(trace, task, rate_error)
    check_pause(broken, task, paused)
    assert paused.retry_count == MAX_RETRIES
    assert orders()[0]["status"] == "approved"
    assert "approuvée" in paused.context.final_response
    expect_approval_error(lambda: decide(broken, paused, order_id))
    expect_approval_error(lambda: broken.resume_after_approval(task.task_id, "wrong_session"))

    # Simulate restarting the application with an entirely new workflow.
    recovered = make_workflow(trace, FakeMessage("La commande est approuvée."))
    final = recovered.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.retry_count == paused.retry_count
    assert final.context.iteration_count == paused.context.iteration_count + 1
    assert final.context.tool_call_count == paused.context.tool_call_count
    assert final.context.error_message is None
    assert final.context.pending_order_ids == []
    assert recovered.router.route.call_count == 0
    assert recovered.provider.chat_with_tools.call_count == 1
    assert len(orders()) == 1
    assert len(recovered.approval_manager.get_approval_history(order_id)) == 1
    sent = recovered.provider.chat_with_tools.call_args.kwargs
    assert "create_purchase_order" not in {t["function"]["name"] for t in sent["tools"]}
    notices = [m for m in sent["messages"] if m.get("role") == "user" and
               m.get("content", "").startswith("Application: verified human approval decisions:")]
    assert len(notices) == 1, "Decision message duplicated on recovery"
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "approval_response_recovery_required" for e in events)


def test_local_quota_then_resume(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0], "rejected")
    broken = make_workflow(trace, RateLimitBudgetError("Local quota wait too long", 0.0))
    paused = broken.resume_after_approval(task.task_id, task.session_id)
    check_pause(broken, task, paused)
    assert paused.retry_count == 0
    assert "refusée" in paused.context.final_response
    recovered = make_workflow(trace, FakeMessage("La commande a été refusée."))
    final = recovered.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert orders()[0]["status"] == "rejected"
    assert "refusée" in final.context.final_response


def test_multiple_decisions(trace):
    w, task = create_pending(trace, [order_call(), order_call(2, 2, 40)])
    first, second = task.context.pending_order_ids
    decide(w, task, first)
    decide(w, task, second, "rejected")
    broken, paused = exhausted(trace, task, lambda: TimeoutError("API timeout"))
    check_pause(broken, task, paused)
    assert "approuvée" in paused.context.final_response
    assert "refusée" in paused.context.final_response
    recovered = make_workflow(trace, FakeMessage("Les décisions sont enregistrées."))
    final = recovered.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert [o["status"] for o in orders()] == ["approved", "rejected"]
    assert final.context.tool_call_count == 2
    assert all(len(recovered.approval_manager.get_approval_history(i)) == 1 for i in [first, second])


def test_recovery_still_blocks_writes(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0])
    broken, paused = exhausted(trace, task, lambda: TimeoutError("API timeout"))
    check_pause(broken, task, paused)
    recovered = make_workflow(trace, FakeMessage(calls=[order_call(2, 2, 40)]))
    final = recovered.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "failed")
    assert len(orders()) == 1
    assert orders()[0]["status"] == "approved"
    assert "approuvée" in final.context.final_response


def test_permanent_error(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0])
    broken = make_workflow(trace, ValueError("Invalid API request"))
    final = broken.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "failed")
    assert final.retry_count == 0
    assert "approuvée" in final.context.final_response
    assert len(orders()) == 1
    expect_approval_error(lambda: broken.resume_after_approval(task.task_id, task.session_id))


def test_global_limits_preserved(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0])
    broken, current = exhausted(trace, task, lambda: TimeoutError("API timeout"))
    check_pause(broken, task, current)
    assert current.retry_count == MAX_RETRIES
    for _ in range(MAX_ITERATIONS):
        if current.status == "failed":
            break
        next_attempt = make_workflow(trace, TimeoutError("Still unavailable"))
        with patch("harness.retry.time.sleep"):
            current = next_attempt.resume_after_approval(task.task_id, task.session_id)
        assert next_attempt.provider.chat_with_tools.call_count == 1
        assert current.retry_count == MAX_RETRIES
    assert_status(current, "failed")
    assert current.context.iteration_count == MAX_ITERATIONS
    assert len(orders()) == 1
    assert "approuvée" in current.context.final_response
    expect_approval_error(lambda: broken.resume_after_approval(task.task_id, task.session_id))


def main():
    original_path = database.DB_PATH
    tests = [test_429_then_resume, test_local_quota_then_resume,
             test_multiple_decisions, test_recovery_still_blocks_writes,
             test_permanent_error, test_global_limits_preserved]
    for i, test in enumerate(tests, 1):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "test.db"
            source, destination = sqlite3.connect(original_path), sqlite3.connect(target)
            try:
                source.backup(destination)
            finally:
                destination.close()
                source.close()
            database.DB_PATH = target
            try:
                conn = database.get_connection()
                try:
                    with conn:
                        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='approval_decisions'").fetchone():
                            conn.execute("DELETE FROM approval_decisions")
                        conn.execute("DELETE FROM order_items")
                        conn.execute("DELETE FROM purchase_orders")
                finally:
                    conn.close()
                before = stock()
                print(f"\nTEST {i} - {test.__name__}")
                test(Path(tmp) / "traces.jsonl")
                assert stock() == before, "Stock was modified"
                print("PASS")
            finally:
                database.DB_PATH = original_path
    print(f"\nAll {len(tests)} approval recovery tests passed!")


if __name__ == "__main__":
    main()
