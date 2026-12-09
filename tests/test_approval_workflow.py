"""Integration tests: real workflow/registry/SQLite, simulated LLM only.
Run from the project root: python -m tests.test_approval_workflow
"""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import data.database as database
from harness.approval import ApprovalError
from harness.tracing import TraceLogger
from harness.workflow import AgentWorkflow
from models.schemas import SkillRoutingOutput


class FakeMessage:
    """Minimal interface used by AgentWorkflow for an Ollama message."""

    def __init__(self, content="", calls=()):
        self.content = content
        self.tool_calls = [
            SimpleNamespace(function=SimpleNamespace(name=name, arguments=args))
            for name, args in calls
        ]

    def model_dump(self, **kwargs):
        message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"function": {"name": call.function.name,
                              "arguments": call.function.arguments}}
                for call in self.tool_calls
            ]
        return message


def order_call(supplier_id=1, wine_id=1, quantity=51):
    return ("create_purchase_order", {
        "supplier_id": supplier_id,
        "items": [{"wine_id": wine_id, "quantity": quantity}]
    })


def make_workflow(trace_path, *responses):
    workflow = AgentWorkflow()
    workflow.tracer = TraceLogger(file_path=str(trace_path))
    workflow.router.route = Mock(return_value=SkillRoutingOutput(
        status="selected", skill="supplier_order",
        reason="Simulated supplier-order routing for integration tests.",
        clarification_question=None
    ))
    workflow.provider.chat_with_tools = Mock(side_effect=list(responses))
    return workflow


def fetch(query, params=()):
    conn = database.get_connection()
    try:
        return [dict(row) for row in conn.execute(query, params).fetchall()]
    finally:
        conn.close()


def orders():
    return fetch("SELECT * FROM purchase_orders ORDER BY order_id")


def stock():
    return fetch("SELECT wine_id, stock_quantity FROM wines ORDER BY wine_id")


def expect_approval_error(operation):
    try:
        operation()
    except ApprovalError as error:
        print("Expected error:", error)
    else:
        raise AssertionError("Expected ApprovalError")


def assert_status(task, expected):
    assert task.status == expected, (
        f"Expected {expected}, got {task.status}: {task.context.error_message}"
    )


def test_read_only(trace):
    w = make_workflow(trace, FakeMessage(calls=[order_call()]))
    task = w.run("Crée un brouillon fournisseur.", "test_session")
    assert_status(task, "failed")
    assert orders() == []
    sent_tools = w.provider.chat_with_tools.call_args.kwargs["tools"]
    assert "create_purchase_order" not in {
        spec["function"]["name"] for spec in sent_tools
    }


def test_estimate(trace):
    w = make_workflow(
        trace, FakeMessage(calls=[("prepare_restock_plan", {})]),
        FakeMessage("Voici une estimation.")
    )
    task = w.run("Combien coûterait le réapprovisionnement ?", "test_session")
    assert_status(task, "completed")
    assert orders() == []
    assert task.context.pending_order_ids == []
    assert task.context.tool_call_count == 1
    assert w.provider.chat_with_tools.call_count == 2


def test_draft_at_threshold(trace):
    w = make_workflow(trace, FakeMessage(calls=[order_call(quantity=50)]),
                      FakeMessage("Le brouillon est prêt."))
    task = w.run("Prépare un brouillon pour 50 bouteilles du vin 1.",
                 "test_session", write_authorized=True)
    assert_status(task, "completed")
    assert len(orders()) == 1
    assert orders()[0]["total_amount"] == 500
    assert orders()[0]["status"] == "draft"
    assert task.context.pending_order_ids == []
    assert w.provider.chat_with_tools.call_count == 2


def create_pending(trace, calls=None):
    w = make_workflow(trace, FakeMessage(calls=calls or [order_call()]))
    task = w.run("Prépare les brouillons de commande demandés.",
                 "test_session", write_authorized=True)
    assert_status(task, "waiting_approval")
    assert w.provider.chat_with_tools.call_count == 1
    assert task.context.pending_order_ids
    assert all(o["status"] == "pending_approval" for o in orders())
    return w, task


def decide(w, task, order_id, decision="approved", actor_role="manager"):
    return w.decide_order(
        task_id=task.task_id, session_id=task.session_id, order_id=order_id,
        decision=decision, actor="manager_01", actor_role=actor_role,
        comment="Integration test"
    )


def test_pause_and_approve(trace):
    w, task = create_pending(trace)
    order_id = task.context.pending_order_ids[0]
    assert orders()[0]["total_amount"] == 510
    assert task.context.iteration_count == 1
    assert task.context.tool_call_count == 1
    assert w.state_manager.load_task(task.task_id).status == "waiting_approval"

    expect_approval_error(lambda: w.resume_after_approval(task.task_id, task.session_id))
    expect_approval_error(lambda: decide(w, task, order_id, actor_role="employee"))
    expect_approval_error(lambda: decide(w, task, 999999))
    expect_approval_error(lambda: w.resume_after_approval(task.task_id, "wrong_session"))
    assert orders()[0]["status"] == "pending_approval"
    assert_status(w.state_manager.load_task(task.task_id), "waiting_approval")
    decide(w, task, order_id)

    # Simulate closing the app and opening a fresh workflow instance.
    resumed = make_workflow(trace, FakeMessage("La commande a été approuvée."))
    final = resumed.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.context.iteration_count == 2
    assert final.context.tool_call_count == 1
    assert final.context.pending_order_ids == []
    assert resumed.router.route.call_count == 0
    assert resumed.provider.chat_with_tools.call_count == 1
    sent = resumed.provider.chat_with_tools.call_args.kwargs
    assert "create_purchase_order" not in {
        spec["function"]["name"] for spec in sent["tools"]
    }
    assert any('"status": "approved"' in m.get("content", "")
               for m in sent["messages"])
    assert len(orders()) == 1
    assert orders()[0]["status"] == "approved"
    assert "approuvée" in final.context.final_response
    expect_approval_error(lambda: resumed.resume_after_approval(task.task_id, task.session_id))


def test_reject(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0], "rejected")
    resumed = make_workflow(trace, FakeMessage("La commande a été refusée."))
    final = resumed.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")  # The task completed, the order was rejected.
    assert orders()[0]["status"] == "rejected"
    assert "refusée" in final.context.final_response
    assert len(orders()) == 1


def test_multiple_pending(trace):
    w, task = create_pending(trace, [order_call(), order_call(2, 2, 40)])
    first, second = task.context.pending_order_ids
    assert len(orders()) == 2
    decide(w, task, first)
    expect_approval_error(lambda: w.resume_after_approval(task.task_id, task.session_id))
    assert_status(w.state_manager.load_task(task.task_id), "waiting_approval")
    decide(w, task, second, "rejected")
    resumed = make_workflow(trace, FakeMessage("Les décisions ont été enregistrées."))
    final = resumed.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert final.context.tool_call_count == 2
    assert [o["status"] for o in orders()] == ["approved", "rejected"]
    assert "approuvée" in final.context.final_response
    assert "refusée" in final.context.final_response


def test_no_write_on_resume(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0])
    resumed = make_workflow(trace, FakeMessage(calls=[order_call(2, 2, 40)]))
    final = resumed.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "failed")
    assert len(orders()) == 1
    assert orders()[0]["status"] == "approved"


def main():
    original_path = database.DB_PATH
    tests = [test_read_only, test_estimate, test_draft_at_threshold,
             test_pause_and_approve, test_reject, test_multiple_pending,
             test_no_write_on_resume]
    for i, test in enumerate(tests, 1):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "test.db"
            source = sqlite3.connect(original_path)
            destination = sqlite3.connect(target)
            try:
                source.backup(destination)
            finally:
                destination.close()
                source.close()
            database.DB_PATH = target
            try:
                # Clean only the temporary database so the tests are repeatable.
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
    print(f"\nAll {len(tests)} approval workflow tests passed!")


if __name__ == "__main__":
    main()
