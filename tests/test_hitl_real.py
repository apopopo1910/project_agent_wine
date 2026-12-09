"""End-to-end tests with the real Ollama LLM and an isolated SQLite copy.

Run from the project root:
    python -m tests.test_hitl_real clarification
    python -m tests.test_hitl_real approval
    python -m tests.test_hitl_real
"""
import argparse
import math
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import data.database as database
from harness.tracing import TraceLogger
from harness.workflow import AgentWorkflow


TRACE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "hitl_real_traces.jsonl"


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


def make_workflow():
    # No Mock: the default provider uses the actual Ollama configuration.
    workflow = AgentWorkflow()
    workflow.tracer = TraceLogger(file_path=str(TRACE_PATH), enabled=True)
    return workflow


def show_task(task, stage):
    print(f"\n--- {stage} ---", flush=True)
    print("Task ID:", task.task_id)
    print("Skill:", task.skill)
    print("Status:", task.status)
    print("LLM iterations:", task.context.iteration_count)
    print("Tool calls:", task.context.tool_call_count)
    print("Retries:", task.retry_count)
    print("Pending orders:", task.context.pending_order_ids)
    for result in task.context.tool_results:
        print(f"Tool: {result.tool_name} | success={result.success}")
        if not result.success:
            print("Tool error:", result.error_message)
    if task.context.clarification_question:
        print("Clarification:", task.context.clarification_question)
    if task.context.final_response:
        print("Response:\n" + task.context.final_response)
    if task.context.error_message:
        print("Error:", task.context.error_message)
    print(flush=True)


def assert_status(task, expected):
    assert task.status == expected, (
        f"Expected {expected}, got {task.status}: "
        f"{task.context.error_message or task.context.final_response}"
    )


def test_clarification():
    session_id = f"hitl_clarification_{uuid4().hex}"
    wine = fetch("SELECT stock_quantity FROM wines WHERE wine_id = 1")
    assert wine and wine[0]["stock_quantity"] == 9, "Expected seed data: wine 1 has 9 bottles."
    before_orders = orders()
    request = "Combien de bouteilles avons-nous en stock pour ce vin ?"
    clarification = "Le vin numéro 1."

    workflow = make_workflow()
    print("Request:", request, flush=True)
    task = workflow.run(request, session_id)
    show_task(task, "Initial request")
    assert_status(task, "waiting_clarification")
    assert task.context.clarification_question, "Missing clarification question"
    assert not any(r.success for r in task.context.tool_results), "Unexpected successful lookup before clarification"
    assert orders() == before_orders, "An order was created during a read-only request"

    # New instance: state must be restored from SQLite, not from Python memory.
    resumed = make_workflow()
    print("User clarification:", clarification, flush=True)
    final = resumed.resume_after_clarification(task.task_id, session_id, clarification)
    show_task(final, "After clarification")
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.session_id == session_id
    assert final.request == request
    assert final.skill == "inventory_management"
    assert final.context.clarification_question is None
    assert any(m.get("role") == "user" and m.get("content") == request for m in final.context.messages)
    assert any(m.get("role") == "user" and m.get("content") == clarification for m in final.context.messages)
    assert final.context.iteration_count > task.context.iteration_count
    assert any(
        r.success and r.tool_name == "check_stock"
        and (r.data or {}).get("wine_id") == 1
        and (r.data or {}).get("stock_quantity") == 9
        for r in final.context.tool_results
    ), "Expected a successful stock check for wine 1"
    assert re.search(r"\b9\b", final.context.final_response or ""), "Response does not contain expected stock quantity"
    assert orders() == before_orders, "An order was created during a read-only request"
    print("Automatic checks passed; also review the wording of the question and final response.")


def test_approval():
    session_id = f"hitl_approval_{uuid4().hex}"
    wine = fetch("SELECT purchase_price, supplier_id FROM wines WHERE wine_id = 3")
    assert wine and wine[0]["purchase_price"] == 27 and wine[0]["supplier_id"] == 2, (
        "Expected seed data: wine 3 costs 27 EUR and belongs to supplier 2."
    )
    request = "Crée un brouillon de commande de 30 bouteilles du vin numéro 3 auprès de son fournisseur. N'envoie rien au fournisseur."
    workflow = make_workflow()
    print("Request:", request, flush=True)
    task = workflow.run(request, session_id, write_authorized=True)
    show_task(task, "Before human approval")
    assert_status(task, "waiting_approval")
    assert task.skill == "supplier_order"
    assert len(task.context.pending_order_ids) == 1, "Expected exactly one pending order"
    order_id = task.context.pending_order_ids[0]
    created = orders()
    assert len(created) == 1, "Expected exactly one order in the isolated database"
    order = created[0]
    assert order["order_id"] == order_id
    assert order["supplier_id"] == 2
    assert order["status"] == "pending_approval"
    assert order["approval_required"] == 1
    assert order["approved_by"] is None
    assert math.isclose(order["total_amount"], 810.0, abs_tol=0.005)
    items = fetch("SELECT wine_id, quantity, unit_cost FROM order_items WHERE order_id = ?", (order_id,))
    assert items == [{"wine_id": 3, "quantity": 30, "unit_cost": 27.0}], f"Unexpected order items: {items}"
    assert any(r.success and r.tool_name == "create_purchase_order" and (r.data or {}).get("order_id") == order_id for r in task.context.tool_results)
    print(f"Verified order {order_id}: 30 bottles x 27 EUR = 810 EUR.", flush=True)

    # Simulated manager decision, not a model response or real purchase authorization.
    # The real ApprovalManager checks it and records it in the copied database.
    resumed = make_workflow()
    decision = resumed.decide_order(
        task_id=task.task_id, session_id=session_id, order_id=order_id,
        decision="approved", actor="manager_test", actor_role="manager",
        comment="Automated test only; no real supplier order."
    )
    print("Simulated manager decision:", decision, flush=True)
    assert decision["status"] == "approved"
    final = resumed.resume_after_approval(task.task_id, session_id)
    show_task(final, "After human approval")
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.session_id == session_id
    assert final.request == request
    assert final.context.iteration_count > task.context.iteration_count
    assert not final.context.pending_order_ids
    assert len(orders()) == 1, "Duplicate or extra order created during resumption"
    assert orders()[0]["order_id"] == order_id
    assert orders()[0]["status"] == "approved"
    assert orders()[0]["approved_by"] == "manager_test"
    assert fetch("SELECT wine_id, quantity, unit_cost FROM order_items WHERE order_id = ?", (order_id,)) == items
    history = resumed.approval_manager.get_approval_history(order_id)
    assert len(history) == 1 and history[0]["decision"] == "approved"
    assert "approuvée" in (final.context.final_response or "").lower()
    print("Automatic checks passed; review the generated answer for any contradictory claims.")


def run_isolated(test):
    original_path = database.DB_PATH
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "restaurant_test.db"
        # Read-only source connection: backup never writes to the original database.
        source_path = Path(original_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Database not found: {source_path}")
        source = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()
        database.DB_PATH = target
        try:
            # Clean only the copy, to make the order scenario repeatable.
            conn = database.get_connection()
            try:
                with conn:
                    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='approval_decisions'").fetchone():
                        conn.execute("DELETE FROM approval_decisions")
                    conn.execute("DELETE FROM order_items")
                    conn.execute("DELETE FROM purchase_orders")
            finally:
                conn.close()
            initial_stock = stock()
            try:
                test()
            finally:
                assert stock() == initial_stock, "Stock was modified during the test"
        finally:
            database.DB_PATH = original_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=["clarification", "approval", "all"], default="all")
    args = parser.parse_args()
    tests = {"clarification": test_clarification, "approval": test_approval}
    selected = list(tests) if args.scenario == "all" else [args.scenario]
    passed = 0
    print("Real LLM tests — temporary SQLite database")
    print("Trace file:", TRACE_PATH, flush=True)
    for name in selected:
        print(f"\n{'=' * 60}\nTEST - {name}\n{'=' * 60}", flush=True)
        try:
            run_isolated(tests[name])
        except Exception as error:
            print(f"FAIL: {type(error).__name__}: {error}", flush=True)
        else:
            passed += 1
            print("PASS", flush=True)
    print(f"\nHITL EVALUATION\nPassed: {passed}/{len(selected)}")
    return 0 if passed == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
