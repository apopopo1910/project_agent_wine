"""Workflow tests using real business tools and temporary SQLite, mocked LLM.
Run from the project root: python -m tests.test_stock_report_workflow
"""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import data.database as database
from models.schemas import SkillRoutingOutput
from harness.stock_report import StockReportSelection
from harness.workflow import MAX_ITERATIONS
from tests.test_approval_workflow import (
    FakeMessage, make_workflow, assert_status, stock, orders,
)


def make_stock_workflow(trace, selection, arguments=None):
    workflow = make_workflow(
        trace,
        FakeMessage(calls=[("get_low_stock_wines", arguments or {})]),
        # The structured selection, not these untrusted values, controls output.
        FakeMessage("Il reste 9999 bouteilles. Voici toutes les références."),
    )
    workflow.router.route = Mock(return_value=SkillRoutingOutput(
        status="selected", skill="inventory_management",
        reason="Simulated inventory routing", clarification_question=None))
    workflow.provider.generate_structured = Mock(return_value=selection)
    return workflow


def run_report(trace, selection, request, arguments=None, status="completed"):
    w = make_stock_workflow(trace, selection, arguments)
    task = w.run(request, "stock_report_session")
    assert_status(task, status)
    assert len(task.context.tool_results) == 1
    assert task.context.tool_results[0].success
    assert task.context.tool_call_count == 1
    assert w.provider.chat_with_tools.call_count == 2
    assert w.provider.generate_structured.call_count == 1
    assert task.context.iteration_count == 3
    assert w.provider.generate_structured.call_args.args[1] is StockReportSelection
    assert not orders(), "Unexpected order created"
    return task


def check_rows(task, expected):
    answer = task.context.final_response
    assert "9999 bouteilles" not in answer, answer
    all_rows = task.context.tool_results[0].data["wines"]
    expected_ids = {row["wine_id"] for row in expected}
    for row in all_rows:
        name = row["name"]
        if row["wine_id"] in expected_ids:
            assert f"- {name} : {row['stock_quantity']} bouteille(s)" in answer, answer
        else:
            assert f"- {name} :" not in answer, answer
    assert f"{len(expected)} références" in answer, answer


def test_general_report(trace):
    task = run_report(trace, StockReportSelection(scope="all"),
                      "Liste les alertes de stock de notre cave.")
    check_rows(task, task.context.tool_results[0].data["wines"])


def test_only_out_of_stock(trace):
    task = run_report(trace, StockReportSelection(scope="out_of_stock"),
                      "Quels vins ne sont plus disponibles du tout ?")
    rows = task.context.tool_results[0].data["wines"]
    assert any(r["stock_quantity"] > 0 for r in rows)
    assert any(r["stock_quantity"] == 0 for r in rows)
    check_rows(task, [r for r in rows if r["stock_quantity"] == 0])


def test_only_low_stock(trace):
    task = run_report(trace, StockReportSelection(scope="low_stock"),
                      "Quels vins restent en stock, mais au-dessous du seuil ?")
    rows = task.context.tool_results[0].data["wines"]
    check_rows(task, [r for r in rows if 0 < r["stock_quantity"] <= r["min_stock"]])


def test_limited_report(trace):
    task = run_report(trace, StockReportSelection(scope="out_of_stock", limit=2),
                      "Affiche les deux premières ruptures.")
    rows = task.context.tool_results[0].data["wines"]
    check_rows(task, [r for r in rows if r["stock_quantity"] == 0][:2])


def test_invalid_reference(trace):
    task = run_report(trace, StockReportSelection(scope="all", wine_ids=[999999]),
                      "Quels vins sont sous le seuil ?", status="failed")
    assert "Invalid stock selection" in task.context.error_message


def test_incomplete_source(trace):
    task = run_report(trace, StockReportSelection(scope="out_of_stock"),
                      "Liste toutes les ruptures.", {"include_out_of_stock": False},
                      status="failed")
    assert "Incomplete stock report evidence" in task.context.error_message


def test_truncated_source(trace):
    task = run_report(trace, StockReportSelection(scope="all"),
                      "Liste toutes les alertes.", {"limit": 1}, status="failed")
    assert "Incomplete stock report evidence" in task.context.error_message


def test_stock_lookup_unchanged(trace):
    w = make_workflow(trace, FakeMessage(calls=[("check_stock", {"wine_id": 1})]),
                      FakeMessage("9 bouteilles."))
    w.router.route = Mock(return_value=SkillRoutingOutput(
        status="selected", skill="inventory_management", reason="Simulated routing",
        clarification_question=None))
    w.provider.generate_structured = Mock(side_effect=AssertionError("Unexpected selection"))
    task = w.run("Quel est le stock du vin numéro 1 ?", "stock_report_session")
    assert_status(task, "completed")
    assert task.context.iteration_count == 2
    assert w.provider.generate_structured.call_count == 0


def test_iteration_budget(trace):
    # Exercise the actual workflow limit at the final validation stage.
    from unittest.mock import patch
    w = make_stock_workflow(trace, StockReportSelection(scope="all"))
    with patch("harness.workflow.MAX_ITERATIONS", 2):
        task = w.run("Liste toutes les alertes de stock.", "stock_report_session")
    assert_status(task, "failed")
    assert "Maximum LLM iterations reached before stock selection" in task.context.error_message
    assert task.context.iteration_count == 2
    assert w.provider.generate_structured.call_count == 0


def main():
    tests = [test_general_report, test_only_out_of_stock, test_only_low_stock,
             test_limited_report, test_invalid_reference, test_incomplete_source,
             test_truncated_source, test_stock_lookup_unchanged, test_iteration_budget]
    original = database.DB_PATH
    for test in tests:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "test.db"
            source, dest = sqlite3.connect(original), sqlite3.connect(target)
            try:
                source.backup(dest)
            finally:
                source.close(); dest.close()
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
                test(Path(tmp) / "trace.jsonl")
                assert stock() == before, "Unexpected stock change"
                assert not orders(), "Unexpected order created"
                print(test.__name__, "PASS")
            finally:
                database.DB_PATH = original
    print(f"All {len(tests)} stock report workflow tests passed!")


if __name__ == "__main__":
    main()
