"""Integration tests: real registry, skills, SQLite and workflow; simulated LLM.
Run from project root: python -m tests.test_entity_resolution_workflow
"""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import data.database as database
from baseline.agent import BUSINESS_TOOLS
from harness.tool_registry import build_tool_registry
from harness.skill_registry import build_skill_registry
from models.schemas import ToolCall, SkillRoutingOutput
from tests.test_approval_workflow import FakeMessage, make_workflow, assert_status, stock, orders

TOOL = "resolve_wine_reference"


def test_registry(trace):
    registry = build_tool_registry()
    assert len(registry.list_tools()) == 11
    assert registry.get_tool(TOOL).read_only
    skills = build_skill_registry(registry)
    for name in ("inventory_management", "wine_pairing", "supplier_order"):
        names = {s["function"]["name"] for s in skills.get_skill_tools(name, write_authorized=False)}
        assert TOOL in names
        assert "create_purchase_order" not in names
    assert set(registry.list_tools()) == set(BUSINESS_TOOLS)
    assert TOOL in {s["function"]["name"] for s in registry.get_tool_specs(set(BUSINESS_TOOLS))}
    denied = registry.execute(ToolCall(tool_name=TOOL, arguments={"name": "Sancerre"}), allowed_tools=set())
    assert not denied.success and denied.error_type == "PermissionError"
    invalid = registry.execute(ToolCall(tool_name=TOOL, arguments={"name": " "}), allowed_tools={TOOL})
    assert not invalid.success and invalid.error_type == "input_validation"


def inventory(trace, *responses):
    w = make_workflow(trace, *responses)
    w.router.route = Mock(return_value=SkillRoutingOutput(
        status="selected", skill="inventory_management", reason="Simulated routing",
        clarification_question=None))
    return w


def lookup(name):
    return FakeMessage(calls=[(TOOL, {"name": name})])


def test_unique(trace):
    w = inventory(trace, lookup("chablis cuvee roche"),
                  FakeMessage(calls=[("check_stock", {"wine_id": 17})]),
                  FakeMessage("Chablis – Cuvée Roche : 7 bouteilles."))
    task = w.run("Quel est le stock du Chablis Cuvée Roche ?", "entity_test")
    assert_status(task, "completed")
    result, stock_result = task.context.tool_results
    assert result.success and result.data["status"] == "unique"
    assert result.data["candidates"][0]["wine_id"] == 17
    assert stock_result.success and stock_result.data["stock_quantity"] == 7
    assert task.context.tool_call_count == 2


def test_ambiguous(trace):
    w = inventory(trace, lookup("Sancerre"), FakeMessage(calls=[
        ("request_clarification", {"question": "Quelle cuvée de Sancerre souhaitez-vous consulter ?"})]))
    task = w.run("Quel est le stock du Sancerre ?", "entity_test")
    assert_status(task, "waiting_clarification")
    result = task.context.tool_results[0]
    assert result.success and result.data["status"] == "ambiguous"
    assert {c["wine_id"] for c in result.data["candidates"]} == {1,16,31,46}


def test_not_found(trace):
    w = inventory(trace, lookup("Vin Imaginaire ZXQ"), FakeMessage("Aucune référence correspondante dans le catalogue."))
    task = w.run("Quel est le stock du Vin Imaginaire ZXQ ?", "entity_test")
    assert_status(task, "completed")
    assert len(task.context.tool_results) == 1
    assert task.context.tool_results[0].data == {"status": "not_found", "candidates": []}


def test_known_id(trace):
    w = inventory(trace, FakeMessage(calls=[("check_stock", {"wine_id": 1})]), FakeMessage("9 bouteilles."))
    task = w.run("Quel est le stock du vin numéro 1 ?", "entity_test")
    assert_status(task, "completed")
    assert [r.tool_name for r in task.context.tool_results] == ["check_stock"]


def test_named_order(trace):
    w = make_workflow(trace, lookup("Chablis Cuvée Roche"),
        FakeMessage(calls=[("create_purchase_order", {"supplier_id": 2, "items": [{"wine_id": 17, "quantity": 10}]})]),
        FakeMessage("Brouillon créé pour 180 euros, sans envoi."))
    task = w.run("Crée un brouillon de commande de 10 bouteilles de Chablis Cuvée Roche.", "entity_test", write_authorized=True)
    assert_status(task, "completed")
    result, order = task.context.tool_results
    assert result.success and result.data["status"] == "unique"
    assert result.data["candidates"][0]["supplier_id"] == 2
    assert order.success and order.data["total_amount"] == 180
    assert len(orders()) == 1 and orders()[0]["status"] == "draft"


def main():
    tests = [test_registry, test_unique, test_ambiguous, test_not_found, test_known_id, test_named_order]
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
                if test is not test_named_order:
                    assert not orders(), "Unexpected order created"
                print(test.__name__, "PASS")
            finally:
                database.DB_PATH = original
    print(f"All {len(tests)} entity resolution integration tests passed!")


if __name__ == "__main__":
    main()
