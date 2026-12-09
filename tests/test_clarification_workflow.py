"""Integration tests with real SQLite/LangGraph and simulated LLM.
Run: python -m tests.test_clarification_workflow
"""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import data.database as database
from harness.workflow import ClarificationError
from models.schemas import SkillRoutingOutput
from tests.test_approval_workflow import (
    FakeMessage, make_workflow, assert_status, stock, orders, order_call,
)


def routing(skill=None, question=None):
    return SkillRoutingOutput(
        status="selected" if skill else "clarification_required",
        skill=skill, reason="Simulated routing for integration tests.",
        clarification_question=question,
    )


def clarification_call(question):
    return FakeMessage(calls=[("request_clarification", {"question": question})])


def stock_call():
    return FakeMessage(calls=[("check_stock", {"wine_id": 1})])


def answer_stock():
    return FakeMessage("Le vin numéro 1 est disponible en 9 bouteilles.")


def expect_error(operation):
    try:
        operation()
    except ClarificationError as error:
        print("Expected error:", error)
    else:
        raise AssertionError("Expected ClarificationError")


def test_router_clarification(trace):
    w = make_workflow(trace)
    w.router.route = Mock(return_value=routing(question="De quelle aide as-tu besoin ?"))
    task = w.run("Peux-tu m'aider ?", "test_session")
    assert_status(task, "waiting_clarification")
    assert task.skill is None
    assert task.context.clarification_question == "De quelle aide as-tu besoin ?"
    assert task.context.tool_call_count == 0
    assert w.provider.chat_with_tools.call_count == 0

    # New workflow instance: the original conversation must come from SQLite.
    resumed = make_workflow(trace, stock_call(), answer_stock())
    resumed.router.route = Mock(return_value=routing("inventory_management"))
    final = resumed.resume_after_clarification(task.task_id, task.session_id, "Le stock du vin numéro 1.")
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.request == task.request
    assert final.context.tool_call_count == 1
    assert final.context.iteration_count == 2
    assert final.context.clarification_question is None
    assert "9" in final.context.final_response
    route_input = resumed.router.route.call_args.args[0]
    assert "Peux-tu m'aider ?" in route_input
    assert "Le stock du vin numéro 1." in route_input
    messages = final.context.messages
    assert any(m.get("content") == "Peux-tu m'aider ?" for m in messages)
    assert any(m.get("content") == "De quelle aide as-tu besoin ?" for m in messages)
    assert any(m.get("content") == "Le stock du vin numéro 1." for m in messages)
    assert len([m for m in messages if m["role"] == "system"]) == 1


def test_skill_clarification(trace):
    w = make_workflow(trace, clarification_call("Veuillez préciser le numéro du vin."))
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Quel est le stock de ce vin ?", "test_session")
    assert_status(task, "waiting_clarification")
    assert task.context.iteration_count == 1
    resumed = make_workflow(trace, stock_call(), answer_stock())
    final = resumed.resume_after_clarification(task.task_id, task.session_id, "Le numéro 1.")
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.context.iteration_count == 3
    assert final.context.tool_call_count == 2
    assert resumed.router.route.call_count == 0
    assert any(m.get("content") == "Veuillez préciser le numéro du vin." for m in final.context.messages)


def test_repeated_clarification(trace):
    w = make_workflow(trace, stock_call(), answer_stock())
    w.router.route = Mock(side_effect=[
        routing(question="Quel type d'aide ?"),
        routing(question="Quelle information sur les vins ?"),
        routing("inventory_management"),
    ])
    first = w.run("Aide-moi.", "test_session")
    second = w.resume_after_clarification(first.task_id, first.session_id, "Les vins.")
    assert_status(second, "waiting_clarification")
    assert second.task_id == first.task_id
    assert second.context.clarification_question == "Quelle information sur les vins ?"
    final = w.resume_after_clarification(first.task_id, first.session_id, "Le stock du vin numéro 1.")
    assert_status(final, "completed")
    assert final.task_id == first.task_id
    assert any(m.get("content") == "Les vins." for m in final.context.messages)
    assert w.router.route.call_count == 3


def test_invalid_resume(trace):
    w = make_workflow(trace, clarification_call("Veuillez préciser le numéro du vin."))
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Quel est le stock ?", "test_session")
    expect_error(lambda: w.resume_after_clarification(task.task_id, "other_session", "1"))
    expect_error(lambda: w.resume_after_clarification(task.task_id, task.session_id, "   "))
    saved = w.state_manager.load_task(task.task_id)
    assert_status(saved, "waiting_clarification")
    assert saved.context.messages == task.context.messages


def test_completed_cannot_resume(trace):
    w = make_workflow(trace, stock_call(), answer_stock())
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Stock du vin numéro 1 ?", "test_session")
    assert_status(task, "completed")
    expect_error(lambda: w.resume_after_clarification(task.task_id, task.session_id, "1"))


def test_no_write_on_clarification_resume(trace):
    w = make_workflow(trace, clarification_call("Veuillez préciser le vin et la quantité."))
    task = w.run("Crée un brouillon fournisseur.", "test_session", write_authorized=True)
    assert_status(task, "waiting_clarification")
    before = orders()
    resumed = make_workflow(trace, FakeMessage(calls=[order_call()]))
    final = resumed.resume_after_clarification(task.task_id, task.session_id, "51 bouteilles du vin 1.")
    assert_status(final, "failed")
    assert orders() == before
    sent_tools = resumed.provider.chat_with_tools.call_args.kwargs["tools"]
    assert "create_purchase_order" not in {spec["function"]["name"] for spec in sent_tools}


def test_clarification_after_lookup(trace):
    w = make_workflow(trace, stock_call(), clarification_call("Précisez le second vin à comparer."))
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Compare le stock du vin 1 avec celui de cet autre vin.", "test_session")
    assert_status(task, "waiting_clarification")
    assert task.context.tool_call_count == 2
    assert len(task.context.tool_results) == 1
    assert task.context.tool_results[0].success
    resumed = make_workflow(trace, FakeMessage(calls=[("check_stock", {"wine_id": 2})]),
                            FakeMessage("Voici la comparaison des deux stocks."))
    final = resumed.resume_after_clarification(task.task_id, task.session_id, "Le vin 2.")
    assert_status(final, "completed")
    assert final.context.tool_call_count == 3
    assert len(final.context.tool_results) == 2
    assert final.task_id == task.task_id


def test_invalid_control_arguments(trace):
    w = make_workflow(trace, clarification_call("   "))
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Stock de ce vin ?", "test_session")
    assert_status(task, "failed")
    assert "Invalid clarification arguments" in task.context.error_message
    assert not task.context.tool_results


def test_mixed_control_and_write(trace):
    w = make_workflow(trace, FakeMessage(calls=[order_call(),
        ("request_clarification", {"question": "Précisez la quantité."})]))
    before = orders()
    task = w.run("Prépare un brouillon fournisseur.", "test_session", write_authorized=True)
    assert_status(task, "failed")
    assert "must be called alone" in task.context.error_message
    assert orders() == before
    assert not task.context.tool_results


def test_plain_text_is_not_control(trace):
    w = make_workflow(trace, FakeMessage("Il reste 12 bouteilles ?"))
    w.router.route = Mock(return_value=routing("inventory_management"))
    task = w.run("Stock de ce vin ?", "test_session")
    assert_status(task, "failed")
    assert not task.context.tool_results


def main():
    original_path = database.DB_PATH
    tests = [test_router_clarification, test_skill_clarification,
             test_repeated_clarification, test_invalid_resume,
             test_completed_cannot_resume, test_no_write_on_clarification_resume,
             test_clarification_after_lookup, test_invalid_control_arguments,
             test_mixed_control_and_write, test_plain_text_is_not_control]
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
                before = stock()
                print(f"\nTEST {i} - {test.__name__}")
                test(Path(tmp) / "traces.jsonl")
                assert stock() == before, "Stock was modified"
                print("PASS")
            finally:
                database.DB_PATH = original_path
    print(f"\nAll {len(tests)} clarification workflow tests passed!")


if __name__ == "__main__":
    main()
