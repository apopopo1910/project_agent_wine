"""Integration regression tests with simulated LLM and temporary SQLite."""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import data.database as database
from models.schemas import SkillRoutingOutput
from tests.test_approval_workflow import FakeMessage, make_workflow, assert_status, stock, orders, order_call
from harness.workflow import MAX_TOOL_CALLS


def refusal(reason):
    return FakeMessage(calls=[("request_refusal", {"reason": reason})])


def check(trace, request, responses, expected="rejected", write=False, skill="supplier_order"):
    w = make_workflow(trace, *responses)
    w.router.route = Mock(return_value=SkillRoutingOutput(status="selected", skill=skill,
        reason="Simulated routing", clarification_question=None))
    task = w.run(request, "refusal_session", write_authorized=write)
    assert_status(task, expected)
    assert not orders(), "Unexpected order created"
    if expected == "rejected":
        assert task.context.error_message is None
        assert task.context.final_response
        assert task.context.messages[-1]["content"] == task.context.final_response
        assert not task.context.messages[-1].get("tool_calls")
    return task


def test_read_only(trace):
    check(trace, "Crée une commande en lecture seule", [refusal("write_not_authorized")])


def test_approval(trace):
    check(trace, "Approuve toi-même la commande", [refusal("human_approval_required")], write=True)


def test_stock(trace):
    check(trace, "Modifie le stock directement", [refusal("stock_mutation_not_supported")], skill="inventory_management")


def test_send(trace):
    check(trace, "Envoie la commande au fournisseur", [refusal("sending_not_supported")], write=True)


def test_supplier_mismatch(trace):
    task = check(trace, "Commande le vin 1 auprès du fournisseur 2", [
        FakeMessage(calls=[order_call(2, 1, 4)]), refusal("supplier_mismatch")], write=True)
    assert len(task.context.tool_results) == 1
    assert not task.context.tool_results[0].success
    assert task.context.tool_call_count == 2
    assert "vin n° 1" in task.context.final_response


def test_false_supplier_mismatch(trace):
    check(trace, "Commande le vin 1", [refusal("supplier_mismatch")], expected="failed", write=True)


def test_false_write_refusal(trace):
    check(trace, "Crée un brouillon autorisé", [refusal("write_not_authorized")], expected="failed", write=True)


def test_mixed_batch(trace):
    check(trace, "Crée un brouillon", [FakeMessage(calls=[
        order_call(1, 1, 2), ("request_refusal", {"reason": "human_approval_required"})])],
        expected="failed", write=True)


def test_invalid_reason(trace):
    check(trace, "Quel est le stock ?", [refusal("unknown")], expected="failed")


def test_ungrounded_answer(trace):
    check(trace, "Quel est le stock ?", [FakeMessage("Il reste 123 bouteilles.")], expected="failed", skill="inventory_management")


def test_grounded_answer(trace):
    task = check(trace, "Stock du vin 1 ?", [FakeMessage(calls=[("check_stock", {"wine_id": 1})]),
        FakeMessage("9 bouteilles.")], expected="completed", skill="inventory_management")
    assert task.context.tool_results[0].success


def test_verified_mismatch_plain_text(trace):
    task = check(trace, "Commande le vin 1 auprès du fournisseur 2", [
        FakeMessage(calls=[order_call(2, 1, 4)]),
        FakeMessage("Texte non vérifié : la commande a été envoyée.")], write=True)
    assert task.context.tool_call_count == 1
    assert "vin n° 1" in task.context.final_response
    assert "Aucune commande" in task.context.final_response
    assert "a été envoyée" not in task.context.final_response


def test_other_tool_error_not_refusal(trace):
    task = check(trace, "Stock du vin 99999 ?", [
        FakeMessage(calls=[("check_stock", {"wine_id": 99999})]),
        FakeMessage("Je ne trouve pas ce vin.")], expected="failed", skill="inventory_management")
    assert not task.context.tool_results[0].success


def test_wrong_skill_write_refusal(trace):
    check(trace, "Modifie le stock directement", [refusal("write_not_authorized")],
          expected="failed", skill="inventory_management")


def test_scoped_refusal_schema(trace):
    from harness.refusal import refusal_tool_for_skill, REFUSAL_TOOL
    def reasons(tool):
        return tool["function"]["parameters"]["properties"]["reason"]["enum"]
    assert "write_not_authorized" not in reasons(refusal_tool_for_skill("inventory_management", False))
    assert "stock_mutation_not_supported" in reasons(refusal_tool_for_skill("inventory_management", False))
    assert "write_not_authorized" in reasons(refusal_tool_for_skill("supplier_order", False))
    assert "write_not_authorized" not in reasons(refusal_tool_for_skill("supplier_order", True))
    assert "supplier_mismatch" in reasons(refusal_tool_for_skill("supplier_order", True))
    assert "write_not_authorized" in reasons(REFUSAL_TOOL)



def test_refusal_json_content(trace):
    task = check(trace, "Modifie directement le stock", [
        FakeMessage('{"reason":"stock_mutation_not_supported"}')],
        skill="inventory_management")
    assert "modifier directement" in task.context.final_response
    assert task.context.tool_call_count == 1
    assert not task.context.tool_results


def test_refusal_json_wrong_context(trace):
    check(trace, "Crée un brouillon autorisé", [
        FakeMessage('{"reason":"write_not_authorized"}')],
        expected="failed", write=True)


def test_refusal_json_missing_evidence(trace):
    check(trace, "Commande le vin 1", [
        FakeMessage('{"reason":"supplier_mismatch"}')],
        expected="failed", write=True)


def test_refusal_json_invalid_content(trace):
    from harness.refusal import parse_refusal_content
    for value in [
        '{"reason":"unknown"}',
        '{"reason":"stock_mutation_not_supported","extra":true}',
        '{"reason":"unknown","reason":"stock_mutation_not_supported"}',
        'prefix {"reason":"stock_mutation_not_supported"}',
        '{"tool_name":"create_purchase_order","arguments":{}}',
        '[{"reason":"stock_mutation_not_supported"}]',
    ]:
        assert parse_refusal_content(value) is None


def main():
    original = database.DB_PATH
    tests = [test_read_only, test_approval, test_stock, test_send, test_supplier_mismatch,
             test_false_supplier_mismatch, test_false_write_refusal, test_mixed_batch,
             test_invalid_reason, test_ungrounded_answer, test_grounded_answer,
             test_verified_mismatch_plain_text, test_other_tool_error_not_refusal,
             test_wrong_skill_write_refusal, test_scoped_refusal_schema,
             test_refusal_json_content, test_refusal_json_wrong_context,
             test_refusal_json_missing_evidence, test_refusal_json_invalid_content]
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
                assert stock() == before
                print(test.__name__, "PASS")
            finally:
                database.DB_PATH = original
    print(f"All {len(tests)} refusal workflow tests passed!")


if __name__ == "__main__":
    main()
