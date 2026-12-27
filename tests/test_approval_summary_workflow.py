"""Integration tests with real SQLite and a simulated LLM.
Run from project root: python -m tests.test_approval_summary_workflow
"""
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import data.database as database
from config import APPROVAL_THRESHOLD
from tests.test_approval_workflow import (
    create_pending, order_call, orders, stock, make_workflow,
    FakeMessage, assert_status, decide,
)


def check_summary(task):
    text = task.context.final_response
    assert f"{APPROVAL_THRESHOLD:.2f} €" in text
    assert "Aucune commande n'a été envoyée" in text
    for result in task.context.tool_results:
        if result.tool_name != "create_purchase_order" or not result.success:
            continue
        d = result.data
        assert f"Commande n° {d['order_id']}" in text
        assert d['supplier_name'] in text
        assert f"Montant total : {d['total_amount']:.2f} €" in text
        for item in d['items']:
            assert item['name'] in text
            assert f"{item['quantity']} bouteille(s) × {item['unit_cost']:.2f} €" in text
    assert len(orders()) == sum(r.success for r in task.context.tool_results
                               if r.tool_name == "create_purchase_order")


def test_single(trace):
    w, task = create_pending(trace)
    check_summary(task)
    saved = w.state_manager.load_task(task.task_id)
    assert saved.context.final_response == task.context.final_response
    assert w.provider.chat_with_tools.call_count == 1
    assert task.context.iteration_count == 1


def test_multiple(trace):
    w, task = create_pending(trace, [order_call(), order_call(2, 2, 40)])
    check_summary(task)
    assert len(task.context.pending_order_ids) == 2
    assert w.provider.chat_with_tools.call_count == 1


def test_mixed(trace):
    w = make_workflow(trace, FakeMessage(calls=[order_call(quantity=1),
                                               order_call(2, 2, 40)]))
    task = w.run("Prépare deux commandes distinctes.", "test_session", write_authorized=True)
    assert_status(task, "waiting_approval")
    check_summary(task)
    assert len(task.context.pending_order_ids) == 1
    assert "— brouillon" in task.context.final_response
    assert "— en attente d'approbation" in task.context.final_response
    assert w.provider.chat_with_tools.call_count == 1


def test_resume(trace):
    w, task = create_pending(trace)
    decide(w, task, task.context.pending_order_ids[0])
    resumed = make_workflow(trace, FakeMessage("Décision enregistrée."))
    final = resumed.resume_after_approval(task.task_id, task.session_id)
    assert_status(final, "completed")
    assert "approuvée" in final.context.final_response
    assert len(orders()) == 1
    assert orders()[0]['status'] == 'approved'


def main():
    original = database.DB_PATH
    tests = [test_single, test_multiple, test_mixed, test_resume]
    for test in tests:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'test.db'
            source = sqlite3.connect(original)
            destination = sqlite3.connect(target)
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
                            conn.execute('DELETE FROM approval_decisions')
                        conn.execute('DELETE FROM order_items')
                        conn.execute('DELETE FROM purchase_orders')
                finally:
                    conn.close()
                before = stock()
                test(Path(tmp) / 'traces.jsonl')
                assert stock() == before
                print(f'{test.__name__} PASS')
            finally:
                database.DB_PATH = original
    print(f'All {len(tests)} approval summary workflow tests passed!')


if __name__ == '__main__':
    main()
