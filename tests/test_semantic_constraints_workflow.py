"""Real registry and SQLite, mocked inference. Run from project root."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import sqlite3
import data.database as database
from models.schemas import SkillRoutingOutput
from harness.semantic_constraints import PairingConstraints, PairingSelection
from tests.test_approval_workflow import FakeMessage, make_workflow, assert_status, stock, orders


def pairing(trace, constraints, selection=None, *responses):
    workflow = make_workflow(trace, *responses)
    workflow.router.route = Mock(return_value=SkillRoutingOutput(
        status='selected', skill='wine_pairing', reason='Simulated routing', clarification_question=None))
    outputs = [constraints] + ([selection] if selection is not None else [])
    workflow.provider.generate_structured = Mock(side_effect=outputs)
    return workflow


def choose(*ids):
    return PairingSelection(recommendations=[dict(wine_id=i, explanation='Accord par contraste.') for i in ids])


def lookup(**arguments):
    return FakeMessage(calls=[('search_wines', arguments)])


def test_valid(trace):
    w = pairing(trace, PairingConstraints(colors=['white'], max_price=40), choose(1),
                lookup(color='white', max_price=40, limit=60), FakeMessage('Proposition.'))
    task = w.run('Un blanc à 40 euros maximum.', 'semantic_test')
    assert_status(task, 'completed')
    assert 'Sancerre' in task.context.final_response and '30.00 €' in task.context.final_response
    assert w.provider.generate_structured.call_count == 2
    assert task.context.iteration_count == 4
    assert 'Extracted user constraints' in w.provider.chat_with_tools.call_args.kwargs['messages'][0]['content']


def test_invalid_selection(trace):
    w = pairing(trace, PairingConstraints(colors=['white'], max_price=40), choose(99999),
                lookup(color='white', max_price=40), FakeMessage('Proposition.'))
    assert_status(w.run('Un blanc à 40 euros maximum.', 'semantic_test'), 'failed')


def test_wrong_sweetness(trace):
    w = pairing(trace, PairingConstraints(sweetness=['sweet']), None,
                lookup(sweetness='off-dry'), FakeMessage('Je propose un demi-sec.'))
    task = w.run('Je veux un vin liquoreux.', 'semantic_test')
    assert_status(task, 'completed')
    assert 'Aucun vin correspondant' in task.context.final_response
    assert 'références consultées' in task.context.final_response
    assert w.provider.generate_structured.call_count == 1


def test_empty(trace):
    w = pairing(trace, PairingConstraints(max_price=1), None,
                lookup(max_price=1), FakeMessage('Pas de résultat.'))
    task = w.run('Un vin à 1 euro maximum.', 'semantic_test')
    assert_status(task, 'completed')
    assert 'Aucun vin correspondant' in task.context.final_response


def test_clarification(trace):
    w = pairing(trace, PairingConstraints(), None,
                FakeMessage(calls=[('request_clarification', {'question':'Quel plat souhaitez-vous accompagner ?'})]))
    task = w.run('Quel vin choisir avec mon plat ?', 'semantic_test')
    assert_status(task, 'waiting_clarification')
    assert w.provider.generate_structured.call_count == 1


def test_missing_wine_evidence(trace):
    w = pairing(trace, PairingConstraints(), None,
                FakeMessage(calls=[('get_dish_details', {'name':'bar'})]), FakeMessage('Pas de résultat.'))
    assert_status(w.run('Quel vin avec le bar ?', 'semantic_test'), 'failed')


def test_structured_clarification_resume(trace):
    question = "Quel plat souhaitez-vous accompagner ?"
    initial_constraints = PairingConstraints(clarification_question=question)
    resolved_constraints = PairingConstraints(
        colors=["white"], sweetness=["dry"], max_price=40
    )
    w = pairing(
        trace, initial_constraints, None,
        lookup(color="white", sweetness="dry", max_price=40,
               limit=60, in_stock_only=True),
        FakeMessage("Voici ma proposition.")
    )
    w.provider.generate_structured.side_effect = [
        initial_constraints, resolved_constraints, choose(1)
    ]

    task = w.run(
        "Je voudrais un accord mets-vin sans préciser le plat.", "semantic_test"
    )
    assert_status(task, "waiting_clarification")
    assert task.context.clarification_question == question
    assert w.provider.chat_with_tools.call_count == 0
    assert task.context.tool_call_count == 0
    assert not task.context.tool_results

    followup = "Un chèvre frais, blanc sec en stock, 40 euros maximum."
    final = w.resume_after_clarification(task.task_id, task.session_id, followup)
    assert_status(final, "completed")
    assert final.task_id == task.task_id
    assert final.context.clarification_question is None
    assert "Sancerre" in final.context.final_response
    assert "30.00 €" in final.context.final_response
    assert w.provider.generate_structured.call_count == 3
    extraction_messages = w.provider.generate_structured.call_args_list[1].args[0]
    assert followup in extraction_messages[1]["content"]
    assert question in extraction_messages[1]["content"]


def test_ungrounded_plain_text(trace):
    w = pairing(
        trace, PairingConstraints(), None,
        FakeMessage("Je recommande un vin à 25 euros.")
    )
    task = w.run("Propose-moi un vin.", "semantic_test")
    assert_status(task, "failed")
    assert not task.context.tool_results


def test_wp02_implicit_stock_constraint(trace):
    # Replay the extracted data that caused the observed WP02 false refusal.
    extracted = dict(
        max_price=60, max_price_exclusive=True, colors=['red'],
        body=['full'], tannins=['high'],
        unsupported_constraints=['stock availability']
    )
    w = pairing(
        trace, extracted, choose(15, 6, 30),
        lookup(body='full', color='red', in_stock_only=True,
               limit=60, max_price=60),
        FakeMessage('Voici ma proposition.')
    )
    task = w.run(
        'Avec une entrecôte grillée, je cherche un rouge corsé, '
        'tannins élevés, en stock et à moins de 60 €.',
        'semantic_test'
    )
    assert_status(task, 'completed')
    answer = task.context.final_response
    assert 'Pic Saint-Loup' in answer and 'Saint-Joseph' in answer
    assert '43.50 €' in answer and '54.30 €' in answer
    assert 'ne peux pas vérifier' not in answer
    assert w.provider.generate_structured.call_count == 2


def main():
    original = database.DB_PATH
    tests = [test_valid, test_invalid_selection, test_wrong_sweetness, test_empty,
             test_clarification, test_missing_wine_evidence,
             test_structured_clarification_resume, test_ungrounded_plain_text,
             test_wp02_implicit_stock_constraint]
    for test in tests:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'test.db'
            source, dest = sqlite3.connect(original), sqlite3.connect(target)
            try:
                source.backup(dest)
            finally:
                source.close(); dest.close()
            database.DB_PATH = target
            try:
                before = stock(); before_orders = orders()
                test(Path(tmp) / 'trace.jsonl')
                assert stock() == before and orders() == before_orders
                print(test.__name__, 'PASS')
            finally:
                database.DB_PATH = original
    print(f'All {len(tests)} semantic constraint workflow tests passed!')

if __name__ == '__main__':
    main()
