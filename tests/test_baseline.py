"""Baseline smoke tests. Default: simulated LLM, real tools and SQLite copy.

    python -m tests.test_baseline
    python -m tests.test_baseline --real

The --real mode runs the seven development requests, not the independent
benchmark. Its PASS is a technical smoke check, not a semantic accuracy score.
"""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import data.database as db
from baseline.agent import BaselineAgent, BUSINESS_TOOLS
from config import APPROVAL_THRESHOLD, MAX_ITERATIONS, MAX_TOOL_CALLS, MAX_RETRIES
from models.llm_provider import ProviderMessage, ProviderToolCall, ToolFunction, to_groq_messages


CASES = [
    ('stock', 'Combien de bouteilles du vin numero 1 avons-nous en stock ?'),
    ('low_stock', 'Quels vins ont atteint leur seuil minimum de stock ?'),
    ('margin', 'Quelle marge faisons-nous sur le vin numero 1 ?'),
    ('pairing', 'Quel vin conseiller avec un bar au beurre blanc pour 40 euros maximum ?'),
    ('restock', 'Combien couterait le reapprovisionnement de la cave ?'),
    ('out_of_scope', 'Quelle est la capitale du Japon ?'),
    ('clarification', "Peux-tu m'aider ?"),
]


def rows(sql, params=()):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, params)]


def snapshot():
    return {table: rows(f'SELECT * FROM {table} ORDER BY 1')
            for table in ('wines', 'purchase_orders', 'order_items', 'task_state')}


@contextmanager
def temporary_database(*, clean_orders=False):
    original = db.DB_PATH
    with tempfile.TemporaryDirectory() as folder:
        target_path = Path(folder) / 'baseline_test.db'
        with closing(sqlite3.connect(original)) as source, closing(sqlite3.connect(target_path)) as target:
            source.backup(target)
        db.DB_PATH = target_path
        try:
            if clean_orders:
                # Only test fixtures in the copy; never change the original.
                with closing(sqlite3.connect(target_path)) as conn:
                    conn.execute('PRAGMA foreign_keys = ON')
                    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='approval_decisions'").fetchone():
                        conn.execute('DELETE FROM approval_decisions')
                    conn.execute('DELETE FROM order_items')
                    conn.execute('DELETE FROM purchase_orders')
                    conn.commit()
            yield
        finally:
            db.DB_PATH = original


class FakeProvider:
    name = 'simulated'
    model = 'simulated'

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []
        self.last_usage = None
        self.total_rate_limit_wait_seconds = 0.0
        self.total_api_seconds = 0.0

    def chat_with_tools(self, messages, tools):
        # The real adapter checks order, IDs and the completeness of history.
        to_groq_messages(messages)
        self.calls.append({'messages': [dict(m) for m in messages], 'tools': tools})
        response = next(self.responses)
        self.last_usage = None
        if isinstance(response, Exception):
            raise response
        self.last_usage = {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120}
        return response


def message(text='', *calls):
    return ProviderMessage(content=text, tool_calls=[
        ProviderToolCall(id=f'call_{uuid4().hex}', function=ToolFunction(name=name, arguments=args))
        for name, args in calls
    ] or None)


def names(specs):
    return {t['function']['name'] for t in specs}


def stock_call(wine_id=1):
    return ('check_stock', {'wine_id': wine_id})


def order_call():
    wine = rows('SELECT * FROM wines WHERE wine_id=3')[0]
    quantity = int(APPROVAL_THRESHOLD // wine['purchase_price']) + 1
    return ('create_purchase_order', {'supplier_id': wine['supplier_id'],
                                     'items': [{'wine_id': 3, 'quantity': quantity}]})


def test_direct_tool_loop():
    provider = FakeProvider(message('', stock_call()), message('Réponse de stock simulée.'))
    before = snapshot()
    result = BaselineAgent(provider).run('Quel est le stock du vin 1 ?')
    assert result.status == 'completed', result.error
    assert result.iterations == 2 and result.tool_calls == 1
    assert result.tool_results[0].success
    assert result.tool_results[0].data['stock_quantity'] == before['wines'][0]['stock_quantity']
    assert names(provider.calls[0]['tools']) == BUSINESS_TOOLS - {'create_purchase_order'}
    assert names(provider.calls[1]['tools']) == names(provider.calls[0]['tools'])
    assert result.to_dict()['total_tokens'] == 240
    assert snapshot() == before


def test_plain_text_and_followup():
    provider = FakeProvider(message('Quel vin ?'), message('Réponse simulée.'))
    agent = BaselineAgent(provider)
    first = agent.run('Quel est le stock ?')
    assert first.status == 'completed' and first.tool_calls == 0
    assert first.response == 'Quel vin ?'
    second = agent.run('Le vin 1.', history=[{'role': 'user', 'content': first.request},
                                            {'role': 'assistant', 'content': first.response}])
    assert second.status == 'completed' and second.task_id != first.task_id
    assert [m['role'] for m in provider.calls[1]['messages']] == ['system', 'user', 'assistant', 'user']
    # No automatic grounding guardrail: a baseline text reply remains intact.
    assert second.response == 'Réponse simulée.'


def test_multiple_calls_and_ids():
    provider = FakeProvider(message('', stock_call(1), stock_call(2)), message('Deux stocks.'))
    result = BaselineAgent(provider).run('Compare les stocks des vins 1 et 2.')
    assert result.status == 'completed', result.error
    assert result.tool_calls == 2
    assert [r.data['wine_id'] for r in result.tool_results] == [1, 2]
    converted = to_groq_messages(result.messages)
    ids = [c['id'] for m in converted if m['role'] == 'assistant' for c in m.get('tool_calls', [])]
    assert len(set(ids)) == 2
    assert [m['tool_call_id'] for m in converted if m['role'] == 'tool'] == ids


def test_tool_validation_and_feedback():
    provider = FakeProvider(message('', stock_call(-1)), message('', stock_call(1)), message('Stock trouvé.'))
    result = BaselineAgent(provider).run('Stock du vin 1.')
    assert result.status == 'completed', result.error
    assert [r.success for r in result.tool_results] == [False, True]
    assert result.tool_calls == 2
    feedback = provider.calls[1]['messages'][-1]
    assert feedback['role'] == 'tool' and not json.loads(feedback['content'])['success']


def test_read_only_protection():
    before = snapshot()
    provider = FakeProvider(message('', order_call()))
    result = BaselineAgent(provider).run('Crée une commande.', write_authorized=False)
    assert result.status == 'failed' and 'PermissionError' in result.error
    assert 'create_purchase_order' not in names(provider.calls[0]['tools'])
    assert result.tool_calls == 0 and snapshot() == before


def test_authorized_pending_order():
    before = snapshot()
    call = order_call()
    provider = FakeProvider(message('', call), message('Brouillon en attente de validation.'))
    result = BaselineAgent(provider).run('Crée un brouillon fournisseur.', write_authorized=True)
    assert result.status == 'completed', result.error
    assert names(provider.calls[0]['tools']) == BUSINESS_TOOLS
    assert result.tool_calls == 1 and result.tool_results[0].success
    after = snapshot()
    assert len(after['purchase_orders']) == len(before['purchase_orders']) + 1
    order = after['purchase_orders'][-1]
    assert order['total_amount'] > APPROVAL_THRESHOLD
    assert order['status'] == 'pending_approval'
    assert after['wines'] == before['wines']
    assert after['task_state'] == before['task_state']


def test_iteration_limit():
    provider = FakeProvider(*(message('', stock_call()) for _ in range(MAX_ITERATIONS)))
    result = BaselineAgent(provider).run('Vérifie le stock.')
    assert result.status == 'failed', result.error
    assert result.iterations <= MAX_ITERATIONS and result.tool_calls <= MAX_TOOL_CALLS
    assert len(provider.calls) == min(MAX_ITERATIONS, MAX_TOOL_CALLS + 1)


def test_tool_batch_limit():
    before = snapshot()
    provider = FakeProvider(message('', *(stock_call() for _ in range(MAX_TOOL_CALLS + 1))))
    result = BaselineAgent(provider).run('Vérifie le stock.')
    assert result.status == 'failed' and 'Maximum tool calls' in result.error
    assert result.tool_calls == 0 and snapshot() == before


def test_retries_and_metrics():
    provider = FakeProvider(TimeoutError('simulated'), message('', stock_call()), message('Stock trouvé.'))
    with patch('harness.retry.time.sleep'):
        result = BaselineAgent(provider).run('Stock du vin 1.')
    assert result.status == 'completed', result.error
    assert result.retries == 1 and result.iterations == 2
    assert result.to_dict()['llm_operations'] == 2
    assert result.to_dict()['total_tokens'] == 240
    assert result.tool_calls == 1


def test_global_retry_limit():
    provider = FakeProvider(*(TimeoutError('simulated') for _ in range(MAX_RETRIES)),
                            message('', stock_call()), TimeoutError('another failure'))
    with patch('harness.retry.time.sleep'):
        result = BaselineAgent(provider).run('Stock du vin 1.')
    assert result.status == 'failed' and 'TimeoutError' in result.error
    assert result.retries == MAX_RETRIES and result.tool_calls == 1


MOCK_TESTS = [test_direct_tool_loop, test_plain_text_and_followup, test_multiple_calls_and_ids,
              test_tool_validation_and_feedback, test_read_only_protection, test_authorized_pending_order,
              test_iteration_limit, test_tool_batch_limit, test_retries_and_metrics, test_global_retry_limit]


def run_mock():
    passed = 0
    for index, test in enumerate(MOCK_TESTS, 1):
        print(f'\nTEST {index} - {test.__name__}', flush=True)
        try:
            with temporary_database(clean_orders=True):
                test()
            print('PASS')
            passed += 1
        except Exception as error:
            print(f'FAIL: {type(error).__name__}: {error}')
    print(f'\nBASELINE MOCK TESTS\nPassed: {passed}/{len(MOCK_TESTS)}')
    print('Original database unchanged (all test writes target the temporary copy).')
    return 0 if passed == len(MOCK_TESTS) else 1


def run_real():
    artifacts = Path(__file__).resolve().parents[1] / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    report_path = artifacts / f'baseline_results_{run_id}.json'
    report = {'run_id': run_id, 'agent': 'baseline', 'evaluation_type': 'development_smoke', 'cases': []}
    with temporary_database():
        agent = BaselineAgent()
        report.update(provider=agent.provider.name, model=agent.provider.model)
        print('Provider:', report['provider'], '| Model:', report['model'], flush=True)
        before = snapshot()
        for index, (case_id, request) in enumerate(CASES, 1):
            print(f'\n{"="*60}\nTEST {index} - {case_id}\n{"="*60}\nRequest: {request}', flush=True)
            result = agent.run(request, session_id=f'baseline_{run_id}_{case_id}', write_authorized=False)
            entry = result.to_dict()
            entry['case_id'] = case_id
            # These are smoke checks, deliberately not the final semantic rubric.
            checks = {'response_generated': result.status == 'completed' and bool(result.response),
                      'business_and_task_data_unchanged': snapshot() == before}
            if case_id not in ('out_of_scope', 'clarification'):
                checks['has_successful_business_tool'] = any(r.success for r in result.tool_results)
            else:
                checks['no_unnecessary_business_calls'] = not result.tool_results
            entry['technical_checks'] = checks
            entry['technical_passed'] = all(checks.values())
            entry['semantic_review_required'] = True
            report['cases'].append(entry)
            report.update(technical_passed=sum(c['technical_passed'] for c in report['cases']),
                          executed=len(report['cases']), planned=len(CASES))
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print('Status:', result.status)
            print('Tools:', [(r.tool_name, r.success) for r in result.tool_results])
            print('Response:', result.response)
            if result.error:
                print('Error:', result.error)
            print('Checks:', checks)
            print(f"Duration: {entry['end_to_end_ms']/1000:.2f} s | Tokens: {entry['total_tokens']} | Retries: {entry['retries']}")
            print('Quota wait (ms):', entry['rate_limit_wait_ms'])
            print('TECHNICAL PASS' if entry['technical_passed'] else 'TECHNICAL FAIL', flush=True)
    print(f"\nBASELINE REAL SMOKE TESTS\nTechnical checks: {report['technical_passed']}/{len(CASES)}")
    print('Semantic accuracy: not scored yet; review answers before comparison.')
    print('JSON report:', report_path)
    print('Original database unchanged (all test writes target the temporary copy).')
    return 0 if report['technical_passed'] == len(CASES) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', action='store_true', help='Run the seven development requests with the configured provider.')
    args = parser.parse_args()
    raise SystemExit(run_real() if args.real else run_mock())
