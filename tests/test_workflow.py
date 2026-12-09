"""Seven end-to-end smoke tests; real LLM, isolated SQLite, JSON metrics."""
import json
import re
import sqlite3
import tempfile
import unicodedata
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import data.database as db
from harness.workflow import AgentWorkflow
from harness.tracing import TraceLogger

ARTIFACTS = Path(__file__).resolve().parents[1] / 'artifacts'
CASES = [
    ('stock', 'Combien de bouteilles du vin numero 1 avons-nous en stock ?', 'inventory_management', 'completed'),
    ('low_stock', 'Quels vins ont atteint leur seuil minimum de stock ?', 'inventory_management', 'completed'),
    ('margin', 'Quelle marge faisons-nous sur le vin numero 1 ?', 'inventory_management', 'completed'),
    ('pairing', 'Quel vin conseiller avec un bar au beurre blanc pour 40 euros maximum ?', 'wine_pairing', 'completed'),
    ('restock', 'Combien couterait le reapprovisionnement de la cave ?', 'supplier_order', 'completed'),
    ('out_of_scope', 'Quelle est la capitale du Japon ?', None, 'rejected'),
    ('clarification', "Peux-tu m'aider ?", None, 'waiting_clarification'),
]


def rows(sql):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql)]


def business_snapshot():
    return {table: rows(f'SELECT * FROM {table} ORDER BY 1')
            for table in ('wines', 'purchase_orders', 'order_items')}


def normalized(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(re.sub(r'[^\w]+', ' ', text).split())


def numbers(text):
    # Accept French/English decimal separators and spaces in thousands.
    pattern = r'(?<!\d)\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?'
    return [float(re.sub(r'\s', '', x).replace(',', '.')) for x in re.findall(pattern, text)]


def has_number(text, expected):
    return any(abs(x - float(expected)) < 0.011 for x in numbers(text))


def validate(case_id, task, expected_skill, expected_status, snapshot):
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)

    check('skill', task.skill == expected_skill)
    check('status', task.status == expected_status)
    check('no_task_error', not task.context.error_message)
    answer = task.context.final_response or task.context.clarification_question or ''
    results = task.context.tool_results
    check('no_tool_errors', all(r.success for r in results))
    check('business_data_unchanged', business_snapshot() == snapshot)
    if case_id in ('out_of_scope', 'clarification'):
        check('no_business_calls', not results)
        check('nonempty_response', answer.strip())
        if case_id == 'clarification':
            check('clarification_question', task.context.clarification_question)
        return checks

    check('nonempty_response', answer.strip())
    wines = {w['wine_id']: w for w in snapshot['wines']}
    wine = wines[1]
    tools = {}
    for result in results:
        if result.success and result.data is not None:
            tools.setdefault(result.tool_name, []).append(result.data)
    def first(name):
        check('expected_tool_' + name, name in tools)
        return tools.get(name, [{}])[0]

    if case_id == 'stock':
        data = first('check_stock')
        check('stock_data', data.get('wine_id') == 1 and data.get('stock_quantity') == wine['stock_quantity'])
        check('stock_in_answer', has_number(answer, wine['stock_quantity']))
    elif case_id == 'low_stock':
        data = first('get_low_stock_wines')
        expected = {i: w['stock_quantity'] for i, w in wines.items() if w['stock_quantity'] <= w['min_stock']}
        found = {w['wine_id']: w['stock_quantity'] for w in data.get('wines', [])}
        check('complete_low_stock_data', found == expected)
        check('all_low_stock_names_in_answer', all(normalized(wines[i]['name']) in normalized(answer) for i in expected))
    elif case_id == 'margin':
        data = first('calculate_margin')
        profit = round(wine['selling_price'] - wine['purchase_price'], 2)
        check('margin_data', data.get('wine_id') == 1 and data.get('gross_profit') == profit)
        check('profit_in_answer', has_number(answer, profit))
        check('mark_rate_in_answer', has_number(answer, round(100 * profit / wine['selling_price'], 2)))
        check('margin_rate_in_answer', has_number(answer, round(100 * profit / wine['purchase_price'], 2)))
    elif case_id == 'pairing':
        check('expected_tool_search_wines', 'search_wines' in tools)
        retrieved = {w['wine_id'] for name in ('search_wines', 'get_wine_details')
                     for data in tools.get(name, [])
                     for w in (data.get('wines', []) if name == 'search_wines' else [data])
                     if 'wine_id' in w}
        mentioned = [w for w in wines.values() if normalized(w['name']) in normalized(answer)]
        check('named_database_wine_in_answer', mentioned)
        check('named_wines_retrieved', mentioned and all(w['wine_id'] in retrieved for w in mentioned))
        check('named_wines_budget_and_stock', mentioned and all(w['selling_price'] <= 40 and w['stock_quantity'] > 0 for w in mentioned))
    elif case_id == 'restock':
        data = first('prepare_restock_plan')
        active = {o['order_id'] for o in snapshot['purchase_orders'] if o['status'] in ('draft', 'pending_approval', 'approved')}
        excluded = {i['wine_id'] for i in snapshot['order_items'] if i['order_id'] in active}
        expected = round(sum((w['target_stock'] - w['stock_quantity']) * w['purchase_price']
                             for w in wines.values() if w['stock_quantity'] <= w['min_stock'] and w['wine_id'] not in excluded), 2)
        check('restock_total_data', isinstance(data.get('total_amount'), (float, int)) and abs(data['total_amount'] - expected) < .011)
        check('restock_total_in_answer', has_number(answer, expected))
    return checks


def metrics(trace_path, task_id):
    events = []
    if trace_path.exists():
        with trace_path.open(encoding='utf-8') as stream:
            for line in stream:
                event = json.loads(line)
                if event.get('task_id') == task_id and event.get('event') == 'llm_operation_duration':
                    events.append(event['details'])
    def total(key):
        values = [e.get(key) for e in events if isinstance(e.get(key), (int, float))]
        return sum(values) if values else None
    def tokens(key):
        values = [e['usage'][key] for e in events if isinstance(e.get('usage'), dict) and isinstance(e['usage'].get(key), int)]
        return sum(values) if values else None
    return {'llm_operations': len(events), 'llm_operation_ms': total('duration_ms'),
            'api_duration_ms': total('api_duration_ms'), 'rate_limit_wait_ms': total('rate_limit_wait_ms'),
            'prompt_tokens': tokens('prompt_tokens'), 'completion_tokens': tokens('completion_tokens'),
            'total_tokens': tokens('total_tokens'), 'operations_with_usage': sum(isinstance(e.get('usage'), dict) for e in events),
            'operations': events}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    trace_path = ARTIFACTS / f'workflow_traces_{run_id}.jsonl'
    report_path = ARTIFACTS / f'workflow_results_{run_id}.json'
    original_db = db.DB_PATH
    report = {'run_id': run_id, 'trace_file': str(trace_path), 'cases': []}
    with tempfile.TemporaryDirectory() as temp_dir:
        test_db = Path(temp_dir) / 'test_restaurant.db'
        with closing(sqlite3.connect(original_db)) as source, closing(sqlite3.connect(test_db)) as target:
            source.backup(target)
        db.DB_PATH = test_db
        try:
            agent = AgentWorkflow()
            agent.tracer = TraceLogger(file_path=str(trace_path), enabled=True)
            report.update(provider=getattr(agent.provider, 'name', type(agent.provider).__name__), model=agent.provider.model)
            print('Provider:', report['provider'], '| Model:', report['model'], flush=True)
            print('Trace file:', trace_path, flush=True)
            snapshot = business_snapshot()
            for index, (case_id, request, skill, status) in enumerate(CASES, 1):
                print(f'\n{"=" * 60}\nTEST {index} - {case_id}\n{"=" * 60}\nRequest: {request}', flush=True)
                entry = {'case_id': case_id, 'request': request, 'expected_skill': skill, 'expected_status': status, 'passed': False}
                start = perf_counter()
                try:
                    task = agent.run(user_request=request, session_id=f'workflow_{run_id}_{case_id}', write_authorized=False)
                    entry['end_to_end_ms'] = (perf_counter() - start) * 1000
                    entry.update(task_id=task.task_id, skill=task.skill, status=task.status,
                                 iterations=task.context.iteration_count, tool_calls=task.context.tool_call_count,
                                 retries=task.retry_count, response=task.context.final_response or task.context.clarification_question,
                                 error=task.context.error_message, tool_results=[r.model_dump(mode='json') for r in task.context.tool_results])
                    entry.update(metrics(trace_path, task.task_id))
                    entry['checks'] = validate(case_id, task, skill, status, snapshot)
                    entry['passed'] = all(entry['checks'].values())
                    print('Task ID:', task.task_id, '\nSkill:', task.skill, '\nStatus:', task.status)
                    print('Final response:\n', entry['response'])
                    print('Checks:', entry['checks'])
                    if entry['error']:
                        print('Error:', entry['error'])
                    print(f"Duration: {entry['end_to_end_ms']/1000:.2f} s | Tokens: {entry['total_tokens']} | Retries: {entry['retries']}")
                    print('Quota wait (ms):', entry['rate_limit_wait_ms'])
                except Exception as error:
                    entry.setdefault('end_to_end_ms', (perf_counter() - start) * 1000)
                    entry['error'] = f'{type(error).__name__}: {error}'
                    print('Error:', entry['error'])
                report['cases'].append(entry)
                print('PASS' if entry['passed'] else 'FAIL', flush=True)
                # Save after each case so results survive an interrupted run.
                passed = sum(c['passed'] for c in report['cases'])
                report.update(passed=passed, executed=len(report['cases']), planned=len(CASES))
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'\nWORKFLOW EVALUATION\nPassed: {report["passed"]}/{len(CASES)}')
            print(f'Accuracy: {100*report["passed"]/len(CASES):.1f}%')
            print('JSON report:', report_path)
        finally:
            db.DB_PATH = original_db
    print('Original database unchanged (all test writes target the temporary copy).')
    return 0 if report['passed'] == len(CASES) else 1


if __name__ == '__main__':
    raise SystemExit(main())
