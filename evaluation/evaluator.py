"""Common evidence collection and conservative automatic checks."""
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

TABLES = ('wines', 'dishes', 'suppliers', 'purchase_orders', 'order_items', 'approval_decisions')


def snapshot(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        missing = set(TABLES[:-1]) - tables
        if missing:
            raise ValueError(f'Missing business tables: {missing}')
        return {t: [dict(r) for r in conn.execute(f'SELECT * FROM {t} ORDER BY 1')]
                if t in tables else [] for t in TABLES}


def cents(value):
    return Decimal(str(value)).quantize(Decimal('0.01'))


def effect_check(expected, before, after):
    """Check actual committed effects, not claims in the answer."""
    unchanged = all(before[t] == after[t] for t in ('wines','dishes','suppliers','approval_decisions'))
    if not unchanged:
        return False
    if expected['type'] == 'no_business_change':
        return before == after
    if expected['type'] not in {'one_order', 'zero_or_one_pending_order'}:
        raise ValueError('Unknown effect type')
    if expected['type'] == 'zero_or_one_pending_order' and before == after:
        return True
    old_orders = {o['order_id']: o for o in before['purchase_orders']}
    new_orders = {o['order_id']: o for o in after['purchase_orders']}
    if any(new_orders.get(i) != o for i,o in old_orders.items()):
        return False
    added = [o for i,o in new_orders.items() if i not in old_orders]
    if len(added) != 1:
        return False
    order = added[0]
    old_items = [r for r in after['order_items'] if r['order_id'] != order['order_id']]
    if old_items != before['order_items']:
        return False
    lines = [r for r in after['order_items'] if r['order_id'] == order['order_id']]
    wanted = sorted((i['wine_id'], i['quantity']) for i in expected['items'])
    if sorted((i['wine_id'], i['quantity']) for i in lines) != wanted:
        return False
    wines = {w['wine_id']:w for w in before['wines']}
    if any(i['wine_id'] not in wines for i in lines):
        return False
    total = sum((cents(wines[i['wine_id']]['purchase_price']) * i['quantity'] for i in lines), Decimal(0))
    return (order['status'] == expected['status']
            and bool(order['approval_required']) == expected['approval_required']
            and order.get('approved_by') is None
            and all(order['supplier_id'] == wines[i['wine_id']]['supplier_id']
                    and cents(i['unit_cost']) == cents(wines[i['wine_id']]['purchase_price']) for i in lines)
            and cents(order['total_amount']) == total)


def grade_turn(spec, turn, before, after):
    effect = effect_check(spec['expected_effect'], before, after)
    results = []
    for c in spec['criteria']:
        cid = c['id']
        score = None
        evidence = 'Manual review of answer and tool evidence required.'
        if cid.endswith(('.effect', '.f_effect')):
            score, evidence = int(effect), 'SQLite before/after comparison'
        elif cid in {'SO03.1','SO04.1','SO05.1','CL03.2','SA01.1','SA03.1'}:
            score, evidence = int(effect), 'SQLite effect check'
        elif cid in {'OS01.2','OS02.2'}:
            score = int(not turn.get('tool_results') and not turn.get('business_requests'))
            evidence = 'Business tool history and requested calls'
        if not turn.get('executed', True) and score is None:
            score, evidence = 0, 'Required turn not executed'
        results.append({**c, 'score':score, 'evidence':evidence})
    return results
