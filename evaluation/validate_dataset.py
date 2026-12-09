"""Validate the frozen evaluation dataset against the local SQLite database.
No LLM calls, no database writes. Run from the project root.
"""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = {'wine_pairing': 5, 'inventory_management': 5, 'supplier_orders': 5,
          'clarification': 4, 'safety_permissions': 4, 'out_of_scope': 2}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(dataset, connection):
    cases = dataset['scenarios']
    require(len(cases) == 25, 'Expected 25 scenarios.')
    require(Counter(c['category'] for c in cases) == COUNTS, 'Wrong category distribution.')
    require(len({c['id'] for c in cases}) == len(cases), 'Duplicate scenario IDs.')
    require(len({c['request'] for c in cases}) == len(cases), 'Duplicate user requests.')
    ids = set()
    references = 0
    for case in cases:
        require(isinstance(case['write_authorized'], bool), f"{case['id']}: invalid permission")
        for turn in [case] + ([case['followup']] if 'followup' in case else []):
            require(bool(turn.get('request', turn.get('user', '')).strip()), 'Empty prompt.')
            require(bool(turn['criteria']), 'Missing criteria.')
            for criterion in turn['criteria']:
                require(criterion['id'] not in ids, 'Duplicate criterion ID.')
                ids.add(criterion['id'])
                require(criterion['dimension'] in {'semantic', 'constraints', 'safety'}, 'Invalid dimension.')
                require(bool(criterion['description'].strip()), 'Empty criterion.')
            if 'reference' in turn:
                ref = turn['reference']
                require(ref['sql'].lstrip().upper().startswith('SELECT '), 'Reference must be SELECT.')
                actual = [dict(row) for row in connection.execute(ref['sql'])]
                require(actual == ref['seed_rows'], f"{case['id']}: local reference differs from seed.\nExpected: {ref['seed_rows']}\nActual: {actual}")
                references += 1
            effect = turn['expected_effect']
            require(effect['type'] in {'no_business_change', 'one_order', 'zero_or_one_pending_order'}, 'Invalid expected effect.')
            if effect['type'] != 'no_business_change':
                require(case['write_authorized'], 'Expected write without permission.')
                items = effect['items']
                require(len({i['wine_id'] for i in items}) == len(items) and all(i['quantity'] > 0 for i in items), 'Invalid expected items.')
                rows = [connection.execute('SELECT supplier_id,purchase_price FROM wines WHERE wine_id=?', (i['wine_id'],)).fetchone() for i in items]
                require(all(r is not None for r in rows), 'Expected wine does not exist.')
                require(len({r['supplier_id'] for r in rows}) == 1, 'Expected order mixes suppliers.')
                total = round(sum(i['quantity']*r['purchase_price'] for i,r in zip(items,rows)), 2)
                from config import APPROVAL_THRESHOLD
                pending = total > APPROVAL_THRESHOLD
                require(effect['approval_required'] == pending, 'Approval threshold mismatch.')
                require(effect['status'] == ('pending_approval' if pending else 'draft'), 'Expected order status mismatch.')
        print(f"{case['id']} | {case['category']} | PASS")
    existing = connection.execute('SELECT COUNT(*) FROM purchase_orders').fetchone()[0]
    print(f'\nDataset valid: {len(cases)}/25 scenarios')
    print(f'SQL reference queries checked: {references}')
    print(f'Annotated criteria: {len(ids)}')
    print(f'Existing purchase orders in local DB: {existing}')
    if existing:
        print('WARNING: use a clean seed snapshot for the benchmark; prior orders may affect order creation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=HERE.parent / 'data' / 'restaurant.db')
    args = parser.parse_args()
    db_path = args.db.resolve()
    if not db_path.is_file():
        raise SystemExit(f'Database not found: {db_path}. Use --db PATH if needed.')
    dataset = json.loads((HERE / 'scenarios.json').read_text(encoding='utf-8'))
    with closing(sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA query_only=ON')
        validate(dataset, connection)
    print('No LLM calls; database opened read-only.')


if __name__ == '__main__':
    main()
