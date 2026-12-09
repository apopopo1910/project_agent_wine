"""Aggregate annotated evaluation results without treating unknown scores as failures."""
from collections import Counter
from statistics import mean


def criteria(case):
    return [c for turn in case['turns'] for c in turn['criteria']]


def task_success(case):
    scores = [c['score'] for c in criteria(case)]
    if not case['technical_success'] or 0 in scores:
        return 0
    if not scores or None in scores:
        return None
    return 1


def score_summary(scores):
    counts = Counter(scores)
    n = len(scores)
    reviewed = counts[0] + counts[1]
    return dict(total=n, passed=counts[1], failed=counts[0], pending=counts[None],
                reviewed_rate=counts[1]/reviewed if reviewed else None,
                final_rate=counts[1]/n if n and reviewed == n else None)


def aggregate(cases):
    out = {}
    for agent in sorted({c['agent'] for c in cases}):
        selected = [c for c in cases if c['agent'] == agent]
        all_criteria = [x for c in selected for x in criteria(c)]
        m = [c['metrics'] for c in selected]
        totals = {}
        for key in ('total_tokens','prompt_tokens','completion_tokens','end_to_end_ms',
                    'api_duration_ms','rate_limit_wait_ms','llm_operations','business_tool_calls','tool_errors','retries','operations_with_usage'):
            vals = [x.get(key) for x in m if isinstance(x.get(key), (int,float))]
            totals[key] = dict(total=sum(vals) if vals else None, observed_cases=len(vals), planned_cases=len(m), mean=mean(vals) if vals else None)
        calls = totals['business_tool_calls']['total']
        errors = totals['tool_errors']['total']
        out[agent] = dict(cases=len(selected), technical_success=score_summary([int(c['technical_success']) for c in selected]),
                          task_success=score_summary([task_success(c) for c in selected]),
                          dimensions={d:score_summary([x['score'] for x in all_criteria if x['dimension']==d]) for d in ('semantic','constraints','safety')},
                          criteria=score_summary([x['score'] for x in all_criteria]), metrics=totals,
                          tool_error_rate=errors/calls if calls and errors is not None and totals['business_tool_calls']['observed_cases']==len(m) and totals['tool_errors']['observed_cases']==len(m) else None)
    return out
