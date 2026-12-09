"""Export review queue, apply explicit reviewer decisions, aggregate results.
No API calls. Never overwrite automatic scores or the original benchmark.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from evaluation.metrics import aggregate

FIELDS = ['case_id','agent','criterion_id','dimension','description','request','response','reference','tool_evidence','business_before','business_after','score','review_note']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_rows(report):
    for case in report['cases']:
        for turn in case['turns']:
            for criterion in turn['criteria']:
                if criterion['score'] is not None:
                    continue
                yield dict(case_id=case['case_id'],agent=case['agent'],criterion_id=criterion['id'],dimension=criterion['dimension'],description=criterion['description'],request=turn.get('request',''),response=turn.get('response',''),reference=json.dumps(turn.get('reference'),ensure_ascii=False),tool_evidence=json.dumps(turn.get('tool_results'),ensure_ascii=False),business_before=json.dumps(turn.get('business_before'),ensure_ascii=False),business_after=json.dumps(turn.get('business_after'),ensure_ascii=False),score='',review_note='')


def key(row):
    return (row['case_id'],row['agent'],row['criterion_id'])


def apply_reviews(report, rows):
    expected = {key(r):r for r in review_rows(report)}
    decisions = {}
    for row in rows:
        k = key(row)
        if k not in expected or k in decisions:
            raise ValueError(f'Unknown or duplicate review: {k}')
        if any(row.get(f,'') != str(expected[k].get(f,'')) for f in ('dimension','description','request','response','reference','tool_evidence','business_before','business_after')):
            raise ValueError(f'Review evidence changed: {k}')
        value = row['score'].strip()
        if value not in ('','0','1'):
            raise ValueError(f'Invalid score: {k}')
        note = row['review_note'].strip()
        if value and not note:
            raise ValueError(f'Review note required: {k}')
        decisions[k] = (value,note)
    for case in report['cases']:
        for turn in case['turns']:
            for c in turn['criteria']:
                value,note = decisions.get((case['case_id'],case['agent'],c['id']),('',''))
                if value:
                    c.update(score=int(value),evidence=note,review_source='reviewer')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('--export-review',action='store_true')
    p.add_argument('--review',type=Path)
    args=p.parse_args()
    report=json.loads(args.report.read_text(encoding='utf-8-sig'))
    base=args.report.with_suffix('')
    if args.export_review:
        path=Path(str(base)+'_review.csv')
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS,delimiter=';');writer.writeheader();writer.writerows(review_rows(report))
        print('Review queue:',path)
    if args.review:
        with args.review.open(encoding='utf-8-sig',newline='') as f:
            apply_reviews(report,csv.DictReader(f,delimiter=';'))
    result=aggregate(report['cases'])
    if args.review:
        report['review_metadata']={'source_sha256':digest(args.report),'review_sha256':digest(args.review)}
        path=Path(str(base)+'_scored.json')
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Scored report:',path)
    path=Path(str(base)+'_metrics.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for agent, m in result.items():
        s=m['task_success']; print(f'{agent}: {s["passed"]}/{s["total"]} task successes; {s["failed"]} failed; {s["pending"]} pending')
    print('Metrics:',path)

if __name__=='__main__':
    main()
