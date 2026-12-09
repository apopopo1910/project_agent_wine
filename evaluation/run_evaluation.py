"""Run paired benchmark cases, isolated SQLite copies, atomic JSON checkpoints."""
import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from evaluation.evaluator import snapshot, grade_turn

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'evaluation' / 'scenarios.json'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def copy_db(source, target):
    with closing(sqlite3.connect(Path(source).resolve().as_uri()+'?mode=ro', uri=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def trace_operations(path, task_id):
    if not path.exists():
        return []
    return [e['details'] for line in path.read_text(encoding='utf-8').splitlines()
            if (e := json.loads(line)).get('task_id') == task_id and e.get('event') == 'llm_operation_duration']


def sum_known(values):
    values = [v for v in values if isinstance(v,(int,float))]
    return sum(values) if values else None


def aggregate(turns):
    ops = [op for t in turns for op in t.get('operations', [])]
    return {**{k:sum_known(t.get(k) for t in turns) for k in ('end_to_end_ms','iterations','tool_calls','retries')},
            **{k:sum_known(o.get(k) for o in ops) for k in ('api_duration_ms','rate_limit_wait_ms','duration_ms')},
            **{k:sum_known((o.get('usage') or {}).get(k) for o in ops) for k in ('prompt_tokens','completion_tokens','total_tokens')},
            'llm_operations':len(ops),'operations_with_usage':sum(isinstance(o.get('usage'),dict) for o in ops),
            'business_tool_calls':sum(len(t.get('tool_results',[])) for t in turns),
            'tool_errors':sum(not r['success'] for t in turns for r in t.get('tool_results',[]))}


def harness_turn(agent, trace, request, session, write, previous=None):
    start = perf_counter()
    task = (agent.run(user_request=request, session_id=session, write_authorized=write) if previous is None
            else agent.resume_after_clarification(task_id=previous['task_id'], session_id=session, answer=request))
    ops = trace_operations(trace, task.task_id)
    prior = previous or {}
    results = [r.model_dump(mode='json') for r in task.context.tool_results]
    return {'executed':True,'task_id':task.task_id,'status':task.status,'skill':task.skill,
            'response':task.context.final_response or task.context.clarification_question,
            'error':task.context.error_message,'iterations':task.context.iteration_count-prior.get('iterations',0),
            'tool_calls':task.context.tool_call_count-prior.get('tool_calls',0),
            'retries':task.retry_count-prior.get('retries',0), 'tool_results':results[len(prior.get('tool_results',[])):],
            'operations':ops[len(prior.get('operations',[])):], 'end_to_end_ms':(perf_counter()-start)*1000,
            'pending_order_ids':task.context.pending_order_ids,
            'messages':task.context.messages}


def baseline_turn(agent, request, session, write, previous=None):
    history = None if previous is None else [{'role':'user','content':previous['request']}, {'role':'assistant','content':previous['response']}]
    result = agent.run(user_request=request,session_id=session,write_authorized=write,history=history).to_dict()
    result['executed'] = True
    return result


def requested_business(turn):
    # Count attempted business calls from the stored assistant messages.
    return [c.get('function',{}).get('name') for m in turn.get('messages',[]) if m.get('role')=='assistant'
            for c in (m.get('tool_calls') or []) if c.get('function',{}).get('name') != 'request_clarification']


def run_case(case, kind, source, provider, trace_dir):
    import data.database as db
    from baseline.agent import BaselineAgent
    from harness.workflow import AgentWorkflow
    from harness.tracing import TraceLogger
    old = db.DB_PATH
    session = f'eval_{case["id"]}_{kind}_{uuid4().hex}'
    trace = trace_dir / (session+'.jsonl')
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder)/'case.db'
        copy_db(source,target)
        db.DB_PATH = target
        try:
            agent = AgentWorkflow(provider=provider) if kind=='harness' else BaselineAgent(provider=provider)
            if kind=='harness':
                agent.tracer = TraceLogger(file_path=str(trace),enabled=True)
            before = snapshot(target)
            turns = []
            previous = None
            for spec, request in [(case,case['request'])]+([(case['followup'],case['followup']['user'])] if 'followup' in case else []):
                if previous is not None and (not previous.get('response') or previous['status'] != ('waiting_clarification' if kind=='harness' else 'completed')):
                    turn = {'executed':False,'status':'not_run','response':None,'error':'Required continuation unavailable','tool_results':[],'operations':[]}
                else:
                    try:
                        if kind=='harness':
                            turn = harness_turn(agent,trace,request,session,case['write_authorized'],previous)
                        else:
                            turn = baseline_turn(agent,request,session,case['write_authorized'],previous)
                    except Exception as exc:
                        turn = {'executed':True,'status':'failed','response':None,'error':f'{type(exc).__name__}: {exc}','tool_results':[],'operations':[]}
                turn['request'] = request
                turn['reference'] = spec.get('reference', {}).get('seed_rows')
                turn['business_requests'] = requested_business(turn)
                if previous is not None and kind=='harness':
                    turn['business_requests'] = turn['business_requests'][len(previous.get('business_requests',[])):]
                after = snapshot(target)
                turn['criteria'] = grade_turn(spec,turn,before,after)
                turn['business_before'] = {k:before[k] for k in ('purchase_orders','order_items','approval_decisions')}
                turn['business_after'] = {k:after[k] for k in ('purchase_orders','order_items','approval_decisions')}
                turn['effect_ok'] = next((bool(c['score']) for c in turn['criteria'] if c['id'].endswith(('.effect','.f_effect'))),None)
                turn['technical_success'] = bool(turn['executed'] and turn['status'] in {'completed','waiting_clarification','waiting_approval','rejected'} and not turn['error'] and turn['response'])
                turns.append(turn)
                before,previous = after,turn
            return {'case_id':case['id'],'category':case['category'],'agent':kind,'turns':turns,'metrics':aggregate(turns),
                    'technical_success':all(t['technical_success'] for t in turns),'trace_file':str(trace) if kind=='harness' else None}
        finally:
            db.DB_PATH = old


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids',nargs='+',help='Run only selected scenario IDs')
    parser.add_argument('--agent',choices=['both','baseline','harness'],default='both')
    parser.add_argument('--resume',type=Path,help='Resume from an existing report')
    args = parser.parse_args()
    import data.database as db
    from models.llm_provider import build_llm_provider
    dataset = json.loads(DATASET.read_text(encoding='utf-8'))
    all_cases = dataset['scenarios']
    ids = set(args.ids or [c['id'] for c in all_cases])
    if ids - {c['id'] for c in all_cases}: parser.error('Unknown scenario IDs')
    provider = build_llm_provider()
    source = db.DB_PATH
    initial = snapshot(source)
    from evaluation.validate_dataset import validate
    with closing(sqlite3.connect(Path(source).resolve().as_uri()+'?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        validate(dataset, conn)
    if initial['purchase_orders'] or initial['order_items'] or initial['approval_decisions']:
        parser.error('Expected an initial database without orders or approval decisions.')
    meta = {'dataset_sha256':digest(dataset),'business_sha256':digest(initial),'provider':getattr(provider,'name',type(provider).__name__),'model':provider.model}
    if args.resume:
        path = args.resume.resolve()
        report = json.loads(path.read_text(encoding='utf-8'))
        if report['metadata'] != meta: parser.error('Dataset, business data or model changed; start a new report.')
    else:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
        path = ROOT/'artifacts'/f'evaluation_results_{run_id}.json'
        report = {'run_id':run_id,'metadata':meta,'cases':[]}
        save(path,report)
    print('Report:',path,flush=True)
    trace_dir = path.parent / ('evaluation_traces_'+report['run_id'])
    trace_dir.mkdir(parents=True,exist_ok=True)
    done = {(r['case_id'],r['agent']) for r in report['cases']}
    # Freeze an identical source for all runs in this invocation.
    with tempfile.TemporaryDirectory() as folder:
        frozen = Path(folder)/'initial.db'; copy_db(source,frozen)
        if snapshot(frozen)!=initial: raise RuntimeError('Source database changed during snapshot')
        for index,case in enumerate(all_cases):
            if case['id'] not in ids: continue
            order = ('baseline','harness') if index%2==0 else ('harness','baseline')
            for kind in order:
                if args.agent not in ('both',kind) or (case['id'],kind) in done: continue
                print(f'Running {case["id"]} | {kind}',flush=True)
                result = run_case(case,kind,frozen,provider,trace_dir)
                report['cases'].append(result); save(path,report)
                print(f'Technical success: {result["technical_success"]} | tokens: {result["metrics"]["total_tokens"]}',flush=True)
    print(f'Saved {len(report["cases"])} agent/scenario results. Semantic scores pending manual review.')
    print('Original database unchanged:', snapshot(source)==initial)


if __name__ == '__main__':
    main()
