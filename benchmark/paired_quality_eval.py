"""Paired quality check: compare routed outputs with GPT-4o reference + judge.

Requires benchmark/results.json and OPENAI_API_KEY. This incurs GPT-4o reference
and judge calls per successful prompt. Use --limit for a smaller evaluation set.
"""
import argparse, json, os
from pathlib import Path
from model_registry import STATIC_MODEL_REGISTRY, send_request
from quality.quality_verifier import _verify_job

p=Path(__file__).with_name('results.json')
ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=600); ap.add_argument('--model-key',default='gpt-4o'); args=ap.parse_args()
if not p.exists(): raise SystemExit('Run load_test.py first.')
if args.model_key not in STATIC_MODEL_REGISTRY: raise SystemExit(f"Unknown static reference key: {args.model_key}")
reference=STATIC_MODEL_REGISTRY[args.model_key]
data=json.loads(p.read_text()); results=[]
for row in data['requests']:
    if row.get('status_code') != 200 or not row.get('answer'): continue
    if len(results) >= args.limit: break
    try:
        outcome=_verify_job(row['prompt'], row['answer'], reference, send_request, 'general', None, '', 0.0)
        judge=outcome.get('judge_response')
        results.append({'case_id':row['case_id'],'model_key':row.get('model_key'),'score':outcome['score'],'passed':outcome['passed'],'reason':outcome['reason'],
            'reference_cost_usd':outcome['reference_response'].cost,'judge_cost_usd':judge.cost if judge else None})
    except Exception as exc:
        results.append({'case_id':row['case_id'],'passed':None,'error':str(exc)})
valid=[r for r in results if r.get('passed') is not None]
report={'reference_model':args.model_key,'evaluated':len(results),'valid_evaluations':len(valid),'judge_pass_rate_pct':round(sum(bool(r['passed']) for r in valid)/len(valid)*100,2) if valid else None,
        'mean_judge_score':round(sum(r['score'] for r in valid)/len(valid),3) if valid else None,
        'note':'GPT-4o judge pass rate is a quality proxy, not a statistically rigorous equivalence test. Report sample size and confidence interval; use human-reviewed golden labels for high-stakes parity claims.',
        'results':results}
out=Path(__file__).with_name('paired_quality.json'); out.write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
