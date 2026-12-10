"""Build a concise Markdown benchmark report from measured run artifacts."""
import json
from pathlib import Path
p=Path(__file__).parent
results=p/'results.json'
if not results.exists(): raise SystemExit('No benchmark/results.json. Run load_test.py first.')
data=json.loads(results.read_text()); s=data['summary']; c=s.get('cost_report') or {}
paired_path=p/'paired_quality.json'; paired=json.loads(paired_path.read_text()) if paired_path.exists() else {}
fmt=lambda x, suffix='': 'N/A' if x is None else f'{x}{suffix}'
lines=[
'# LLM Cost Autopilot — measured benchmark report','',
'> This report is generated from benchmark output. Keep it with the exact code commit, provider model IDs, and pricing assumptions.','',
'## Headline','',
 f"- **Cost reduction vs GPT-4o counterfactual:** {fmt(c.get('cost_reduction_pct'), '%')}",
 f"- **Async verifier pass rate:** {fmt(c.get('quality_verification_pass_rate_pct'), '%')}",
 f"- **Paired GPT-4o judge pass rate:** {fmt(paired.get('judge_pass_rate_pct'), '%')}",
 f"- **Requests completed / sent:** {c.get('completed_requests','N/A')} / {s.get('prompts_sent','N/A')}", '',
'## Load test','',
 f"- Successful: {s.get('successful')} ({s.get('success_rate_pct')}%)", f"- Failed: {s.get('failed')}",
 f"- Wall time: {s.get('wall_time_seconds')} seconds", f"- Throughput: {s.get('throughput_rps')} requests/second",
 f"- P50 / P95 latency: {s.get('latency_p50_ms')} / {s.get('latency_p95_ms')} ms", '',
'## Cost accounting','',
 f"- Actual cost: {fmt(c.get('actual_cost_usd'), ' USD')}", f"- Known-cost subtotal: {fmt(c.get('known_cost_subtotal_usd'), ' USD')}",
 f"- Cost coverage: {fmt(c.get('cost_coverage_pct'), '%')}", f"- GPT-4o counterfactual: {fmt(c.get('gpt4o_baseline_cost_usd'), ' USD')}",
 f"- Estimated savings: {fmt(c.get('estimated_savings_usd'), ' USD')}", '',
'## Quality and limitations','',
 f"- Verified requests: {c.get('verified_requests','N/A')}", f"- Pending verifications: {c.get('pending_verifications','N/A')}",
 f"- Escalation/failure flags: {c.get('escalations','N/A')}",
 f"- Paired reference evaluations: {paired.get('valid_evaluations','N/A')}",
 f"- Paired evaluation note: {paired.get('note','Not run; quality parity not established.')}", '',
'Cost reduction is a token-count-based GPT-4o counterfactual, not a same-output paired billing replay. The judge pass rate is a proxy and must not be described as statistical quality equivalence. For a defensible quality-parity claim, run a human-reviewed golden set with a predeclared non-inferiority margin.',''
]
out=p/'final_cost_savings_report.md'; out.write_text('\n'.join(lines),encoding='utf-8'); print(out)
