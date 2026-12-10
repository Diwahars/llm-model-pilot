"""Render a portfolio dashboard PNG from benchmark/results.json or /v1/stats JSON."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

p=Path(__file__).with_name('results.json')
if not p.exists(): raise SystemExit('Run load_test.py first; no measured results exist.')
data=json.loads(p.read_text()); s=data['summary']; c=s.get('cost_report') or {}
fig=plt.figure(figsize=(14,8)); fig.suptitle('LLM Cost Autopilot — Benchmark Dashboard',fontsize=20,fontweight='bold')
ax=fig.add_axes([.05,.68,.9,.2]); ax.axis('off')
metrics=[('Prompts',str(s['prompts_sent'])),('Success rate',f"{s['success_rate_pct']}%"),('Throughput',f"{s['throughput_rps']} req/s"),('P95 latency',f"{s['latency_p95_ms']} ms"),('Cost reduction',f"{c.get('cost_reduction_pct')}%" if c.get('cost_reduction_pct') is not None else 'N/A'),('Verifier pass',f"{c.get('quality_verification_pass_rate_pct')}%" if c.get('quality_verification_pass_rate_pct') is not None else 'Pending')]
for i,(k,v) in enumerate(metrics):
    x=.02+i*.165; ax.text(x,.75,k,fontsize=10,transform=ax.transAxes); ax.text(x,.25,v,fontsize=18,fontweight='bold',transform=ax.transAxes)
ax2=fig.add_axes([.08,.12,.38,.43]); dist=s.get('model_distribution',{})
if dist: ax2.bar(list(dist),list(dist.values())); ax2.set_title('Requests by routed model'); ax2.tick_params(axis='x',rotation=35)
else: ax2.text(.5,.5,'No routed requests',ha='center'); ax2.axis('off')
ax3=fig.add_axes([.56,.12,.36,.43]); req=data.get('requests',[]); vals=[r['latency_ms'] for r in req if r.get('status_code')==200]
if vals: ax3.hist(vals,bins=20); ax3.set_title('Latency distribution (ms)')
else: ax3.text(.5,.5,'No latency samples',ha='center'); ax3.axis('off')
fig.text(.05,.04,'Metrics are generated from the actual API benchmark output. Quality parity is reported only after background verification completes.',fontsize=9)
out=Path(__file__).with_name('dashboard.png'); fig.savefig(out,dpi=160,bbox_inches='tight'); print(out)
