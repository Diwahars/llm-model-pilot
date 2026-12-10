"""Concurrent 600-prompt benchmark against a running Autopilot API.

Usage: python benchmark/load_test.py --url http://localhost:8000 --count 600 --concurrency 10
Writes benchmark/results.json and benchmark/results.csv. Real provider calls incur cost.
"""
import argparse, asyncio, csv, json, random, statistics, time
from pathlib import Path
import httpx

TEMPLATES = {
    "simple": [
        "Explain {topic} in one sentence.",
        "What does {topic} mean? Give a concise definition.",
        "List three practical uses of {topic}.",
    ],
    "moderate": [
        "Compare {topic} with {other} in a table covering strengths, weaknesses, and use cases.",
        "Summarize the trade-offs of adopting {topic} for a small engineering team.",
        "Create a five-step implementation checklist for {topic}.",
    ],
    "complex": [
        "Design a production architecture using {topic}. Include components, failure modes, observability, security controls, and rollout stages.",
        "Analyze when to choose {topic} over {other}. State assumptions, quantify operational trade-offs qualitatively, and give a decision framework.",
        "Propose a migration plan from {other} to {topic}, including compatibility risks, testing strategy, rollback, and success metrics.",
    ],
}
TOPICS = ["FastAPI", "RAG retrieval", "Qdrant HNSW", "SQLite WAL", "Kubernetes autoscaling", "LLM evaluation", "message queues", "OAuth2", "vector search", "distributed tracing", "feature stores", "prompt caching", "model quantization", "hybrid search", "event-driven systems", "rate limiting", "blue-green deployment", "data contracts", "semantic caching", "agent orchestration"]

def make_prompts(count, seed=42):
    rng = random.Random(seed); levels = list(TEMPLATES)
    weights = [0.45, 0.35, 0.20]
    prompts=[]
    for i in range(count):
        level = rng.choices(levels, weights=weights, k=1)[0]
        topic, other = rng.sample(TOPICS, 2)
        template = rng.choice(TEMPLATES[level])
        prompts.append({"case_id":i+1,"expected_bucket":level,"prompt":template.format(topic=topic,other=other)})
    return prompts

async def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--url',default='http://localhost:8000'); ap.add_argument('--count',type=int,default=600); ap.add_argument('--concurrency',type=int,default=10); ap.add_argument('--timeout',type=float,default=120); ap.add_argument('--verification-wait',type=int,default=300); args=ap.parse_args()
    prompts=make_prompts(args.count); sem=asyncio.Semaphore(args.concurrency); rows=[]
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        async def one(item):
            async with sem:
                start=time.perf_counter()
                try:
                    resp=await client.post(args.url.rstrip('/')+'/v1/completions',json={"messages":[{"role":"user","content":item['prompt']}],"temperature":0.2})
                    elapsed=(time.perf_counter()-start)*1000
                    data=resp.json() if resp.content else {}
                    rows.append({**item,"status_code":resp.status_code,"latency_ms":round(elapsed,2),"model_key":data.get('routing',{}).get('model_key'),"tier":data.get('routing',{}).get('tier'),"cost_usd":data.get('routing',{}).get('estimated_cost_usd'),"request_id":data.get('routing',{}).get('request_id'),"answer":(data.get('choices') or [{}])[0].get('message',{}).get('content'),"error":data.get('detail') if resp.status_code>=400 else None})
                except Exception as exc:
                    rows.append({**item,"status_code":0,"latency_ms":round((time.perf_counter()-start)*1000,2),"error":str(exc)})
        started=time.perf_counter(); await asyncio.gather(*(one(p) for p in prompts)); duration=time.perf_counter()-started
    rows.sort(key=lambda x:x['case_id']); lat=[r['latency_ms'] for r in rows if r['status_code']==200]
    success=[r for r in rows if r['status_code']==200]
    summary={"target_url":args.url,"prompts_sent":args.count,"successful":len(success),"failed":len(rows)-len(success),"success_rate_pct":round(len(success)/max(1,len(rows))*100,2),"wall_time_seconds":round(duration,2),"throughput_rps":round(len(success)/max(duration,0.001),2),"latency_p50_ms":round(statistics.median(lat),2) if lat else None,"latency_p95_ms":round(sorted(lat)[int(.95*(len(lat)-1))],2) if lat else None,"model_distribution":{},"cost_report":None}
    for r in success: summary['model_distribution'][r['model_key']]=summary['model_distribution'].get(r['model_key'],0)+1
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            deadline=time.monotonic()+args.verification_wait
            while True:
                summary['cost_report']=(await client.get(args.url.rstrip('/')+'/v1/stats')).json()
                if summary['cost_report'].get('verified_requests',0) >= len(success) or time.monotonic() >= deadline: break
                await asyncio.sleep(2)
            summary['verification_wait_complete'] = summary['cost_report'].get('verified_requests',0) >= len(success)
        except Exception as exc: summary['stats_error']=str(exc)
    out=Path(__file__).parent; (out/'results.json').write_text(json.dumps({"summary":summary,"requests":rows},indent=2),encoding='utf-8')
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary,indent=2))
    if not success: raise SystemExit('No successful requests; no valid cost/quality claim can be made.')

if __name__=='__main__': asyncio.run(main())
