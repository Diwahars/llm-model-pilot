"""Background quality verifier. Run as a separate Docker Compose service."""
import json, logging, os, time
from api.queue import claim_job, finish_job
from model_registry import MODEL_REGISTRY, STATIC_MODEL_REGISTRY, build_dynamic_registry, send_request
from integration.streamlit_integration import choose_reference_model
from quality.quality_verifier import _verify_job
from observability.observability import _connect, log_escalation
from observability.feedback import record_routing_failure

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("autopilot-worker")

def registry():
    if os.getenv("USE_DYNAMIC_REGISTRY", "false").lower() == "true":
        d = build_dynamic_registry()
        if d: return d
    return MODEL_REGISTRY or STATIC_MODEL_REGISTRY

def update_request(request_id, **fields):
    allowed = {"quality_score", "verification_passed", "verification_reason", "verification_status", "escalated", "final_model", "cost"}
    fields = {k:v for k,v in fields.items() if k in allowed}
    if not fields: return
    with _connect() as c:
        c.execute("UPDATE requests SET " + ",".join(f"{k}=?" for k in fields) + " WHERE request_id=?", [*fields.values(), request_id])
        c.commit()

def process(job):
    payload = json.loads(job['payload']); reg = registry()
    primary_key = payload['primary_model']
    if primary_key not in reg: raise KeyError(f"Primary model {primary_key} no longer exists in registry")
    reference_key, reference_cfg = choose_reference_model(reg, primary_key)
    result = _verify_job(payload['prompt'], payload['primary_text'], reference_cfg, send_request,
        payload.get('request_type','general'), payload.get('required_fields'), payload.get('system_prompt',''), payload.get('temperature',0.7))
    ref = result['reference_response']
    if result['passed']:
        update_request(payload['request_id'], quality_score=result['score'], verification_passed=1,
            verification_reason=result['reason'], verification_status='passed')
        judge = result.get('judge_response')
        verification_cost = (ref.cost or 0.0) + ((judge.cost or 0.0) if judge is not None else 0.0)
        with _connect() as c:
            c.execute("UPDATE requests SET cost=CASE WHEN cost IS NULL THEN NULL ELSE cost+? END WHERE request_id=?", (verification_cost, payload['request_id']))
            c.commit()
        return
    # Verification is asynchronous: record failure/escalation for audit, but cannot replace an already returned API response.
    judge = result.get('judge_response')
    verification_cost = (ref.cost or 0.0) + ((judge.cost or 0.0) if judge is not None else 0.0)
    primary_cost = payload.get('primary_cost')
    delta = (ref.cost - primary_cost) if ref.cost is not None and primary_cost is not None else None
    log_escalation(request_id=payload['request_id'], prompt_hash=payload['prompt_hash'], complexity_tier=payload['tier'],
        original_model=primary_key, escalated_model=reference_key, cost_delta=delta,
        quality_gap=result['score'], original_cost=primary_cost, escalated_cost=ref.cost)
    record_routing_failure(prompt_hash=payload['prompt_hash'], complexity_tier=payload['tier'],
        request_type=payload.get('request_type','general'), model=primary_key,
        reason=result['reason'], prompt=payload['prompt'])
    update_request(payload['request_id'], quality_score=result['score'], verification_passed=0,
        verification_reason=result['reason'] + ' (post-response audit; response was already returned)',
        verification_status='failed_post_response', escalated=1, final_model=primary_key)
    with _connect() as c:
        c.execute("UPDATE requests SET cost=CASE WHEN cost IS NULL THEN NULL ELSE cost+? END WHERE request_id=?", (verification_cost, payload['request_id']))
        c.commit()

def _run_job(job):
    try:
        process(job); finish_job(job['id'])
    except Exception as exc:
        log.exception('Verification job %s failed', job['id'])
        try:
            payload = json.loads(job['payload'])
            update_request(payload['request_id'], verification_status='error', verification_passed=0,
                verification_reason=f'Verifier job failed: {exc}', cost=None)
        except Exception:
            log.exception('Could not persist verifier error state')
        finish_job(job['id'], str(exc))

def main():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    poll = float(os.getenv('WORKER_POLL_SECONDS','0.25'))
    workers = max(1, int(os.getenv('VERIFIER_WORKERS','4')))
    pending = set()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='verify') as pool:
        while True:
            # Keep the queue moving while allowing independent verification jobs to overlap.
            pending = {f for f in pending if not f.done()}
            job = claim_job() if len(pending) < workers else None
            if job:
                pending.add(pool.submit(_run_job, job))
            else:
                time.sleep(poll)

if __name__ == '__main__': main()
