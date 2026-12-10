"""OpenAI-compatible API for model-routed completions."""
from __future__ import annotations
import hashlib, hmac, json, os, time, uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field, ConfigDict

from model_registry import MODEL_REGISTRY, STATIC_MODEL_REGISTRY, build_dynamic_registry, send_request
from routing.router import route_prompt
from observability.observability import init_db, log_request, _connect
from api.queue import enqueue_verification, init_queue

BASE_DIR = Path(__file__).resolve().parents[1]
ROUTING_PATH = BASE_DIR / "routing" / "routing.yaml"
@asynccontextmanager
async def lifespan(app):
    init_db(); init_queue()
    yield

app = FastAPI(title="LLM Cost Autopilot API", version="1.0.0", description="Model-routed chat completions with cost and quality telemetry", lifespan=lifespan)

class ChatMessage(BaseModel):
    role: str
    content: str

class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    request_type: Literal["general", "extraction", "summarization", "classification"] = "general"
    required_fields: list[str] | None = None

class TierMapping(BaseModel):
    primary: str
    fallback: list[str] = Field(default_factory=list)

class RoutingConfigRequest(BaseModel):
    routing: dict[str, TierMapping]


@lru_cache(maxsize=1)
def active_registry():
    # Dynamic registry is opt-in; use it only when it actually discovers models.
    if os.getenv("USE_DYNAMIC_REGISTRY", "false").lower() == "true":
        discovered = build_dynamic_registry()
        if discovered:
            return discovered
    return MODEL_REGISTRY or STATIC_MODEL_REGISTRY


def _flatten(messages: list[ChatMessage]):
    system = "\n".join(m.content for m in messages if m.role == "system")
    prompt = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages if m.role != "system")
    return system, prompt


def _model_cost(config):
    return {
        "input_usd_per_1m_tokens": None if config.cost_per_input_token is None else round(config.cost_per_input_token * 1_000_000, 6),
        "output_usd_per_1m_tokens": None if config.cost_per_output_token is None else round(config.cost_per_output_token * 1_000_000, 6),
        "pricing_configured": config.cost_per_input_token is not None and config.cost_per_output_token is not None,
    }

@app.get("/health")
def health():
    return {"status": "ok", "service": "llm-cost-autopilot-api"}

@app.post("/v1/completions")
def create_completion(body: CompletionRequest):
    if body.stream:
        raise HTTPException(400, "stream=true is not supported yet; use stream=false")
    registry = active_registry()
    if not registry:
        raise HTTPException(503, "No models are configured. Configure provider credentials or static registry models.")
    system_prompt, prompt = _flatten(body.messages)
    try:
        route = route_prompt(prompt, model_registry=registry)
    except Exception as exc:
        raise HTTPException(503, f"Routing failed: {exc}") from exc
    model_key, config, tier = route["model_key"], route["model_config"], route["tier"]
    start = time.perf_counter()
    try:
        result = send_request(prompt, config, system_prompt=system_prompt, temperature=body.temperature, max_tokens=body.max_tokens)
    except Exception as exc:
        raise HTTPException(502, f"Provider request failed for routed model {model_key}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - start) * 1000
    request_id = str(uuid.uuid4())
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    # Insert the audit row before exposing the job to the worker (avoids a fast-worker race).
    log_request(request_id=request_id, prompt_hash=prompt_hash, complexity_tier=tier,
        routed_model=model_key, final_model=model_key, request_type=body.request_type,
        cost=result.cost, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        latency_ms=elapsed_ms, quality_score=None, escalated=False,
        verification_passed=None, verification_reason="Verification queued asynchronously.",
        verification_status="queued")
    try:
        enqueue_verification({
            "request_id": request_id, "prompt_hash": prompt_hash, "prompt": prompt,
            "system_prompt": system_prompt, "primary_model": model_key,
            "primary_text": result.output_text, "tier": tier,
            "request_type": body.request_type, "required_fields": body.required_fields,
            "temperature": body.temperature, "primary_cost": result.cost,
        })
        verification_status = "queued"
    except Exception as exc:
        verification_status = "queue_unavailable"
        with _connect() as conn:
            conn.execute("UPDATE requests SET verification_status='error', verification_reason=? WHERE request_id=?",
                (f"Could not enqueue verification: {exc}", request_id))
            conn.commit()
    return {
        "id": f"chatcmpl-{request_id.replace('-', '')[:24]}",
        "object": "chat.completion", "created": int(time.time()),
        "model": config.model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result.output_text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": result.input_tokens or 0, "completion_tokens": result.output_tokens or 0, "total_tokens": result.tokens_used or 0},
        "routing": {"request_id": request_id, "tier": tier, "model_key": model_key,
            "provider": config.provider_name, "reason": f"Complexity classifier selected {tier}; routing.yaml maps this tier to {model_key}.",
            "estimated_cost_usd": result.cost, "latency_ms": round(elapsed_ms, 2),
            "verification": verification_status},
    }

@app.get("/v1/models")
def list_models():
    registry = active_registry()
    data = []
    for key, cfg in sorted(registry.items()):
        data.append({"id": key, "provider": cfg.provider_name, "model": cfg.model_id,
            "quality_tier": cfg.quality_tier, "average_latency_ms": cfg.average_latency_ms,
            "cost": _model_cost(cfg)})
    return {"object": "list", "data": data}

@app.get("/v1/stats")
def stats():
    init_db()
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM requests WHERE verification_status != 'late_audit'").fetchall()
    completed_statuses = {"passed", "failed_post_response", "failed_escalated", "error"}
    completed_rows = [r for r in rows if r["verification_status"] in completed_statuses]
    pending_count = len(rows) - len(completed_rows)
    known_cost_rows = [r for r in completed_rows if r["cost"] is not None]
    known_cost_subtotal = sum(r["cost"] for r in known_cost_rows)
    cost_complete = bool(completed_rows) and len(known_cost_rows) == len(completed_rows)
    total_cost = known_cost_subtotal if cost_complete else None
    in_tokens = sum((r["input_tokens"] or 0) for r in completed_rows)
    out_tokens = sum((r["output_tokens"] or 0) for r in completed_rows)
    # Configurable GPT-4o reference rates; this is a modeled counterfactual, not a live quote.
    in_rate = float(os.getenv("GPT4O_INPUT_USD_PER_1M", "2.5"))
    out_rate = float(os.getenv("GPT4O_OUTPUT_USD_PER_1M", "10"))
    baseline = in_tokens * in_rate / 1_000_000 + out_tokens * out_rate / 1_000_000
    savings = baseline - total_cost if total_cost is not None else None
    verified = [r for r in completed_rows if r["verification_status"] in {"passed", "failed_post_response", "failed_escalated"} and r["verification_passed"] is not None]
    pass_rate = (sum(bool(r["verification_passed"]) for r in verified) / len(verified) * 100) if verified else None
    return {"request_count": len(rows), "completed_requests": len(completed_rows), "pending_verifications": pending_count, "actual_cost_usd": round(total_cost, 8) if total_cost is not None else None,
        "known_cost_subtotal_usd": round(known_cost_subtotal, 8), "cost_coverage_pct": round(len(known_cost_rows) / max(1, len(completed_rows)) * 100, 2),
        "gpt4o_baseline_cost_usd": round(baseline, 8), "estimated_savings_usd": round(savings, 8) if savings is not None else None,
        "cost_reduction_pct": round(savings / baseline * 100, 2) if baseline and savings is not None else None,
        "quality_verification_pass_rate_pct": round(pass_rate, 2) if pass_rate is not None else None,
        "verified_requests": len(verified), "escalation_recommendations": sum(int(r["escalated"] or 0) for r in completed_rows),
        "pricing_note": "Savings are a token-count-based GPT-4o counterfactual. Cost reduction is withheld unless every request has a configured actual cost; unknown prices are never treated as zero."}

@app.put("/v1/routing-config")
def update_routing_config(body: RoutingConfigRequest, x_admin_token: str | None = Header(default=None)):
    expected = os.getenv("ADMIN_API_TOKEN")
    if not expected:
        raise HTTPException(503, "Routing updates are disabled until ADMIN_API_TOKEN is configured.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(401, "A valid X-Admin-Token header is required.")
    registry = active_registry()
    if not body.routing:
        raise HTTPException(422, "routing must contain at least one tier mapping")
    for tier, mapping in body.routing.items():
        missing = [k for k in [mapping.primary, *mapping.fallback] if k not in registry]
        if missing:
            raise HTTPException(422, f"Tier '{tier}' references unavailable model keys: {missing}")
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "routing": {k: v.model_dump() for k, v in body.routing.items()}}
    tmp = ROUTING_PATH.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        os.replace(tmp, ROUTING_PATH)
    except OSError as exc:
        raise HTTPException(500, f"Could not persist routing config: {exc}") from exc
    return {"status": "updated", "routing": payload["routing"]}
