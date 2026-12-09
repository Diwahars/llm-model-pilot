"""Bounded reference verification with escalation and late asynchronous audits."""
from __future__ import annotations
import hashlib
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

from quality.quality_config import QUALITY_THRESHOLDS
from observability.observability import log_request, log_escalation
from observability.feedback import record_routing_failure

VERIFY_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="quality-verifier")

def _parse_json(text: str) -> dict:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        match = re.search(r"\{.*\}", text or "", flags=re.S)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}

def _judge_prompt(prompt: str, candidate: str, reference: str, request_type: str) -> str:
    return f"""You are a strict evaluator. Evaluate the candidate response against the user request.
Request type: {request_type}
User request:
{prompt}
Candidate answer:
{candidate}
Independent reference answer:
{reference}
Score from 1 to 5 for correctness, completeness, and instruction-following.
For summarization, also assess factual faithfulness to the supplied source/context.
A serious factual error or unsupported claim must fail.
Return JSON only: {{"score": 1-5, "passed": true/false, "reason": "brief reason"}}."""

def _verify_job(prompt, primary_text, reference_config, send_request,
                request_type, required_fields, system_prompt, temperature):
    reference_response = send_request(
        prompt, reference_config,
        system_prompt=system_prompt, temperature=temperature,
    )
    reference_text = reference_response.output_text or ""
    threshold = QUALITY_THRESHOLDS[request_type]["minimum_score"]

    if request_type == "extraction":
        candidate = _parse_json(primary_text)
        fields = required_fields or []
        if not fields:
            raise ValueError("Extraction verification requires required_fields.")
        missing = [f for f in fields if f not in candidate or candidate[f] in (None, "")]
        score = (len(fields) - len(missing)) / len(fields)
        return {
            "passed": not missing, "score": score,
            "metric": "required_field_coverage",
            "reason": f"Missing required fields: {missing}" if missing else "All required fields present.",
            "reference_response": reference_response,
        }

    if request_type == "classification":
        def norm(value):
            return re.sub(r"\s+", " ", (value or "").strip().casefold())
        score = float(norm(primary_text) == norm(reference_text))
        return {
            "passed": score == 1.0, "score": score,
            "metric": "exact_label_match",
            "reason": "Candidate label matches reference." if score else "Candidate label differs from reference.",
            "reference_response": reference_response,
        }

    judge = send_request(
        _judge_prompt(prompt, primary_text, reference_text, request_type),
        reference_config,
        system_prompt="Return valid JSON only. Do not add markdown fences.",
        temperature=0.0,
    )
    payload = _parse_json(judge.output_text)
    try:
        score = float(payload.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(5.0, score))
    passed = bool(payload.get("passed", score >= threshold)) and score >= threshold
    return {
        "passed": passed, "score": score,
        "metric": "llm_judge_score",
        "reason": str(payload.get("reason", "Judge did not provide a reason.")),
        "reference_response": reference_response,
        "judge_response": judge,
    }

def _audit_late_result(future, *, request_id, prompt_hash, tier, primary_key, request_type, prompt):
    """Persist late verifier outcome as a separate audit row; cannot change an already returned answer."""
    try:
        result = future.result()
        ref = result.get("reference_response")
        log_request(
            request_id=request_id, prompt_hash=prompt_hash,
            complexity_tier=tier, routed_model=primary_key,
            final_model=primary_key, request_type=request_type,
            cost=None, input_tokens=None, output_tokens=None, latency_ms=None,
            quality_score=result.get("score"), escalated=False,
            verification_passed=result.get("passed"),
            verification_reason=result.get("reason"),
            verification_status="late_audit",
        )
        if not result.get("passed"):
            record_routing_failure(
                prompt_hash=prompt_hash, complexity_tier=tier,
                request_type=request_type, model=primary_key,
                reason=result.get("reason", "Verifier failure"), prompt=prompt,
            )
    except Exception as exc:
        log_request(
            request_id=request_id, prompt_hash=prompt_hash,
            complexity_tier=tier, routed_model=primary_key,
            final_model=primary_key, request_type=request_type,
            cost=None, input_tokens=None, output_tokens=None, latency_ms=None,
            quality_score=None, escalated=False,
            verification_passed=None,
            verification_reason=f"Late verifier error: {exc}",
            verification_status="error",
        )

def run_with_quality_verification(
    *, prompt: str, primary_key: str, primary_config, reference_key: str,
    reference_config, send_request, complexity_tier: str,
    request_type: str = "general", required_fields: list[str] | None = None,
    system_prompt: str = "", temperature: float = 0.7,
    verify_budget_seconds: float = 8.0,
):
    if request_type not in QUALITY_THRESHOLDS:
        raise ValueError(f"Unsupported request_type: {request_type}")
    if request_type == "extraction" and not required_fields:
        raise ValueError("Provide required_fields for extraction verification.")

    request_id = str(uuid.uuid4())
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    start = time.perf_counter()
    primary = send_request(
        prompt, primary_config,
        system_prompt=system_prompt, temperature=temperature,
    )
    primary_elapsed = time.perf_counter() - start

    future = VERIFY_POOL.submit(
        _verify_job, prompt, primary.output_text, reference_config,
        send_request, request_type, required_fields, system_prompt, temperature,
    )
    try:
        verification = future.result(timeout=max(0.1, verify_budget_seconds))
    except TimeoutError:
        future.add_done_callback(lambda f: _audit_late_result(
            f, request_id=request_id, prompt_hash=prompt_hash,
            tier=complexity_tier, primary_key=primary_key,
            request_type=request_type, prompt=prompt,
        ))
        log_request(
            request_id=request_id, prompt_hash=prompt_hash,
            complexity_tier=complexity_tier, routed_model=primary_key,
            final_model=primary_key, request_type=request_type,
            cost=primary.cost, input_tokens=primary.input_tokens,
            output_tokens=primary.output_tokens, latency_ms=primary.latency_ms,
            quality_score=None, escalated=False, verification_passed=None,
            verification_reason="Verification exceeded budget; late audit pending.",
            verification_status="pending",
        )
        return primary, {
            "status": "pending", "score": None,
            "reason": "Primary response returned; verifier continues in background. A late result cannot replace this response.",
            "escalated": False, "request_id": request_id,
        }

    reference = verification["reference_response"]
    verification_cost = reference.cost or 0.0
    if verification.get("judge_response") is not None:
        verification_cost += verification["judge_response"].cost or 0.0

    if verification["passed"]:
        actual_cost = None if primary.cost is None else primary.cost + verification_cost
        log_request(
            request_id=request_id, prompt_hash=prompt_hash,
            complexity_tier=complexity_tier, routed_model=primary_key,
            final_model=primary_key, request_type=request_type,
            cost=actual_cost, input_tokens=primary.input_tokens,
            output_tokens=primary.output_tokens, latency_ms=primary.latency_ms,
            quality_score=verification["score"], escalated=False,
            verification_passed=True, verification_reason=verification["reason"],
            verification_status="passed",
        )
        return primary, {
            "status": "passed", "score": verification["score"],
            "reason": verification["reason"], "escalated": False,
            "request_id": request_id, "verification_cost": verification_cost,
        }

    # Reuse the reference output already generated by the verifier; do not call it twice.
    escalated = reference
    cost_delta = (
        (escalated.cost or 0.0) - (primary.cost or 0.0)
        if primary.cost is not None and escalated.cost is not None else None
    )
    quality_gap = verification["score"]
    log_escalation(
        request_id=request_id, prompt_hash=prompt_hash,
        complexity_tier=complexity_tier, original_model=primary_key,
        escalated_model=reference_key, cost_delta=cost_delta,
        quality_gap=quality_gap, original_cost=primary.cost,
        escalated_cost=escalated.cost,
    )
    total_cost = (
        primary.cost + verification_cost
        if primary.cost is not None else None
    )
    log_request(
        request_id=request_id, prompt_hash=prompt_hash,
        complexity_tier=complexity_tier, routed_model=primary_key,
        final_model=reference_key, request_type=request_type,
        cost=total_cost, input_tokens=primary.input_tokens,
        output_tokens=primary.output_tokens,
        latency_ms=(time.perf_counter() - start) * 1000,
        quality_score=quality_gap, escalated=True,
        verification_passed=False, verification_reason=verification["reason"],
        verification_status="failed_escalated",
    )
    record_routing_failure(
        prompt_hash=prompt_hash, complexity_tier=complexity_tier,
        request_type=request_type, model=primary_key,
        reason=verification["reason"], prompt=prompt,
    )
    return escalated, {
        "status": "failed_escalated", "score": quality_gap,
        "reason": verification["reason"], "escalated": True,
        "original_model": primary_key, "escalated_model": reference_key,
        "cost_delta": cost_delta, "request_id": request_id,
    }
