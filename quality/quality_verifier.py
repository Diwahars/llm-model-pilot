"""Latency-bounded quality verification and escalation.

The primary response is verified against a highest-tier reference model.
If verification completes within VERIFY_BUDGET_SECONDS and fails, the request
is re-run on the reference model before the result is shown. If verification
exceeds the budget, the primary response is returned and the verifier result
is logged asynchronously when it completes.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

from observability.observability import log_request, log_escalation
from observability.feedback import record_routing_failure

VERIFY_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="quality-verifier")
VERIFY_BUDGET_SECONDS = float(os.getenv("VERIFY_BUDGET_SECONDS", "8"))
_PROMPT_BY_HASH = {}
QUALITY_THRESHOLDS = {
    "extraction": {"agreement": 0.90},
    "summarization": {"judge_score": 4.0},
    "classification": {"agreement": 0.90},
    "general": {"agreement": 0.75},
}


def _parse_json_object(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response."""
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except Exception:
                pass
    return {}


def _judge_with_reference(
    prompt: str,
    primary_text: str,
    reference_text: str,
    request_type: str,
    required_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Compare outputs using deterministic checks where possible and an LLM judge otherwise."""
    if request_type == "extraction":
        fields = required_fields or []
        primary_obj = _parse_json_object(primary_text)
        reference_obj = _parse_json_object(reference_text)
        if fields:
            present = sum(
                field in primary_obj and primary_obj[field] not in (None, "")
                for field in fields
            )
            agreement = present / len(fields)
            missing = [
                field for field in fields
                if field not in primary_obj or primary_obj[field] in (None, "")
            ]
            return {
                "passed": agreement >= QUALITY_THRESHOLDS["extraction"]["agreement"],
                "score": round(agreement, 4),
                "metric": "required_field_coverage",
                "reason": f"Missing required fields: {missing}" if missing else "Required fields present",
            }
        # Without an explicit field list, compare parsed key/value pairs.
        if primary_obj and reference_obj:
            keys = set(reference_obj)
            matched = sum(
                str(primary_obj.get(k, "")).strip().lower()
                == str(reference_obj.get(k, "")).strip().lower()
                for k in keys
            )
            agreement = matched / max(len(keys), 1)
            return {
                "passed": agreement >= QUALITY_THRESHOLDS["extraction"]["agreement"],
                "score": round(agreement, 4),
                "metric": "reference_field_agreement",
                "reason": "Compared extracted JSON fields",
            }

    if request_type == "classification":
        # Compare the cheap model's label to the reference model's label.
        agreement = float(primary_text.strip().lower() == reference_text.strip().lower())
        return {
            "passed": agreement >= QUALITY_THRESHOLDS["classification"]["agreement"],
            "score": agreement,
            "metric": "label_agreement",
            "reason": "Exact normalized label comparison",
        }

    # Summarization and general responses: ask the reference model to judge.
    judge_prompt = f"""
You are a strict quality evaluator. Evaluate the candidate answer against
the reference answer and the original user request.

User request:
{prompt}

Candidate answer:
{primary_text}

Reference answer from the higher-tier model:
{reference_text}

Return ONLY JSON with:
{{"score": 1-5, "passed": true/false, "reason": "short explanation"}}

Use 5 for excellent, 4 for good enough, 3 for material weaknesses,
2 for poor, and 1 for unusable. Judge factual coverage, correctness,
and whether the request was followed. Do not reward verbosity.
"""
    # The caller supplies a reference model wrapper separately for judge calls.
    return {"needs_llm_judge": True, "judge_prompt": judge_prompt}


def _verify_job(
    prompt: str,
    primary_text: str,
    reference_config,
    send_request,
    request_type: str,
    required_fields: list[str] | None,
    system_prompt: str,
    temperature: float,
) -> dict[str, Any]:
    reference = send_request(
        prompt,
        reference_config,
        system_prompt=system_prompt,
        temperature=temperature,
    )
    result = _judge_with_reference(
        prompt, primary_text, reference.output_text,
        request_type, required_fields,
    )
    if result.get("needs_llm_judge"):
        judge_response = send_request(
            result["judge_prompt"],
            reference_config,
            system_prompt="Return valid JSON only.",
            temperature=0.0,
        )
        judge = _parse_json_object(judge_response.output_text)
        score = float(judge.get("score", 0))
        result = {
            "passed": score >= QUALITY_THRESHOLDS["summarization"]["judge_score"],
            "score": score,
            "metric": "llm_judge_score",
            "reason": str(judge.get("reason", "No judge explanation returned")),
            "reference_output": reference.output_text,
            "reference_cost": reference.cost,
        }
    else:
        result["reference_output"] = reference.output_text
        result["reference_cost"] = reference.cost
    return result


def _async_audit_callback(
    future,
    *,
    prompt_hash: str,
    tier: str,
    primary_key: str,
    request_type: str,
):
    try:
        verification = future.result()
        log_request(
            prompt_hash=prompt_hash,
            complexity_tier=tier,
            routed_model=primary_key,
            cost=None,
            input_tokens=None,
            output_tokens=None,
            latency_ms=None,
            quality_score=verification.get("score"),
            escalated=False,
            request_type=request_type,
            verification_passed=verification.get("passed"),
            verification_reason=verification.get("reason"),
        )
        if not verification.get("passed"):
            record_routing_failure(
                prompt_hash=prompt_hash,
                complexity_tier=tier,
                request_type=request_type,
                model=primary_key,
                reason=verification.get("reason", "Verifier disagreement"),
                prompt=_PROMPT_BY_HASH.get(prompt_hash),
            )
    except Exception as exc:
        log_request(
            prompt_hash=prompt_hash,
            complexity_tier=tier,
            routed_model=primary_key,
            cost=None,
            input_tokens=None,
            output_tokens=None,
            latency_ms=None,
            quality_score=None,
            escalated=False,
            request_type=request_type,
            verification_passed=None,
            verification_reason=f"Verifier error: {exc}",
        )


def run_with_quality_verification(
    *,
    prompt: str,
    primary_key: str,
    primary_config,
    reference_key: str,
    reference_config,
    send_request,
    complexity_tier: str,
    request_type: str = "general",
    required_fields: list[str] | None = None,
    system_prompt: str = "",
    temperature: float = 0.7,
    verify_budget_seconds: float = VERIFY_BUDGET_SECONDS,
):
    """Run primary, verify within budget, and escalate on a verified failure."""
    import hashlib

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    primary = send_request(
        prompt, primary_config,
        system_prompt=system_prompt,
        temperature=temperature,
    )

    started = time.perf_counter()
    _PROMPT_BY_HASH[prompt_hash] = prompt
    future = VERIFY_POOL.submit(
        _verify_job,
        prompt,
        primary.output_text,
        reference_config,
        send_request,
        request_type,
        required_fields,
        system_prompt,
        temperature,
    )

    try:
        verification = future.result(timeout=max(0.1, verify_budget_seconds))
    except TimeoutError:
        # The answer can be shown now. The late verifier still audits it and
        # records failures, but cannot replace a response already shown.
        future.add_done_callback(
            lambda f: _async_audit_callback(
                f,
                prompt_hash=prompt_hash,
                tier=complexity_tier,
                primary_key=primary_key,
                request_type=request_type,
            )
        )
        log_request(
            prompt_hash=prompt_hash,
            complexity_tier=complexity_tier,
            routed_model=primary_key,
            cost=primary.cost,
            input_tokens=primary.input_tokens,
            output_tokens=primary.output_tokens,
            latency_ms=primary.latency_ms,
            quality_score=None,
            escalated=False,
            request_type=request_type,
            verification_passed=None,
            verification_reason="Verification exceeded latency budget; background audit pending",
        )
        return primary, {
            "status": "pending",
            "score": None,
            "reason": "Verifier exceeded latency budget; primary answer returned.",
            "escalated": False,
        }

    verify_latency_ms = (time.perf_counter() - started) * 1000
    if verification.get("passed"):
        log_request(
            prompt_hash=prompt_hash,
            complexity_tier=complexity_tier,
            routed_model=primary_key,
            cost=primary.cost,
            input_tokens=primary.input_tokens,
            output_tokens=primary.output_tokens,
            latency_ms=primary.latency_ms,
            quality_score=verification.get("score"),
            escalated=False,
            request_type=request_type,
            verification_passed=True,
            verification_reason=verification.get("reason"),
        )
        return primary, {
            "status": "passed",
            "score": verification.get("score"),
            "reason": verification.get("reason"),
            "escalated": False,
            "verification_latency_ms": round(verify_latency_ms, 2),
        }

    # Verification failed within the budget: escalate and return the
    # reference model's response instead of the lower-tier response.
    escalated = send_request(
        prompt,
        reference_config,
        system_prompt=system_prompt,
        temperature=temperature,
    )
    cost_delta = (
        escalated.cost - primary.cost
        if escalated.cost is not None and primary.cost is not None
        else None
    )
    quality_gap = verification.get("score")
    log_escalation(
        prompt_hash=prompt_hash,
        complexity_tier=complexity_tier,
        original_model=primary_key,
        escalated_model=reference_key,
        cost_delta=cost_delta,
        quality_gap=quality_gap,
        original_cost=primary.cost,
        escalated_cost=escalated.cost,
    )
    log_request(
        prompt_hash=prompt_hash,
        complexity_tier=complexity_tier,
        routed_model=primary_key,
        cost=(
            primary.cost + escalated.cost
            if primary.cost is not None and escalated.cost is not None
            else None
        ),
        latency_ms=primary.latency_ms + escalated.latency_ms,
        quality_score=quality_gap,
        escalated=True,
        request_type=request_type,
        verification_passed=False,
        verification_reason=verification.get("reason"),
    )
    record_routing_failure(
        prompt_hash=prompt_hash,
        complexity_tier=complexity_tier,
        request_type=request_type,
        model=primary_key,
        reason=verification.get("reason", "Quality threshold failed"),
        prompt=prompt,
    )
    return escalated, {
        "status": "failed_escalated",
        "score": quality_gap,
        "reason": verification.get("reason"),
        "escalated": True,
        "original_model": primary_key,
        "escalated_model": reference_key,
        "cost_delta": cost_delta,
    }
