"""Glue between the Streamlit UI, active model registry, and quality controller."""
from quality.quality_config import REFERENCE_MODEL_KEY
from quality.quality_verifier import run_with_quality_verification
from model_registry import send_request

def choose_reference_model(registry: dict, exclude_key: str | None = None):
    if not registry:
        raise RuntimeError("Model registry is empty.")
    if REFERENCE_MODEL_KEY in registry and REFERENCE_MODEL_KEY != exclude_key:
        return REFERENCE_MODEL_KEY, registry[REFERENCE_MODEL_KEY]
    candidates = [
        (key, cfg) for key, cfg in registry.items()
        if key != exclude_key and cfg.quality_tier == "high"
    ]
    if not candidates:
        raise RuntimeError(
            f"Reference model '{REFERENCE_MODEL_KEY}' is unavailable and no other high-tier model is configured."
        )
    rank = lambda item: (
        item[1].average_latency_ms
        if item[1].average_latency_ms is not None else float("inf")
    )
    return min(candidates, key=rank)

def run_verified_request(
    prompt: str, primary_key: str, registry: dict,
    complexity_tier: str, request_type: str = "general",
    required_fields=None, system_prompt: str = "",
    temperature: float = 0.7, verify_budget_seconds: float = 8.0,
):
    if primary_key not in registry:
        raise KeyError(f"Unknown primary model key: {primary_key}")
    reference_key, reference_config = choose_reference_model(registry, primary_key)
    return run_with_quality_verification(
        prompt=prompt, primary_key=primary_key,
        primary_config=registry[primary_key],
        reference_key=reference_key, reference_config=reference_config,
        send_request=send_request, complexity_tier=complexity_tier,
        request_type=request_type, required_fields=required_fields,
        system_prompt=system_prompt, temperature=temperature,
        verify_budget_seconds=verify_budget_seconds,
    )
