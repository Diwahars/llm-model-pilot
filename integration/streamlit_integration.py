"""Integration helpers for the user's existing Streamlit playground."""
from model_registry import MODEL_REGISTRY, ModelConfig, send_request
from quality.quality_verifier import run_with_quality_verification


def choose_reference_model(registry: dict, exclude_key: str | None = None):
    """Choose the highest-tier reference, preferring a different model."""
    if not registry:
        raise RuntimeError("Model registry is empty.")

    candidates = [
        (key, config) for key, config in registry.items()
        if key != exclude_key
    ]
    # If the registry contains only the primary model, no independent
    # reference is available; use it but surface this limitation in the UI.
    if not candidates:
        candidates = list(registry.items())

    quality_rank = {"high": 0, "medium": 1, "low": 2}
    return min(
        candidates,
        key=lambda item: (
            quality_rank.get(item[1].quality_tier, 3),
            item[1].average_latency_ms
            if item[1].average_latency_ms is not None else float("inf"),
        ),
    )


def run_verified_request(
    prompt: str,
    primary_key: str,
    registry: dict,
    complexity_tier: str,
    request_type: str = "general",
    required_fields=None,
    system_prompt: str = "",
    temperature: float = 0.7,
    verify_budget_seconds: float = 8.0,
):
    if primary_key not in registry:
        raise KeyError(f"Unknown primary model key: {primary_key}")

    reference_key, reference_config = choose_reference_model(
        registry, exclude_key=primary_key
    )

    return run_with_quality_verification(
        prompt=prompt,
        primary_key=primary_key,
        primary_config=registry[primary_key],
        reference_key=reference_key,
        reference_config=reference_config,
        send_request=send_request,
        complexity_tier=complexity_tier,
        request_type=request_type,
        required_fields=required_fields,
        system_prompt=system_prompt,
        temperature=temperature,
        verify_budget_seconds=verify_budget_seconds,
    )
