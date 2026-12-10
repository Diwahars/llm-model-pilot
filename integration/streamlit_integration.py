"""Glue between the Streamlit UI, active model registry, and quality controller."""
import os
from quality.quality_config import REFERENCE_MODEL_KEY
from quality.quality_verifier import run_with_quality_verification
from model_registry import send_request

def _provider_is_configured(config):
    required = {
        "openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY",
        "openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY",
        "nvidia": "NVIDIA_API_KEY", "gemini": "GEMINI_APIKEY",
        "ollama_cloud": "OLLAMA_API_KEY",
    }
    if config.provider_name == "ollama_local":
        return True  # Local Ollama is reachable/configured independently of API keys.
    env_name = required.get(config.provider_name)
    return bool(os.getenv(env_name)) if env_name else False

def choose_reference_model(registry: dict, exclude_key: str | None = None):
    if not registry:
        raise RuntimeError("Model registry is empty.")
    if (REFERENCE_MODEL_KEY in registry and REFERENCE_MODEL_KEY != exclude_key
            and _provider_is_configured(registry[REFERENCE_MODEL_KEY])):
        return REFERENCE_MODEL_KEY, registry[REFERENCE_MODEL_KEY]
    candidates = [
        (key, cfg) for key, cfg in registry.items()
        if key != exclude_key and cfg.quality_tier == "high" and _provider_is_configured(cfg)
    ]
    if not candidates:
        raise RuntimeError(
            f"Reference model '{REFERENCE_MODEL_KEY}' is unavailable and no other configured high-tier provider is available. Set the corresponding provider API key or ensure local Ollama is running."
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
