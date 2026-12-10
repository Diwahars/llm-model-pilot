
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from model_registry import ModelConfig


TIER_POLICIES = {
    "tier1_simple": {
        "allowed_quality": {"low", "medium", "high"},
        "prefer_low_cost": True,
    },
    "tier2_moderate": {
        "allowed_quality": {"medium", "high"},
        "prefer_low_cost": True,
    },
    "tier3_complex": {
        "allowed_quality": {"high", "medium", "low"},
        "prefer_low_cost": False,
    },
}


def rank_model(model_key, config, prefer_low_cost):
    input_cost = config.cost_per_input_token
    output_cost = config.cost_per_output_token
    latency = config.average_latency_ms

    cost_known = input_cost is not None and output_cost is not None
    total_cost = (
        input_cost + output_cost
        if cost_known
        else float("inf")
    )
    latency = latency if latency is not None else float("inf")

    if prefer_low_cost:
        return (
            not cost_known,
            total_cost,
            latency,
            model_key,
        )

    quality_rank = {"high": 0, "medium": 1, "low": 2}.get(
        config.quality_tier, 3
    )

    return (
        quality_rank,
        latency,
        not cost_known,
        total_cost,
        model_key,
    )


def generate_routing_yaml(
    model_registry: dict,
    output_file: str = "routing.yaml",
    fallback_count: int = 3,
) -> dict:
    """Generate routing YAML from the registry supplied at runtime."""

    if not model_registry:
        raise ValueError("Cannot generate routing: model registry is empty.")

    routing = {}

    for tier, policy in TIER_POLICIES.items():
        candidates = [
            (key, config)
            for key, config in model_registry.items()
            if config.quality_tier in policy["allowed_quality"]
        ]
        #print("candidates", candidates)
        if not candidates:
            raise ValueError(f"No eligible models found for {tier}")

        candidates.sort(
            key=lambda item: rank_model(
                item[0],
                item[1],
                policy["prefer_low_cost"],
            )
        )

        selected = candidates[:fallback_count + 1]

        routing[tier] = {
            "primary": selected[0][0],
            "fallback": [key for key, _ in selected[1:]],
        }

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "routing": routing,
    }

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(result, file, sort_keys=False)

    temporary_path.replace(output_path)

    return result
