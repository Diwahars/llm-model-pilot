"""Collect routing failures as labeled examples for classifier retraining."""
from __future__ import annotations

import csv
from pathlib import Path
from datetime import datetime, timezone

from routing.complex_router import extract_features

FAILURE_PATH = Path(__file__).with_name("routing_failures.csv")
FIELDS = [
    "prompt_id", "prompt", "tier", "label_source", "timestamp",
    "request_type", "reason",
]


def record_routing_failure(
    *,
    prompt_hash: str,
    complexity_tier: str,
    request_type: str,
    model: str,
    reason: str,
    prompt: str | None = None,
):
    """Append a verifier failure. If prompt is unavailable, do not fabricate it.

    To train on failures, provide the original prompt to this function.
    A hash alone cannot be used to reconstruct the training text.
    """
    if not prompt:
        return

    # Escalation indicates the prompt may need a higher complexity tier.
    # This is a pseudo-label and should be reviewed before production retraining.
    next_tier = {
        "tier1_simple": "tier2_moderate",
        "tier2_moderate": "tier3_complex",
        "tier3_complex": "tier3_complex",
    }.get(complexity_tier, complexity_tier)

    FAILURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = FAILURE_PATH.exists()
    with FAILURE_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "prompt_id": prompt_hash,
            "prompt": prompt,
            "model": model,
            "tier": next_tier,
            "label_source": "verifier_escalation_pseudo_label",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_type": request_type,
            "reason": reason,
        })
