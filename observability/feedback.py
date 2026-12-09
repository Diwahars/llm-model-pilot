"""Store verifier failures for review before classifier retraining."""
from __future__ import annotations
import csv
from pathlib import Path
from datetime import datetime, timezone

FAILURE_PATH = Path(__file__).resolve().parents[1] / "data" / "routing_failures.csv"
FIELDS = [
    "prompt_id", "prompt", "tier", "label_source", "timestamp",
    "request_type", "model", "reason", "human_reviewed", "corrected_tier",
]

def record_routing_failure(
    *, prompt_hash: str, complexity_tier: str, request_type: str,
    model: str, reason: str, prompt: str | None = None,
):
    # A verifier failure alone does not prove that the complexity label is wrong.
    if not prompt:
        return
    FAILURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = FAILURE_PATH.exists() and FAILURE_PATH.stat().st_size > 0
    with FAILURE_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "prompt_id": prompt_hash,
            "prompt": prompt,
            "tier": complexity_tier,
            "label_source": "unreviewed_verifier_failure",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_type": request_type,
            "model": model,
            "reason": reason,
            "human_reviewed": False,
            "corrected_tier": "",
        })
