# Weekly classifier retraining

1. Review `data/routing_failures.csv`.
2. For each useful example, set `human_reviewed=true` and set `corrected_tier` to a validated tier:
   `tier1_simple`, `tier2_moderate`, or `tier3_complex`.
3. Run `python classify/classifier.py` from the project root.
4. Review held-out accuracy and per-class precision/recall before promoting the artifact.
5. Keep `complexity_classifier.previous.joblib` so rollback is possible.

A verifier failure is not automatically a complexity-label error. Unreviewed failures are deliberately excluded from training.
