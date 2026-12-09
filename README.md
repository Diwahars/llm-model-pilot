# LLM Cost Autopilot — integrated project

This is an updated version of the supplied `routing_failures.zip`. Existing provider adapters and feature extraction are retained.

## Run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Configure provider credentials in `.env` (do not commit it). GPT-4o reference verification uses `openai-gpt-4o` in the static registry. With a dynamic registry, ensure that key exists or update `quality/quality_config.py` to a trusted reference model key present in that registry.

## Folder map

- `model_registry.py`: provider discovery and `send_request`.
- `vendors/`: provider-specific discovery/filter helpers.
- `routing/`: feature extraction, classifier routing, and YAML generation.
- `classify/`: baseline labels, classifier artifact, and training script.
- `quality/`: request-type thresholds and verifier.
- `integration/`: Streamlit integration.
- `observability/`: SQLite audit trail, escalation log, dashboard, feedback capture.
- `data/`: routing-failure feedback CSV.

## Quality behavior

- Extraction: requires explicit JSON keys; all required fields must be present.
- Classification: exact normalized output match against the reference response.
- Summarization/general: reference-model judge score must meet the configured threshold.
- Failed verification: returns the reference response already generated during verification; no duplicate reference call.
- Verification timeout: returns the primary answer and continues a background audit. A late audit cannot replace an answer already shown.

## Feedback safety

Verifier failures are stored as unreviewed examples and are excluded from training. Review `data/routing_failures.csv`, set `human_reviewed=true` and `corrected_tier` to a validated tier, then run:

```bash
python classify/classifier.py
```

The previous classifier is retained as `classify/complexity_classifier.previous.joblib`.

## Cost reporting caveats

Unknown provider pricing is not zero. Configure accurate per-token prices before treating cost reduction as a measured result. Actual spend includes primary and verifier/reference model costs when known. The GPT-4o baseline uses primary request token counts and configurable GPT-4o rates. Estimated token counts should be disclosed.

## Operational notes

- SQLite database: `observability/llm_observability.db`.
- Existing database schema is migrated when `init_db()` runs.
- `routing/routing.yaml` is generated at runtime from the active registry.
- Dynamic model IDs are provider-prefixed to prevent collisions.
- Do not commit `.env`, database files, or sensitive prompt content.
