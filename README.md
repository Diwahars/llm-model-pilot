# LLM Cost Autopilot — Routed Completion API

> **Measured cost reduction: NOT YET BENCHMARKED.** Run the included 600-request load test against real provider credentials before publishing a savings percentage or quality-parity claim. No performance or savings figure is fabricated in this repository.

A model-routing service that accepts chat-style requests without requiring callers to select a model. A complexity classifier selects a tier, `routing/routing.yaml` maps that tier to a model, and the service returns an OpenAI-shaped completion with routing metadata. A separate worker performs reference-model verification and updates the SQLite audit record after the response has been returned.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /v1/completions| API[FastAPI]
    API --> CL[Complexity classifier]
    CL --> RC[routing.yaml]
    RC --> MR[Model registry]
    MR --> P[LLM provider adapter]
    P --> API
    API -->|completion + routing metadata| C
    API -->|enqueue verification| Q[(SQLite job queue)]
    Q --> W[Verification worker]
    W --> REF[Reference model + quality judge]
    W --> DB[(SQLite audit database)]
    API --> DB
    DB --> ST[GET /v1/stats / Streamlit dashboard]
    A[Admin] -->|PUT routing config| API
```

## API

### `POST /v1/completions`

Accepts text-only chat messages. The caller's `model` field, if supplied, is ignored; routing is server-side.

```bash
curl http://localhost:8000/v1/completions \\
  -H 'Content-Type: application/json' \\
  -d '{"messages":[{"role":"user","content":"Compare HNSW and BM25 for hybrid retrieval"}],"temperature":0.2}'
```

The response follows the familiar `chat.completion` envelope and adds a `routing` object containing `request_id`, `tier`, `model_key`, provider, reason, estimated request cost, latency, and asynchronous verification state. `stream=true` and multimodal message content are not currently supported. `max_tokens` is passed through to providers that support it.

### `GET /v1/models`

Lists configured model IDs, providers, quality tiers, estimated latency, and configured input/output price per million tokens. A `null` price means pricing is unknown—not free.

### `GET /v1/stats`

Returns actual known cost, a GPT-4o counterfactual based on logged token counts, estimated savings, cost reduction, verification pass rate, and escalation-recommendation count. Configure `GPT4O_INPUT_USD_PER_1M` and `GPT4O_OUTPUT_USD_PER_1M` to match the price basis you disclose. The comparison is an estimate: GPT-4o output token counts may differ from the routed model's output counts, and unknown provider costs cannot be included in actual spend.

### `PUT /v1/routing-config`

Requires `X-Admin-Token` matching `ADMIN_API_TOKEN`. All model keys are validated against the active registry before the YAML file is atomically replaced.

```bash
curl -X PUT http://localhost:8000/v1/routing-config \\
  -H 'Content-Type: application/json' \\
  -H 'X-Admin-Token: YOUR_ADMIN_TOKEN' \\
  -d '{"routing":{"tier1_simple":{"primary":"gpt-4o-mini","fallback":["groq-gpt-oss-20b"]},"tier2_moderate":{"primary":"groq-gpt-oss-20b","fallback":["gpt-4o-mini"]},"tier3_complex":{"primary":"gpt-4o","fallback":["groq-gpt-oss-20b"]}}}'
```

## Setup with Docker Compose

1. Copy `.env.example` to `.env` and add the API key for your routed model. Also configure a second, high-quality reference provider for the background verifier (OpenAI GPT-4o is the default preference; a configured high-tier provider can be selected as fallback). Add `ADMIN_API_TOKEN` to enable routing updates.
2. Check `routing/routing.yaml` and ensure each tier's primary model key exists in the selected registry. Static registry is the default. Set `USE_DYNAMIC_REGISTRY=true` only after configuring discovery credentials and a reference model.
3. Start API and worker:

```bash
docker compose up --build -d
docker compose logs -f api worker
```

4. Check health and model list:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

SQLite files are persisted in the `autopilot_data` Docker volume. The API and worker share the same audit database and job queue. The worker's quality checks are post-response audits: it can record failures and escalation recommendations, but it cannot alter a response already returned to the client. The API currently returns the routed primary model response immediately.

## Run the Streamlit UI / dashboard

The existing Streamlit application and dashboard remain available separately:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use the dashboard view in the application to inspect daily/weekly costs, routing distribution, quality scores, and escalations. In Docker, the shared SQLite volume is under `/app/data`; outside Docker the existing default database path remains under `observability/`.

## Load test and portfolio evidence

The benchmark runner generates diverse simple, moderate, and complex software-engineering prompts and sends 600 requests by default (within the requested 500–1,000 range):

```bash
python -m pip install httpx
python benchmark/load_test.py --url http://localhost:8000 --count 600 --concurrency 10
# Optional paired GPT-4o judge evaluation (additional paid GPT-4o calls):
python benchmark/paired_quality_eval.py --limit 600
python benchmark/build_portfolio_report.py
python benchmark/render_dashboard.py
```

Artifacts are written to `benchmark/results.json`, `benchmark/results.csv`, `benchmark/final_cost_savings_report.md`, and `benchmark/dashboard.png`; paired evaluation writes `benchmark/paired_quality.json`. The script also snapshots `/v1/stats`. Real provider calls incur API cost. Let the worker finish verification before recording quality pass rate; requests still pending verification are not part of the pass-rate denominator. The load test reports API response success and latency; it does not itself establish semantic quality parity. `paired_quality_eval.py` replays routed outputs against GPT-4o reference + judge calls and emits `benchmark/paired_quality.json`; this is a judge-based proxy, not a statistical equivalence proof. For a defensible quality-parity claim, also run a human-reviewed golden-set evaluation with a predeclared non-inferiority margin.

## Quality and feedback loop

- The worker sends the original prompt to a high-quality reference model and applies the configured request-type verifier.
- Passing checks update the request row with quality score and verification state.
- Failures are written to `data/routing_failures.csv` for human review; they are not automatically treated as correct classifier labels.
- After a reviewer sets `human_reviewed=true` and a valid `corrected_tier`, retrain with `python classify/classifier.py`.
- A post-response failure cannot retroactively replace the client-visible response. Use the existing synchronous quality-verification path in the Streamlit integration when a pre-return escalation is required.

## Operational and security notes

- Do not commit `.env`, API keys, prompt logs, SQLite files, or benchmark prompts containing sensitive customer data.
- Restrict `PUT /v1/routing-config` to trusted operators; use a high-entropy `ADMIN_API_TOKEN` and terminate TLS at a trusted ingress.
- SQLite is appropriate for this single-node portfolio deployment. For multi-replica API/worker deployments, move the queue and telemetry to a server database and a dedicated message broker.
- The supplied classifier and routing labels are the existing project's artifacts; retrain and validate them on representative workload data before production use.
- `fallback` mappings are currently configuration metadata; automatic provider failover is not yet implemented in the API request path.
