# Case study: LLM Cost Autopilot

> **Headline result: [INSERT MEASURED COST REDUCTION]% lower modeled LLM spend at [INSERT VERIFIED PASS RATE]% verifier pass rate.**
>
> Do not publish this statement until the benchmark has completed with real provider pricing configured and all included requests have completed verification. The repository intentionally leaves these values blank rather than inventing results.

## Executive summary

I built a model-routing API that selects an LLM based on prompt complexity instead of sending every request to the most expensive model. The service exposes a single chat-completion endpoint, records request-level cost and latency, and uses an asynchronous reference-model verifier to identify quality regressions and feed reviewed failures back into classifier training.

## The business problem

Sending every workload to a frontier model can overpay for routine extraction, classification, and short-answer tasks. Routing everything to a cheap model creates the opposite risk: lower spend but unacceptable quality regressions. The system makes this trade-off measurable through a routed execution path, a reference-quality check, and an auditable cost baseline.

## What I built

1. **Complexity routing:** a trained classifier assigns `tier1_simple`, `tier2_moderate`, or `tier3_complex`; YAML maps each tier to a model.
2. **Provider abstraction:** a registry describes provider, model ID, quality tier, latency estimate, and token prices.
3. **API layer:** `POST /v1/completions` accepts chat messages; clients do not choose the model. The response includes the selected model, tier, and routing rationale.
4. **Async quality loop:** a separate worker compares the routed response with a high-quality reference and records pass/fail evidence.
5. **Feedback governance:** verifier failures are stored for human review; only reviewed corrected labels are eligible for classifier retraining.
6. **Cost observability:** request-level SQLite telemetry supports a GPT-4o token-cost counterfactual, routing distribution, latency, quality pass rate, and escalation analysis.

## Measured benchmark (populate from `benchmark/results.json`)

| Metric | Measured result |
|---|---:|
| Prompts sent | [600] |
| API success rate | [from benchmark] |
| Throughput | [req/s] |
| P50 / P95 latency | [ms] / [ms] |
| Actual spend | [$] |
| GPT-4o counterfactual | [$] |
| Cost reduction | [%] |
| Async verifier pass rate | [%] |
| Paired GPT-4o judge pass rate (quality proxy) | [%] |
| Cost coverage | [%] |
| Escalation / failure count | [count] |

The GPT-4o cost comparison is a token-count-based counterfactual. Document the date and pricing tier used. The paired quality script reports a judge-based proxy, not statistical equivalence. For a rigorous “quality parity” statement, define a non-inferiority margin in advance and evaluate a human-reviewed golden set with confidence intervals.

## Routing and feedback loop

The classifier extracts lightweight prompt features (length, instruction keywords, constraints, context cues, and requested output format), predicts a complexity tier, and resolves that tier through the YAML routing map. The worker verifies completed requests against a reference model. Failures are not blindly relabeled: a human reviewer supplies a corrected tier before retraining.

## Important limitation

The API response is returned before asynchronous verification completes. A later verifier failure is an audit/feedback signal and cannot replace the response already received by the client. The existing synchronous Streamlit verification path remains the path for pre-return escalation. The API fallback list is currently configuration metadata; automatic provider failover is not implemented.

## Reproducibility

Record the git commit, provider/model IDs, pricing source/date, `.env` variable names (never secret values), classifier artifact version, `routing.yaml`, benchmark command, `results.json`, `results.csv`, and `dashboard.png`. Include a paired golden-set evaluation before making a quality-parity claim.
