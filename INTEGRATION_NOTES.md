# Integration notes

## 1. Install additions

```bash
pip install -r requirements_additions.txt
```

Keep your existing `model_registry.py`, `complexity_router.py`, and
`labeled_prompts.csv` in this directory.

## 2. Add imports to your Streamlit app

```python
from streamlit_integration import run_verified_request
from dashboard import render_dashboard
from observability import init_db

init_db()
```

## 3. Add request-type controls before the Run button

```python
request_type = st.selectbox(
    "Request type",
    ["general", "extraction", "summarization", "classification"],
)
required_fields_text = ""
if request_type == "extraction":
    required_fields_text = st.text_input(
        "Required extraction fields (comma-separated)",
        placeholder="name, date, amount",
    )
required_fields = [
    item.strip() for item in required_fields_text.split(",") if item.strip()
]
verify_budget = st.slider(
    "Verification latency budget (seconds)",
    min_value=1, max_value=30, value=8,
)
```

## 4. Replace each direct send_request call

For a selected model `name` and your existing tier value:

```python
response, verification = run_verified_request(
    prompt=prompt,
    primary_key=name,
    registry=MODEL_REGISTRY,
    complexity_tier=selected_tier,
    request_type=request_type,
    required_fields=required_fields,
    system_prompt=system_prompt,
    temperature=temperature,
    verify_budget_seconds=verify_budget,
)
```

Display `response.output_text` as before. Also show:

```python
st.write("Verification:", verification["status"])
st.write("Quality score:", verification.get("score"))
st.write("Escalated:", verification.get("escalated"))
st.caption(verification.get("reason", ""))
```

The wrapper verifies each selected model independently against the highest-tier
model in the current registry. For an actual cost/quality-aware router, pass the
primary key selected by your complexity router rather than manually selected
models.

## 5. Add dashboard page/tab

```python
with st.sidebar:
    show_dashboard = st.checkbox("Show observability dashboard")

if show_dashboard:
    render_dashboard()
```

## Important behavior

- Verification runs concurrently with the user request. The app waits only up
  to the configured verification budget.
- If verification finishes in time and fails, it calls the reference model again
  and returns the escalated response.
- If verification exceeds the budget, the primary answer is returned; the
  background verifier records its eventual result. It cannot replace a response
  already displayed in the browser.
- The verifier reference model is selected from `quality_tier` and configured
  latency. A real deployment should explicitly configure a trusted reference
  model (e.g. a chosen GPT-4o model) rather than assume all provider models with
  `quality_tier="high"` are equivalent.
- For extraction, provide required fields for deterministic coverage checks.
- For classification, the cheap output must be a normalized label (not a
  paragraph) for exact agreement to be meaningful.
- Summarization/general requests use an LLM judge scoring 1–5.
- Prompt hashes are logged by default, not raw prompt text.
- Routing failures are appended to `routing_failures.csv` with a suggested
  next-higher complexity tier. This is a pseudo-label derived from escalation,
  not verified ground truth; review these examples before retraining.
- Cost baseline requires input/output token counts to be stored. The starter
  dashboard intentionally does not invent a GPT-4o comparison if those counts
  are unavailable.
