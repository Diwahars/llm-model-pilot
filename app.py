import os
import yaml
import streamlit as st
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from model_registry import (
    MODEL_REGISTRY as IMPORTED_MODEL_REGISTRY,
    send_request,
    USE_DYNAMIC_REGISTRY,
    build_dynamic_registry,
    STATIC_MODEL_REGISTRY,
)
from routing.generate_routing import generate_routing_yaml
from routing.router import route_prompt
from integration.streamlit_integration import run_verified_request
from observability.dashboard import render_dashboard
from observability.observability import init_db, log_request


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Multi-Model LLM Playground",
    page_icon="🤖",
    layout="wide",
)

init_db()

st.title("🤖 Multi-Model LLM Playground")
st.write(
    "Compare LLM providers, route requests by complexity, "
    "verify answer quality, and monitor cost."
)


# ---------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------
def refresh_dynamic_registry():
    """Discover provider models and regenerate routing in this process."""
    registry = build_dynamic_registry()
    st.session_state["dynamic_registry"] = registry

    if registry:
        generated = generate_routing_yaml(
            model_registry=registry,
            output_file="routing/routing.yaml",
        )
        st.session_state["routing_generated"] = True
        st.session_state["generated_routing"] = generated
    else:
        st.session_state["routing_generated"] = False
        st.session_state.pop("generated_routing", None)

    return registry


def load_generated_routing():
    """Read the routing snapshot generated from the current registry."""
    path = Path("routing/routing.yaml")
    if not path.exists():
        return {}

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return data.get("routing", {})
    except (OSError, yaml.YAMLError) as exc:
        st.warning(f"Could not read routing.yaml: {exc}")
        return {}


def resolve_auto_route(prompt_text, registry):
    """
    Use classifier for tier prediction, then resolve the model key against
    the currently active registry and its freshly generated routing YAML.
    """
    prediction = route_prompt(prompt_text, model_registry=registry)
    tier = prediction.get("tier")

    routing = load_generated_routing()
    if tier in routing:
        route = routing[tier]
        candidates = [route.get("primary")] + route.get("fallback", [])
        for key in candidates:
            if key and key in registry:
                return tier, key, registry[key]

        raise ValueError(
            f"Routing tier '{tier}' has no models present in the active registry."
        )

    # Static or legacy fallback: route_prompt may already return a usable key.
    key = prediction.get("model_key")
    if key in registry:
        return tier or "unknown", key, registry[key]

    raise ValueError(
        "No usable route found. Generate routing.yaml for the active registry "
        "or update router.py to return a valid model key."
    )


# ---------------------------------------------------------
# Sidebar: registry mode
# ---------------------------------------------------------
st.sidebar.header("Registry Mode")

use_dynamic = st.sidebar.toggle(
    "Use Dynamic Registry",
    value=USE_DYNAMIC_REGISTRY,
    help=(
        "Discover models from configured provider APIs. "
        "The routing YAML is generated from this runtime registry."
    ),
)

if use_dynamic:
    if "dynamic_registry" not in st.session_state:
        with st.sidebar.spinner("Discovering models and generating routes..."):
            try:
                refresh_dynamic_registry()
            except Exception as exc:
                st.session_state["dynamic_registry"] = {}
                st.session_state["routing_generated"] = False
                st.error(f"Dynamic registry initialization failed: {exc}")

    MODEL_REGISTRY = st.session_state.get("dynamic_registry", {})

    st.info("🔄 Using dynamic model registry")
    if MODEL_REGISTRY and st.session_state.get("routing_generated"):
        st.success(f"Discovered {len(MODEL_REGISTRY)} models; routing.yaml generated.")
    elif not MODEL_REGISTRY:
        st.warning(
            "No models discovered. Check API keys, provider availability, "
            "and model-list permissions."
        )

    if st.sidebar.button("🔄 Refresh Models and Routing"):
        with st.sidebar.spinner("Refreshing provider models and routing..."):
            try:
                refresh_dynamic_registry()
                st.rerun()
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")
else:
    MODEL_REGISTRY = STATIC_MODEL_REGISTRY
    if MODEL_REGISTRY:
        generate_routing_yaml(
            model_registry=MODEL_REGISTRY,
            output_file="routing/routing.yaml",
        )
    st.info("📋 Using static model registry")


if not MODEL_REGISTRY:
    st.error("The active model registry is empty. Configure at least one provider.")
    st.stop()


# ---------------------------------------------------------
# Sidebar: routing and verification modes
# ---------------------------------------------------------
st.sidebar.header("Execution Mode")

use_routing = st.sidebar.toggle(
    "Use Auto-Routing",
    value=False,
    help=(
        "Predict complexity and select the primary model from routing.yaml. "
        "Turn off to compare manually selected models."
    ),
)

enable_verification = st.sidebar.toggle(
    "Enable Quality Verification",
    value=True,
    help=(
        "Compare the primary response against a different higher-tier model. "
        "A failed verification can trigger escalation."
    ),
)

verify_budget = st.sidebar.slider(
    "Verification / escalation latency budget (seconds)",
    min_value=1,
    max_value=60,
    value=8,
    disabled=not enable_verification,
)

request_type = st.sidebar.selectbox(
    "Request type",
    ["general", "extraction", "summarization", "classification"],
    help="Select the quality-check strategy for this request.",
)

required_fields = []
if request_type == "extraction":
    required_fields_text = st.sidebar.text_input(
        "Required extraction fields",
        placeholder="name, date, amount",
        help="Comma-separated JSON keys required in the extraction result.",
    )
    required_fields = [
        item.strip()
        for item in required_fields_text.split(",")
        if item.strip()
    ]


# ---------------------------------------------------------
# Sidebar: manual model selection
# ---------------------------------------------------------
selected_models = []

if not use_routing:
    st.sidebar.header("Model Selection")

    model_names = list(MODEL_REGISTRY.keys())

    if use_dynamic:
        providers = sorted({
            config.provider_name for config in MODEL_REGISTRY.values()
        })
        selected_providers = st.sidebar.multiselect(
            "Filter by provider",
            options=providers,
            default=providers[:3],
        )

        model_names = [
            name for name, config in MODEL_REGISTRY.items()
            if config.provider_name in selected_providers
        ]

        search_query = st.sidebar.text_input(
            "🔍 Search models",
            placeholder="Type to filter models...",
        )
        if search_query:
            search_lower = search_query.lower()
            model_names = [
                name for name in model_names
                if search_lower in name.lower()
                or search_lower in MODEL_REGISTRY[name].model_id.lower()
            ]

        st.sidebar.caption(f"Showing {len(model_names)} models")

    preferred_defaults = [
        "gpt-4o-mini",
        "groq-gpt-oss-20b",
        "gemini-3.8-flash",
        "ollama-local",
        "mistral-medium-latest",
    ]
    default_models = [name for name in preferred_defaults if name in model_names]

    if use_dynamic and not default_models:
        seen = set()
        for name in model_names:
            provider = MODEL_REGISTRY[name].provider_name
            if provider not in seen:
                default_models.append(name)
                seen.add(provider)
            if len(default_models) == 5:
                break

    selected_models = st.sidebar.multiselect(
        "Select models to run",
        options=model_names,
        default=default_models,
    )


# ---------------------------------------------------------
# Global model settings
# ---------------------------------------------------------
with st.sidebar.expander("Global model settings", expanded=False):
    system_prompt = st.text_area(
        "System prompt",
        placeholder="Optional instructions applied to every model...",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
    )


# ---------------------------------------------------------
# Prompt
# ---------------------------------------------------------
prompt = st.text_area(
    "Enter your prompt",
    placeholder="Explain RAG and Qdrant in simple terms...",
    height=150,
)

can_run = bool(prompt.strip()) and (
    bool(MODEL_REGISTRY) if use_routing else bool(selected_models)
)

run_button = st.button(
    "🚀 Auto-Route, Verify & Run" if use_routing
    else "🚀 Run Selected Models",
    type="primary",
    disabled=not can_run,
)


# ---------------------------------------------------------
# Request execution helpers
# ---------------------------------------------------------
def execute_one(
    model_key,
    tier,
    registry,
    prompt_text,
):
    config = registry[model_key]

    if enable_verification:
        return run_verified_request(
            prompt=prompt_text,
            primary_key=model_key,
            registry=registry,
            complexity_tier=tier,
            request_type=request_type,
            required_fields=required_fields,
            system_prompt=system_prompt,
            temperature=temperature,
            verify_budget_seconds=float(verify_budget),
        )

    result = send_request(
        prompt_text,
        config,
        system_prompt=system_prompt,
        temperature=temperature,
    )
    import hashlib
    log_request(
        prompt_hash=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        complexity_tier=tier, routed_model=model_key, final_model=model_key,
        request_type=request_type, cost=result.cost,
        input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        latency_ms=result.latency_ms, quality_score=None, escalated=False,
        verification_passed=None,
        verification_reason="Quality verification disabled.",
        verification_status="not_run",
    )
    return result, {
        "status": "not_run", "score": None,
        "reason": "Quality verification disabled.", "escalated": False,
    }


def display_result(model_key, result, verification, config, tier):
    st.subheader("Model Response")

    with st.expander(f"📦 {model_key}", expanded=True):
        st.markdown(result.output_text)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Input tokens", result.input_tokens)
        c2.metric("Output tokens", result.output_tokens)
        c3.metric("Latency", f"{result.latency_ms:.0f} ms")
        c4.metric(
            "Cost",
            f"${result.cost:.8f}" if result.cost is not None else "Unknown",
        )

        st.caption(f"Model ID: {result.model_id}")
        st.caption(f"Provider: {config.provider_name}")
        st.caption(f"Complexity tier: {tier}")

        if result.usage_estimated:
            st.warning("Token usage includes estimates.")

        st.write("**Quality verification**")
        st.write(f"Status: `{verification.get('status', 'unknown')}`")
        score = verification.get("score")
        st.write(f"Quality score: {score if score is not None else 'Pending / unavailable'}")
        st.write(f"Escalated: {'Yes' if verification.get('escalated') else 'No'}")
        if verification.get("reason"):
            st.caption(verification["reason"])

        if verification.get("cost_delta") is not None:
            st.caption(
                f"Escalation cost delta: ${verification['cost_delta']:.8f}"
            )


# ---------------------------------------------------------
# Run
# ---------------------------------------------------------
if run_button:
    if use_routing:
        try:
            tier, model_key, model_config = resolve_auto_route(
                prompt, MODEL_REGISTRY
            )

            st.success(
                f"🎯 Predicted **{tier}** → selected **{model_key}**"
            )

            with st.spinner("Running request and quality verification..."):
                result, verification = execute_one(
                    model_key,
                    tier,
                    MODEL_REGISTRY,
                    prompt,
                )

            display_result(
                model_key,
                result,
                verification,
                model_config if not verification.get("escalated")
                else MODEL_REGISTRY.get(
                    verification.get("escalated_model"),
                    model_config,
                ),
                tier,
            )

        except FileNotFoundError:
            st.error(
                "Complexity classifier not found. Train it before enabling auto-routing."
            )
        except (KeyError, ValueError) as exc:
            st.error(f"Routing configuration error: {exc}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

    else:
        # Determine the predicted tier for audit metadata, but preserve
        # manual model selection for actual execution.
        try:
            tier = route_prompt(prompt).get("tier", "manual")
        except Exception:
            tier = "manual"

        results = {}
        progress = st.progress(0)
        status = st.empty()
        def run_one(name):
            return execute_one(name, tier, MODEL_REGISTRY, prompt)

        with ThreadPoolExecutor(
            max_workers=max(1, min(len(selected_models), 5))
        ) as executor:
            futures = {
                executor.submit(run_one, name): name
                for name in selected_models
            }

            for index, future in enumerate(as_completed(futures), start=1):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as exc:
                    results[name] = exc

                progress.progress(index / len(selected_models))
                status.write(
                    f"Completed {index}/{len(selected_models)} models"
                )

        progress.empty()
        status.empty()

        successful = {
            name: value
            for name, value in results.items()
            if not isinstance(value, Exception)
        }

        if successful:
            total_tokens = sum(
                response.tokens_used
                for response, _ in successful.values()
            )
            known_costs = [
                response.cost
                for response, _ in successful.values()
                if response.cost is not None
            ]

            c1, c2, c3 = st.columns(3)
            c1.metric("Successful models", len(successful))
            c2.metric("Total tokens", f"{total_tokens:,}")
            c3.metric(
                "Known total cost",
                f"${sum(known_costs):.8f}",
            )

        st.subheader("Model Responses")
        for name in selected_models:
            value = results.get(name)
            with st.expander(f"📦 {name}", expanded=True):
                if isinstance(value, Exception):
                    st.error(f"Request failed: {value}")
                    continue

                result, verification = value
                config = MODEL_REGISTRY[name]
                st.markdown(result.output_text)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Input tokens", result.input_tokens)
                c2.metric("Output tokens", result.output_tokens)
                c3.metric("Latency", f"{result.latency_ms:.0f} ms")
                c4.metric(
                    "Cost",
                    f"${result.cost:.8f}"
                    if result.cost is not None else "Unknown",
                )

                st.write(
                    f"Verification: **{verification.get('status', 'unknown')}**"
                )
                score = verification.get("score")
                st.write(
                    f"Quality score: {score if score is not None else 'Pending / unavailable'}"
                )
                st.write(
                    f"Escalated: {'Yes' if verification.get('escalated') else 'No'}"
                )
                st.caption(
                    f"Model ID: {result.model_id} | Provider: {config.provider_name}"
                )
                if result.usage_estimated:
                    st.warning("Token usage includes estimates.")

        if successful:
            st.subheader("Comparison Table")
            rows = []
            for name, (result, verification) in successful.items():
                row = {
                    "Registry key": name,
                    "Provider": MODEL_REGISTRY[name].provider_name,
                    "Model ID": result.model_id,
                    "Input tokens": result.input_tokens,
                    "Output tokens": result.output_tokens,
                    "Total tokens": result.tokens_used,
                    "Latency (ms)": round(result.latency_ms, 2),
                    "Cost (USD)": result.cost,
                    "Quality score": verification.get("score"),
                    "Verification": verification.get("status"),
                    "Escalated": verification.get("escalated"),
                    "Estimated usage": result.usage_estimated,
                }
                rows.append(row)
            st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# Observability dashboard
# ---------------------------------------------------------
st.divider()
with st.expander("📊 Cost, Quality & Routing Dashboard", expanded=False):
    render_dashboard()
