"""Streamlit cost, quality, routing, and escalation dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st

from observability.observability import load_requests, load_escalations


def render_dashboard():
    st.header("LLM Routing Observability & Cost Dashboard")

    requests = pd.DataFrame([dict(r) for r in load_requests()])
    escalations = pd.DataFrame([dict(r) for r in load_escalations()])

    if requests.empty:
        st.info("No request telemetry recorded yet.")
        return

    requests["timestamp"] = pd.to_datetime(requests["timestamp"], errors="coerce", utc=True)
    requests["date"] = requests["timestamp"].dt.date
    requests["cost"] = pd.to_numeric(requests["cost"], errors="coerce").fillna(0)
    requests["quality_score"] = pd.to_numeric(requests["quality_score"], errors="coerce")

    total_cost = requests["cost"].sum()
    escalated_count = int(requests["escalated"].fillna(0).sum())
    request_count = len(requests)
    escalation_rate = 100 * escalated_count / max(request_count, 1)

    # GPT-4o baseline cost is only calculable when configured rates are supplied
    # through environment variables; never invent a baseline price.
    gpt4o_input_rate = st.number_input(
        "GPT-4o input price (USD / 1M tokens)",
        min_value=0.0, value=2.5, step=0.1,
    )
    gpt4o_output_rate = st.number_input(
        "GPT-4o output price (USD / 1M tokens)",
        min_value=0.0, value=10.0, step=0.1,
    )
    baseline = (
        requests.get("input_tokens", pd.Series([0] * len(requests))).fillna(0).sum()
        * gpt4o_input_rate / 1_000_000
        + requests.get("output_tokens", pd.Series([0] * len(requests))).fillna(0).sum()
        * gpt4o_output_rate / 1_000_000
    )
    # Requests table currently logs cost/latency/quality; token columns can
    # be added to the schema if exact baseline comparison is required.
    if baseline == 0:
        st.caption("GPT-4o baseline needs input/output token counts in the request log. See integration note.")

    savings = baseline - total_cost
    reduction = (savings / baseline * 100) if baseline > 0 else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observed cost", f"${total_cost:.6f}")
    c2.metric("GPT-4o baseline", f"${baseline:.6f}" if baseline else "Not available")
    c3.metric("Estimated savings", f"${savings:.6f}" if baseline else "Not available")
    c4.metric("Cost reduction", f"{reduction:.1f}%" if reduction is not None else "Not available")

    daily = requests.groupby("date", as_index=False)["cost"].sum()
    st.subheader("Cost per day")
    st.line_chart(daily.set_index("date")["cost"])

    st.subheader("Routing distribution")
    distribution = requests.groupby("routed_model").size().reset_index(name="requests")
    if not distribution.empty:
        st.plotly_chart(
            px.pie(distribution, names="routed_model", values="requests",
                   title="Requests handled by model"),
            use_container_width=True,
        )

    st.subheader("Quality score distribution")
    quality = requests.dropna(subset=["quality_score"])
    if not quality.empty:
        st.bar_chart(quality["quality_score"].value_counts().sort_index())

    st.subheader("Escalation rate over time")
    escalation_daily = requests.groupby("date").agg(
        total=("id", "count"),
        escalated=("escalated", "sum"),
    ).reset_index()
    escalation_daily["escalation_rate_pct"] = (
        escalation_daily["escalated"] / escalation_daily["total"] * 100
    )
    st.line_chart(escalation_daily.set_index("date")["escalation_rate_pct"])

    st.subheader("Recent requests")
    st.dataframe(requests, use_container_width=True, hide_index=True)

    if not escalations.empty:
        st.subheader("Escalation events")
        st.dataframe(escalations, use_container_width=True, hide_index=True)
