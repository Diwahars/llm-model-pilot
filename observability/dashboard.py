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
    requests["cost"] = pd.to_numeric(requests["cost"], errors="coerce")
    requests["quality_score"] = pd.to_numeric(requests["quality_score"], errors="coerce")
    # Ignore late-audit rows for spend totals; their spend is unknown and the original
    # request row already accounts for the response path.
    primary_rows = requests[requests.get("verification_status", pd.Series(index=requests.index)).ne("late_audit")]
    total_cost = primary_rows["cost"].sum(min_count=1)
    request_count = len(primary_rows)
    escalated_count = int(primary_rows["escalated"].fillna(0).sum())
    escalation_rate = 100 * escalated_count / max(request_count, 1)
    in_rate = st.number_input("GPT-4o input price (USD / 1M tokens)", min_value=0.0, value=2.5, step=0.1)
    out_rate = st.number_input("GPT-4o output price (USD / 1M tokens)", min_value=0.0, value=10.0, step=0.1)
    baseline = (
        primary_rows["input_tokens"].fillna(0).sum() * in_rate / 1_000_000
        + primary_rows["output_tokens"].fillna(0).sum() * out_rate / 1_000_000
    )
    savings = baseline - (total_cost if pd.notna(total_cost) else 0)
    reduction = savings / baseline * 100 if baseline > 0 and pd.notna(total_cost) else None
    quality_pass = primary_rows["verification_passed"].dropna()
    pass_rate = (quality_pass.astype(bool).mean() * 100) if not quality_pass.empty else None
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Actual cost", f"${total_cost:.6f}" if pd.notna(total_cost) else "Unknown")
    c2.metric("GPT-4o baseline", f"${baseline:.6f}" if baseline else "Unavailable")
    c3.metric("Savings", f"${savings:.6f}" if baseline and pd.notna(total_cost) else "Unavailable")
    c4.metric("Cost reduction", f"{reduction:.1f}%" if reduction is not None else "Unavailable")
    c5.metric("Escalation rate", f"{escalation_rate:.1f}%")
    st.caption(f"Quality pass rate: {pass_rate:.1f}%" if pass_rate is not None else "Quality pass rate: not enough completed verifications.")
    daily = primary_rows.groupby("date", as_index=False)["cost"].sum(min_count=1)
    st.subheader("Daily cost")
    st.plotly_chart(px.line(daily, x="date", y="cost", markers=True), use_container_width=True)
    weekly = primary_rows.assign(week=primary_rows["timestamp"].dt.to_period("W").astype(str)).groupby("week", as_index=False)["cost"].sum(min_count=1)
    st.subheader("Weekly cost")
    st.plotly_chart(px.bar(weekly, x="week", y="cost"), use_container_width=True)
    st.subheader("Routing distribution")
    dist = primary_rows.groupby("routed_model").size().reset_index(name="requests")
    if not dist.empty:
        st.plotly_chart(px.pie(dist, names="routed_model", values="requests"), use_container_width=True)
    st.subheader("Quality score distribution")
    quality = primary_rows.dropna(subset=["quality_score"])
    if not quality.empty:
        st.plotly_chart(px.histogram(quality, x="quality_score", nbins=10), use_container_width=True)
    st.subheader("Escalation rate over time")
    trend = primary_rows.groupby("date").agg(total=("id","count"), escalated=("escalated","sum")).reset_index()
    trend["rate_pct"] = trend["escalated"] / trend["total"] * 100
    st.plotly_chart(px.line(trend, x="date", y="rate_pct", markers=True), use_container_width=True)
    st.subheader("Recent requests")
    st.dataframe(requests, use_container_width=True, hide_index=True)
    if not escalations.empty:
        st.subheader("Escalation events")
        st.dataframe(escalations, use_container_width=True, hide_index=True)
