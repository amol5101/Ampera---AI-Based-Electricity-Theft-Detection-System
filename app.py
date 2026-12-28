import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from src.config import COMPARISON_PATH, DEMO_SAMPLE_PATH, TARGET_COL
from src.predict import load_model_bundle, predict_dataframe

st.set_page_config(
    page_title="Ampera — AI-Based Electricity Theft Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = (
    "<style>"
    ".block-container {padding-top: 1.6rem; padding-bottom: 2rem;}"
    "#MainMenu, footer, [data-testid='stDeployButton'] {visibility: hidden;}"
    "[data-testid='stMetricValue'] {font-size: 1.55rem; font-weight: 600; color: #0F172A;}"
    "[data-testid='stMetricLabel'] {font-size: 0.82rem; color: #475569;}"
    ".tier-badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;}"
    ".tier-high {background: #FEE2E2; color: #991B1B;}"
    ".tier-med {background: #FEF3C7; color: #92400E;}"
    ".tier-low {background: #E0F2FE; color: #075985;}"
    "</style>"
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_bundle():
    return load_model_bundle()


def parse_axis(cols: list[str]):
    dt = pd.to_datetime(pd.Series(cols), format="mixed", errors="coerce")
    return dt if dt.notna().mean() >= 0.8 else cols


try:
    bundle = get_bundle()
except Exception as exc:
    st.error(f"Could not load trained model: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Screening Controls")
    thr = st.slider("Risk Threshold", 0.05, 0.95, round(float(bundle["threshold"]), 2), 0.01)

    st.divider()
    st.caption("DATA SOURCE")
    uploaded = st.file_uploader("Upload smart-meter CSV", type=["csv"], label_visibility="collapsed")
    use_demo = DEMO_SAMPLE_PATH.exists() and st.checkbox(
        "Load held-out SGCC sample (300 meters)", value=(uploaded is None)
    )

    st.divider()
    st.caption("ACTIVE MODEL")
    st.write(f"**{bundle['model_name']}**")
    st.caption(f"{bundle.get('dataset_file', 'SGCC')} | {bundle.get('training_date_range', 'N/A')}")
    m = bundle.get("metrics", {})
    if m:
        st.caption(f"PR-AUC: **{m.get('test_pr_auc', 0):.3f}** | ROC-AUC: **{m.get('test_roc_auc', 0):.3f}**")
        st.caption(f"Test F1: **{m.get('test_f1', 0):.3f}** | Top-5% Lift: **{m.get('top_5pct_lift', 0):.1f}x**")
    if COMPARISON_PATH.exists():
        with st.expander("Model benchmark"):
            st.dataframe(pd.read_csv(COMPARISON_PATH), width="stretch", hide_index=True)

st.title("Ampera")
st.markdown(
    "<p style='font-size:1.15rem; font-weight:500; color:#334155; margin-top:-0.85rem; margin-bottom:0.35rem;'>"
    "AI-Based Electricity Theft Detection</p>",
    unsafe_allow_html=True,
)
st.caption(
    "Statistical anomaly triage on daily smart-meter histories. "
    "Flags prioritise field inspection and do not constitute legal proof of theft."
)

try:
    if uploaded is not None:
        input_df, source_name = pd.read_csv(uploaded, low_memory=False), uploaded.name
    elif use_demo:
        input_df, source_name = pd.read_csv(DEMO_SAMPLE_PATH, low_memory=False), DEMO_SAMPLE_PATH.name
    else:
        st.warning("Upload a CSV file or enable the held-out sample in the sidebar to begin.")
        st.stop()
except pd.errors.EmptyDataError:
    st.error("The uploaded CSV file is empty.")
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
    st.error(f"Could not read CSV file: {exc}")
    st.stop()

if input_df.empty:
    st.warning("The CSV contains header columns but zero customer rows.")
    st.stop()

try:
    with st.spinner(f"Scoring {len(input_df):,} meters from {source_name}..."):
        results, cleaned, reading_cols = predict_dataframe(input_df, bundle, threshold_override=thr)
except (ValueError, KeyError) as exc:
    st.error(f"Invalid meter data format: {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error during scoring: {exc}")
    st.stop()

flagged = results[results["predicted_flag"] == 1]
high_cnt = int((results["risk_tier"] == "High").sum())

k1, k2, k3, k4 = st.columns(4)
with k1:
    with st.container(border=True):
        st.metric("Meters Analysed", f"{len(results):,}")
with k2:
    with st.container(border=True):
        st.metric("Flagged for Inspection", f"{len(flagged):,}")
with k3:
    with st.container(border=True):
        st.metric("High-Risk Priority", f"{high_cnt:,}")
with k4:
    with st.container(border=True):
        st.metric("Flagged Rate", f"{len(flagged) / len(results) * 100:.1f}%")

if TARGET_COL in input_df.columns:
    y_raw = pd.to_numeric(input_df.loc[results["row_index"], TARGET_COL], errors="coerce")
    if not y_raw.isna().any() and set(y_raw.unique()).issubset({0, 1}):
        with st.expander("Ground-Truth Evaluation (FLAG column detected — excluded from model input)"):
            yt = y_raw.astype(int).to_numpy()
            yp = results["predicted_flag"].to_numpy()
            ys = results["risk_score"].to_numpy()
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Precision", f"{precision_score(yt, yp, zero_division=0):.3f}")
            g2.metric("Recall", f"{recall_score(yt, yp, zero_division=0):.3f}")
            g3.metric("F1-Score", f"{f1_score(yt, yp, zero_division=0):.3f}")
            if len(np.unique(yt)) == 2:
                g4.metric("PR-AUC", f"{average_precision_score(yt, ys):.3f}")
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            st.dataframe(
                pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]),
                width="content",
            )

tab_overview, tab_inspector, tab_queue = st.tabs(["Fleet Overview", "Meter Inspector", "Review Queue"])

with tab_overview:
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            fig = px.histogram(
                results, x="risk_score", color="review_status", nbins=28,
                title="Risk Score Distribution",
                labels={"risk_score": "Risk Score", "review_status": "Status"},
                color_discrete_map={"Review recommended": "#C2410C", "Not flagged": "#334155"},
            )
            fig.add_vline(x=thr, line_dash="dash", line_color="#0F172A", annotation_text=f"Cutoff {thr:.2f}")
            fig.update_layout(
                template="plotly_white", margin=dict(l=10, r=10, t=42, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
                yaxis_title="Meters",
            )
            st.plotly_chart(fig, width="stretch")

    with right:
        with st.container(border=True):
            means = cleaned.mean(axis=0)
            x_vals = parse_axis(list(means.index))
            y_vals = means.to_numpy(dtype=float)
            if len(y_vals) > 150:
                step = max(1, len(y_vals) // 150)
                y_vals = pd.Series(y_vals).rolling(step, min_periods=1).mean().to_numpy()[::step]
                x_vals = x_vals.iloc[::step] if isinstance(x_vals, pd.Series) else x_vals[::step]
            f_fig = go.Figure()
            f_fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="lines", line=dict(color="#1E3A5F", width=2), name="Fleet Mean"))
            f_fig.update_layout(
                template="plotly_white", title="Fleet Average Daily Consumption",
                yaxis_title="Mean kWh", xaxis_title=None, hovermode="x unified",
                margin=dict(l=10, r=10, t=42, b=10),
            )
            st.plotly_chart(f_fig, width="stretch")

with tab_inspector:
    top_l, top_r = st.columns([2, 3])
    meter_id = top_l.selectbox("Select meter (ranked highest risk first)", results["consumer_id"].tolist())
    sel = results[results["consumer_id"] == meter_id].iloc[0]

    tier_cls = {"High": "tier-high", "Medium": "tier-med"}.get(sel["risk_tier"], "tier-low")
    top_r.markdown(
        f"<div style='padding-top:1.7rem'>"
        f"<span class='tier-badge {tier_cls}'>{sel['risk_tier']} Risk ({sel['risk_score']:.3f})</span>"
        f"&nbsp;&nbsp;<strong>Signals:</strong> {sel['key_indicators']}</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean Daily kWh", f"{sel['mean_kwh']:.2f}")
    m2.metric("Median Daily kWh", f"{sel['median_kwh']:.2f}")
    m3.metric("Zero-Usage Days", f"{sel['zero_day_pct']:.1f}%")
    m4.metric("Second-Half Shift", f"{sel['half_change_pct']:+.1f}%")

    cust = cleaned.loc[sel["row_index"]].to_numpy(dtype=float)
    med = cleaned.median(axis=0).to_numpy(dtype=float)
    x_plot = parse_axis(reading_cols)
    if len(reading_cols) > 200:
        w = max(1, len(reading_cols) // 180)
        cust = pd.Series(cust).rolling(w, min_periods=1).mean().to_numpy()[::w]
        med = pd.Series(med).rolling(w, min_periods=1).mean().to_numpy()[::w]
        x_plot = x_plot.iloc[::w] if isinstance(x_plot, pd.Series) else x_plot[::w]

    with st.container(border=True):
        cfig = go.Figure()
        cfig.add_trace(go.Scatter(x=x_plot, y=cust, name=f"Meter {meter_id}", line=dict(color="#C2410C", width=2.2)))
        cfig.add_trace(go.Scatter(x=x_plot, y=med, name="Fleet Median", line=dict(color="#64748B", width=1.8, dash="dot")))
        cfig.update_layout(
            template="plotly_white", title=f"Consumption Profile: {meter_id} vs. Fleet Median",
            yaxis_title="kWh", xaxis_title=None, hovermode="x unified",
            margin=dict(l=10, r=10, t=42, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(cfig, width="stretch")

with tab_queue:
    s1, s2 = st.columns([2, 1])
    q = s1.text_input("Filter by Meter ID", placeholder="Type part of a consumer ID...")
    mode = s2.radio("Queue Filter", ["Flagged only", "All meters"], horizontal=True)
    view = flagged if mode == "Flagged only" else results
    if q.strip():
        view = view[view["consumer_id"].str.contains(q.strip(), case=False, na=False)]

    show_cols = [c for c in view.columns if c not in {"row_index", "predicted_flag"}]
    if view.empty:
        st.info("No meters match the current filter and threshold.")
    else:
        st.dataframe(
            view[show_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "consumer_id": st.column_config.TextColumn("Meter ID"),
                "risk_score": st.column_config.ProgressColumn("Risk Score", format="%.3f", min_value=0.0, max_value=1.0),
                "risk_tier": st.column_config.TextColumn("Priority"),
                "review_status": st.column_config.TextColumn("Status"),
                "key_indicators": st.column_config.TextColumn("Key Signals", width="large"),
                "mean_kwh": st.column_config.NumberColumn("Mean kWh", format="%.2f"),
                "median_kwh": st.column_config.NumberColumn("Median kWh", format="%.2f"),
                "zero_day_pct": st.column_config.NumberColumn("Zero Days (%)", format="%.1f%%"),
                "half_change_pct": st.column_config.NumberColumn("2nd-Half Shift (%)", format="%+.1f%%"),
            },
        )

    e1, e2 = st.columns(2)
    e1.download_button(
        "Export Flagged Queue (CSV)",
        flagged[show_cols].to_csv(index=False).encode("utf-8"),
        "flagged_meters.csv", "text/csv", disabled=flagged.empty,
    )
    e2.download_button(
        "Export All Predictions (CSV)",
        results[show_cols].to_csv(index=False).encode("utf-8"),
        "all_predictions.csv", "text/csv",
    )
