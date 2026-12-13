from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import load_reference_data

st.set_page_config(page_title="Behavioral Analytics", page_icon="📊", layout="wide")
st.title("📊 Behavioral Analytics & Model Importance")
st.write("Explore monthly seasonality, visitor types, traffic channels, browsing duration, and top predictive features.")

try:
    ref = load_reference_data()
except Exception as exc:
    st.error(f"Error loading analytics data: {exc}")
    st.stop()

cleaned_df = ref["cleaned_df"]
eng_df = ref["eng_df"]
perm_df = ref["perm_df"]
metrics_df = ref["metrics_df"]

month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_conv = (
    cleaned_df.groupby("Month")["Revenue"]
    .agg(sessions="count", conversion_pct=lambda s: s.mean() * 100)
    .reindex([m for m in month_order if m in cleaned_df["Month"].unique()])
    .reset_index()
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Monthly Conversion Rate (%)")
    fig_m = px.line(
        monthly_conv,
        x="Month",
        y="conversion_pct",
        markers=True,
        labels={"conversion_pct": "Conversion Rate (%)"},
    )
    st.plotly_chart(fig_m, use_container_width=True)

with col2:
    st.subheader("Conversion Rate (%) by Visitor Type")
    vis_conv = (
        cleaned_df.groupby("VisitorType")["Revenue"]
        .agg(sessions="count", conversion_pct=lambda s: s.mean() * 100)
        .reset_index()
    )
    fig_v = px.bar(
        vis_conv,
        x="VisitorType",
        y="conversion_pct",
        color="VisitorType",
        text="conversion_pct",
        labels={"conversion_pct": "Conversion Rate (%)"},
    )
    fig_v.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_v.update_layout(showlegend=False)
    st.plotly_chart(fig_v, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.subheader("Top 8 Traffic Types by Conversion Rate (%)")
    top_t = cleaned_df["TrafficType"].value_counts().head(8).index
    t_conv = (
        cleaned_df[cleaned_df["TrafficType"].isin(top_t)]
        .groupby("TrafficType")["Revenue"]
        .mean()
        .mul(100)
        .reset_index(name="conversion_pct")
        .sort_values("conversion_pct", ascending=False)
    )
    t_conv["TrafficType"] = t_conv["TrafficType"].astype(str)
    fig_t = px.bar(t_conv, x="TrafficType", y="conversion_pct", color_discrete_sequence=["#2A9D8F"])
    st.plotly_chart(fig_t, use_container_width=True)

with col4:
    st.subheader("Top Permutation Feature Importances (PR-AUC Drop)")
    if not perm_df.empty:
        fig_p = px.bar(
            perm_df.head(10).sort_values("importance_mean", ascending=True),
            x="importance_mean",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#1D3557"],
            labels={"importance_mean": "Mean PR-AUC Drop"},
        )
        st.plotly_chart(fig_p, use_container_width=True)
    else:
        st.info("Run `python src/evaluation.py` to generate permutation importance scores.")

if not metrics_df.empty:
    st.subheader("Supervised Model Comparison (Held-Out Test Set)")
    show_cols = [
        c
        for c in [
            "model",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
        ]
        if c in metrics_df.columns
    ]
    st.dataframe(metrics_df[show_cols], use_container_width=True, hide_index=True)