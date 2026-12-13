from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import load_reference_data, load_trained_artifacts

st.set_page_config(
    page_title="E-Commerce Purchase Prediction & Behavior Mining",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {font-size: 2rem; font-weight: 700; color: #1D3557; margin-bottom: 0.25rem;}
    .sub-header {font-size: 1rem; color: #457B9D; margin-bottom: 1.25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">E-Commerce Purchase Prediction & Behavior Mining</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">End-to-End Session Analytics, Supervised Conversion Modeling & K-Means Visitor Segmentation</div>',
    unsafe_allow_html=True,
)

try:
    artifacts = load_trained_artifacts()
    ref = load_reference_data()
except Exception as exc:
    st.error(f"Unable to load project artifacts: {exc}")
    st.stop()

cleaned_df = ref["cleaned_df"]
eng_df = ref["eng_df"]
best_model_name = artifacts["model_meta"].get("best_model_name", "Trained Classifier")

total_sessions = len(cleaned_df)
total_purchases = int(cleaned_df["Revenue"].sum())
conversion_rate = float(cleaned_df["Revenue"].mean() * 100)
avg_page_val = float(cleaned_df["PageValues"].mean())
avg_duration = float(eng_df["TotalBrowsingDuration"].mean())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Sessions", f"{total_sessions:,}")
c2.metric("Completed Purchases", f"{total_purchases:,}")
c3.metric("Conversion Rate", f"{conversion_rate:.2f}%")
c4.metric("Mean PageValues", f"{avg_page_val:.2f}")
c5.metric("Avg Session Duration", f"{avg_duration:.1f}s")

st.info(f"**Active Supervised Pipeline:** `{best_model_name}` | **Segmentation:** K-Means (`K=3`) | Use the sidebar to explore predictions, segments, behavioral analytics, and batch CSV scoring.")

left, right = st.columns([1, 1.3])

with left:
    st.subheader("Purchase vs. Non-Purchase Sessions")
    rev_counts = (
        cleaned_df["Revenue"]
        .map({False: "No Purchase (False)", True: "Purchase (True)"})
        .value_counts()
        .reset_index()
    )
    rev_counts.columns = ["Outcome", "Sessions"]
    fig_pie = px.pie(
        rev_counts,
        names="Outcome",
        values="Sessions",
        color="Outcome",
        color_discrete_map={"No Purchase (False)": "#4C72B0", "Purchase (True)": "#2A9D8F"},
        hole=0.45,
    )
    fig_pie.update_layout(margin=dict(t=20, b=20, l=10, r=10))
    st.plotly_chart(fig_pie, use_container_width=True)

with right:
    st.subheader("Key Behavioral Indicators by Purchase Outcome")
    kpi_comp = (
        eng_df.groupby("Revenue")
        .agg(
            Avg_PageValues=("PageValues", "mean"),
            Avg_Product_Pages=("ProductRelated", "mean"),
            Avg_Duration_Sec=("TotalBrowsingDuration", "mean"),
            Avg_Exit_Rate=("ExitRates", "mean"),
        )
        .reset_index()
    )
    kpi_comp["Outcome"] = kpi_comp["Revenue"].map({False: "No Purchase", True: "Purchase"})
    st.dataframe(
        kpi_comp[["Outcome", "Avg_PageValues", "Avg_Product_Pages", "Avg_Duration_Sec", "Avg_Exit_Rate"]].round(4),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Evidence-Based Business Insights")
insights = artifacts.get("insights_data", {}).get("business_insights", [])
if insights:
    for item in insights:
        with st.expander(item["title"], expanded=False):
            st.markdown(f"**Evidence:** {item['evidence']}")
            st.markdown(f"**Recommended Action:** {item['action']}")
else:
    st.caption("Run `python src/evaluation.py` to populate saved Phase 7 business insights.")