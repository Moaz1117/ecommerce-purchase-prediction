from pathlib import Path
import sys
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import load_reference_data, load_trained_artifacts

st.set_page_config(page_title="Visitor Segmentation", page_icon="🧩", layout="wide")
st.title("🧩 Visitor Segmentation (K-Means Clustering)")
st.write("Unsupervised session grouping based on scaled numerical browsing and engagement features.")

try:
    artifacts = load_trained_artifacts()
    ref = load_reference_data()
except Exception as exc:
    st.error(f"Error loading segmentation data: {exc}")
    st.stop()

profiles = ref["cluster_profiles"]
k_eval = ref["k_eval"]
pca_df = ref["pca_df"]
var_ratio = artifacts["clustering_bundle"].get("explained_variance_ratio", [0.0, 0.0])

if profiles.empty:
    st.warning("Cluster profiles not found. Run `python src/clustering.py` first.")
    st.stop()

st.subheader("Discovered Behavioral Segments & Conversion Rates")
st.dataframe(profiles, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Conversion Rate (%) by Segment")
    fig_conv = px.bar(
        profiles,
        x="segment_name",
        y="conversion_rate_pct",
        color="segment_name",
        text="conversion_rate_pct",
        labels={"segment_name": "Behavioral Segment", "conversion_rate_pct": "Conversion Rate (%)"},
    )
    fig_conv.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_conv.update_layout(showlegend=False)
    st.plotly_chart(fig_conv, use_container_width=True)

with col2:
    st.subheader("Session Share (%) by Segment")
    fig_share = px.pie(
        profiles,
        names="segment_name",
        values="sessions",
        hole=0.4,
    )
    st.plotly_chart(fig_share, use_container_width=True)

if not pca_df.empty:
    st.subheader("2D PCA Projection of Browsing Segments")
    sample_pca = pca_df.sample(min(len(pca_df), 4000), random_state=42)
    fig_pca = px.scatter(
        sample_pca,
        x="pca_1",
        y="pca_2",
        color="segment_name",
        opacity=0.6,
        labels={
            "pca_1": f"PC1 ({var_ratio[0] * 100:.1f}% variance)",
            "pca_2": f"PC2 ({var_ratio[1] * 100:.1f}% variance)",
        },
    )
    st.plotly_chart(fig_pca, use_container_width=True)

if not k_eval.empty:
    st.subheader("Elbow & Silhouette Evaluation Across K")
    st.dataframe(k_eval, use_container_width=True, hide_index=True)