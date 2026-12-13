from pathlib import Path
import sys
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import (
    REQUIRED_INPUT_COLUMNS,
    load_reference_data,
    load_trained_artifacts,
    predict_batch_sessions,
)

st.set_page_config(page_title="Batch Prediction", page_icon="📁", layout="wide")
st.title("📁 Batch CSV Purchase Prediction")
st.write("Upload a CSV file containing session attributes to validate columns, run real model predictions, and download results.")

try:
    artifacts = load_trained_artifacts()
    ref = load_reference_data()
except Exception as exc:
    st.error(f"Error loading models: {exc}")
    st.stop()

with st.expander("Required Input Columns"):
    st.code(", ".join(REQUIRED_INPUT_COLUMNS))

# Provide a small sample CSV download for easy testing
sample_csv = ref["cleaned_df"][REQUIRED_INPUT_COLUMNS].head(25).to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Sample Input CSV (25 Sessions)",
    data=sample_csv,
    file_name="sample_sessions_input.csv",
    mime="text/csv",
)

threshold = st.slider("Batch Classification Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
uploaded_file = st.file_uploader("Upload Session CSV", type=["csv"])

if uploaded_file is not None:
    try:
        user_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

    scored_df, errors = predict_batch_sessions(
        df=user_df,
        best_model=artifacts["best_model"],
        clustering_bundle=artifacts["clustering_bundle"],
        threshold=threshold,
    )

    if errors:
        for err in errors:
            st.error(err)
        st.stop()

    st.success(f"Successfully scored {len(scored_df):,} sessions.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Purchases", int(scored_df["Predicted_Revenue"].sum()))
    m2.metric("Predicted Conversion Rate", f"{scored_df['Predicted_Revenue'].mean() * 100:.2f}%")
    m3.metric("Mean Purchase Probability", f"{scored_df['Purchase_Probability'].mean() * 100:.2f}%")

    st.dataframe(scored_df.head(50), use_container_width=True, hide_index=True)

    out_csv = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Batch Predictions CSV",
        data=out_csv,
        file_name="batch_purchase_predictions.csv",
        mime="text/csv",
        type="primary",
    )