from pathlib import Path
import sys
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import (
    VALID_MONTHS,
    VALID_VISITOR_TYPES,
    load_trained_artifacts,
    predict_single_session,
)

st.set_page_config(page_title="Purchase Prediction", page_icon="🎯", layout="wide")
st.title("🎯 Single-Session Purchase Prediction")
st.write("Configure session browsing and context attributes below to predict purchase probability and visitor segment.")

try:
    artifacts = load_trained_artifacts()
    best_model = artifacts["best_model"]
    clustering_bundle = artifacts["clustering_bundle"]
except Exception as exc:
    st.error(f"Error loading models: {exc}")
    st.stop()

threshold = st.slider("Decision Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

with st.form("single_session_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Page Counts & Durations**")
        admin_cnt = st.number_input("Administrative Pages", min_value=0, max_value=50, value=1, step=1)
        admin_dur = st.number_input("Administrative Duration (sec)", min_value=0.0, max_value=10000.0, value=25.0, step=5.0)
        info_cnt = st.number_input("Informational Pages", min_value=0, max_value=50, value=0, step=1)
        info_dur = st.number_input("Informational Duration (sec)", min_value=0.0, max_value=10000.0, value=0.0, step=5.0)
        prod_cnt = st.number_input("ProductRelated Pages", min_value=0, max_value=1000, value=24, step=1)
        prod_dur = st.number_input("ProductRelated Duration (sec)", min_value=0.0, max_value=100000.0, value=950.0, step=10.0)

    with col2:
        st.markdown("**Session Metrics & Context**")
        bounce_rates = st.number_input("BounceRates (0.0 – 1.0)", min_value=0.0, max_value=1.0, value=0.008, step=0.001, format="%.4f")
        exit_rates = st.number_input("ExitRates (0.0 – 1.0)", min_value=0.0, max_value=1.0, value=0.025, step=0.001, format="%.4f")
        page_values = st.number_input("PageValues", min_value=0.0, max_value=1000.0, value=15.0, step=1.0)
        special_day = st.slider("SpecialDay Proximity (0.0 – 1.0)", min_value=0.0, max_value=1.0, value=0.0, step=0.2)
        month = st.selectbox("Month", options=VALID_MONTHS, index=VALID_MONTHS.index("Nov"))
        weekend = st.checkbox("Weekend Session", value=False)

    with col3:
        st.markdown("**Visitor & Client Attributes**")
        visitor_type = st.selectbox("VisitorType", options=VALID_VISITOR_TYPES, index=0)
        traffic_type = st.number_input("TrafficType Code", min_value=1, max_value=50, value=2, step=1)
        region = st.number_input("Region Code", min_value=1, max_value=20, value=1, step=1)
        os_code = st.number_input("OperatingSystems Code", min_value=1, max_value=20, value=2, step=1)
        browser_code = st.number_input("Browser Code", min_value=1, max_value=30, value=2, step=1)

    submitted = st.form_submit_button("Predict Purchase Likelihood", type="primary")

if submitted:
    session_payload = {
        "Administrative": int(admin_cnt),
        "Administrative_Duration": float(admin_dur),
        "Informational": int(info_cnt),
        "Informational_Duration": float(info_dur),
        "ProductRelated": int(prod_cnt),
        "ProductRelated_Duration": float(prod_dur),
        "BounceRates": float(bounce_rates),
        "ExitRates": float(exit_rates),
        "PageValues": float(page_values),
        "SpecialDay": float(special_day),
        "Month": month,
        "OperatingSystems": int(os_code),
        "Browser": int(browser_code),
        "Region": int(region),
        "TrafficType": int(traffic_type),
        "VisitorType": visitor_type,
        "Weekend": bool(weekend),
    }

    try:
        res = predict_single_session(
            session_dict=session_payload,
            best_model=best_model,
            clustering_bundle=clustering_bundle,
            threshold=threshold,
        )

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Purchase Probability", f"{res['purchase_probability'] * 100:.2f}%")
        m2.metric("Predicted Outcome", "Purchase Likely (True)" if res["predicted_purchase"] else "No Purchase (False)")
        m3.metric("Behavioral Segment", res["segment_name"])

        st.progress(min(max(res["purchase_probability"], 0.0), 1.0))

        st.subheader("Engineered Session Metrics")
        st.json(res["engineered_summary"])

        st.subheader("Key Factors Influencing This Prediction")
        for exp_line in res["explanations"]:
            st.write(f"- {exp_line}")

    except ValueError as ve:
        st.error(str(ve))
    except Exception as exc:
        st.error(f"Unexpected prediction error: {exc}")