import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from feature_engineering import add_engineered_features
from phase1_audit import DATA_PATH, load_dataset
from preprocessing import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    PROCESSED_DIR,
    clean_base_data,
)

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

REQUIRED_INPUT_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
VALID_MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VALID_VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]


def load_trained_artifacts() -> dict:
    """Load saved ML model, clustering bundle, and reference metadata from disk."""
    best_model_path = MODELS_DIR / "best_model.joblib"
    clustering_path = MODELS_DIR / "clustering_model.joblib"

    if not best_model_path.exists():
        raise FileNotFoundError(f"Missing trained model at {best_model_path}. Run Phase 5 first.")
    if not clustering_path.exists():
        raise FileNotFoundError(f"Missing clustering model at {clustering_path}. Run Phase 6 first.")

    best_model = joblib.load(best_model_path)
    clustering_bundle = joblib.load(clustering_path)

    model_meta = {}
    meta_path = MODELS_DIR / "best_model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            model_meta = json.load(f)

    insights_data = {}
    insights_path = REPORTS_DIR / "phase7_insights.json"
    if insights_path.exists():
        with open(insights_path, "r", encoding="utf-8") as f:
            insights_data = json.load(f)

    return {
        "best_model": best_model,
        "clustering_bundle": clustering_bundle,
        "model_meta": model_meta,
        "insights_data": insights_data,
    }


def load_reference_data() -> dict:
    """Load cleaned reference dataset and precomputed analytics tables."""
    raw_df = load_dataset(DATA_PATH)
    cleaned_df = clean_base_data(raw_df, drop_duplicates=False)
    eng_df = add_engineered_features(cleaned_df)
    eng_df["Revenue_int"] = cleaned_df["Revenue"].astype(int)

    cluster_profiles = (
        pd.read_csv(PROCESSED_DIR / "cluster_profiles.csv")
        if (PROCESSED_DIR / "cluster_profiles.csv").exists()
        else pd.DataFrame()
    )
    k_eval = (
        pd.read_csv(PROCESSED_DIR / "clustering_k_evaluation.csv")
        if (PROCESSED_DIR / "clustering_k_evaluation.csv").exists()
        else pd.DataFrame()
    )
    pca_df = (
        pd.read_csv(PROCESSED_DIR / "clustered_sessions_pca.csv")
        if (PROCESSED_DIR / "clustered_sessions_pca.csv").exists()
        else pd.DataFrame()
    )
    perm_df = (
        pd.read_csv(PROCESSED_DIR / "permutation_importance.csv")
        if (PROCESSED_DIR / "permutation_importance.csv").exists()
        else pd.DataFrame()
    )
    metrics_df = (
        pd.read_csv(PROCESSED_DIR / "model_comparison_metrics.csv")
        if (PROCESSED_DIR / "model_comparison_metrics.csv").exists()
        else pd.DataFrame()
    )

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "eng_df": eng_df,
        "cluster_profiles": cluster_profiles,
        "k_eval": k_eval,
        "pca_df": pca_df,
        "perm_df": perm_df,
        "metrics_df": metrics_df,
    }


def validate_session_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate required columns and ranges for single or batch session prediction."""
    errors: list[str] = []
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return df, errors

    validated = df[REQUIRED_INPUT_COLUMNS].copy()

    # Coerce numerical columns safely
    for col in NUMERICAL_FEATURES:
        validated[col] = pd.to_numeric(validated[col], errors="coerce")
        if validated[col].isna().any():
            errors.append(f"Column '{col}' contains non-numeric or missing values.")

    if errors:
        return validated, errors

    count_cols = ["Administrative", "Informational", "ProductRelated"]
    for col in count_cols:
        if (validated[col] < 0).any():
            errors.append(f"'{col}' must be >= 0.")

    duration_cols = [
        "Administrative_Duration",
        "Informational_Duration",
        "ProductRelated_Duration",
    ]
    for col in duration_cols:
        if (validated[col] < 0).any():
            errors.append(f"'{col}' must be >= 0.0 seconds.")

    for rate_col in ["BounceRates", "ExitRates", "SpecialDay"]:
        if ((validated[rate_col] < 0.0) | (validated[rate_col] > 1.0)).any():
            errors.append(f"'{rate_col}' must be between 0.0 and 1.0.")

    if (validated["PageValues"] < 0.0).any():
        errors.append("'PageValues' must be >= 0.0.")

    for col in CATEGORICAL_FEATURES:
        validated[col] = validated[col].astype(str).str.strip()

    return validated, errors


def predict_single_session(session_dict: dict, best_model, clustering_bundle: dict, threshold: float = 0.5) -> dict:
    """Score a single session dictionary, assign a K-Means segment, and explain key drivers."""
    input_df = pd.DataFrame([session_dict])
    validated_df, errors = validate_session_dataframe(input_df)
    if errors:
        raise ValueError("Invalid session input: " + "; ".join(errors))

    eng_df = add_engineered_features(validated_df)

    prob = float(best_model.predict_proba(eng_df)[0, 1])
    pred_label = bool(prob >= threshold)

    # Assign K-Means segment using separate clustering scaler & model
    cluster_feats = clustering_bundle["features"]
    scaler = clustering_bundle["scaler"]
    kmeans = clustering_bundle["kmeans"]
    segment_map = clustering_bundle["segment_map"]

    cluster_id = int(kmeans.predict(scaler.transform(eng_df[cluster_feats]))[0])
    segment_name = segment_map.get(cluster_id, f"Cluster {cluster_id}")

    # Understandable feature explanations grounded in observed session drivers
    explanations = []
    pv = float(eng_df["PageValues"].iloc[0])
    exit_r = float(eng_df["ExitRates"].iloc[0])
    bounce_r = float(eng_df["BounceRates"].iloc[0])
    prod_pages = float(eng_df["ProductRelated"].iloc[0])
    prod_dur = float(eng_df["ProductRelated_Duration"].iloc[0])
    avg_dur_page = float(eng_df["AverageDurationPerPage"].iloc[0])

    if pv > 5.0:
        explanations.append(f"High PageValues ({pv:.2f}) strongly supports higher purchase probability.")
    elif pv == 0.0:
        explanations.append("PageValues is 0.0, which is common among non-converting sessions.")
    else:
        explanations.append(f"Moderate PageValues ({pv:.2f}) adds positive conversion signal.")

    if exit_r <= 0.03 and bounce_r <= 0.02:
        explanations.append(
            f"Low exit ({exit_r:.3f}) and bounce ({bounce_r:.3f}) rates indicate sustained session retention."
        )
    elif exit_r >= 0.10 or bounce_r >= 0.10:
        explanations.append(
            f"Elevated exit ({exit_r:.3f}) or bounce ({bounce_r:.3f}) rates tend to lower purchase likelihood."
        )

    explanations.append(
        f"Browsed {int(prod_pages)} product pages for {prod_dur:.1f}s total ({avg_dur_page:.1f}s/page), "
        f"aligning with the '{segment_name}' segment."
    )

    return {
        "purchase_probability": round(prob, 4),
        "predicted_purchase": pred_label,
        "threshold": threshold,
        "cluster_id": cluster_id,
        "segment_name": segment_name,
        "engineered_summary": {
            "TotalPagesViewed": int(eng_df["TotalPagesViewed"].iloc[0]),
            "TotalBrowsingDuration": round(float(eng_df["TotalBrowsingDuration"].iloc[0]), 2),
            "ProductPageRatio": round(float(eng_df["ProductPageRatio"].iloc[0]), 4),
            "AverageDurationPerPage": round(float(eng_df["AverageDurationPerPage"].iloc[0]), 2),
        },
        "explanations": explanations,
    }


def predict_batch_sessions(df: pd.DataFrame, best_model, clustering_bundle: dict, threshold: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """Validate and score a DataFrame of sessions for batch prediction."""
    validated_df, errors = validate_session_dataframe(df)
    if errors:
        return pd.DataFrame(), errors

    eng_df = add_engineered_features(validated_df)
    probs = best_model.predict_proba(eng_df)[:, 1]
    preds = probs >= threshold

    cluster_feats = clustering_bundle["features"]
    cluster_ids = clustering_bundle["kmeans"].predict(
        clustering_bundle["scaler"].transform(eng_df[cluster_feats])
    )
    segment_map = clustering_bundle["segment_map"]

    result_df = df.copy()
    result_df["TotalPagesViewed"] = eng_df["TotalPagesViewed"].astype(int)
    result_df["TotalBrowsingDuration"] = eng_df["TotalBrowsingDuration"].round(2)
    result_df["AverageDurationPerPage"] = eng_df["AverageDurationPerPage"].round(2)
    result_df["Purchase_Probability"] = np.round(probs, 4)
    result_df["Predicted_Revenue"] = preds
    result_df["Predicted_Segment"] = [segment_map.get(int(c), f"Cluster {c}") for c in cluster_ids]

    return result_df, []