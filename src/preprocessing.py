from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from phase1_audit import DATA_PATH, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

NUMERICAL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

TARGET_COLUMN = "Revenue"


def audit_duplicates_and_validity(df: pd.DataFrame) -> dict:
    """Inspect exact duplicate rows, domain validity, and numerical outlier ranges."""
    dup_mask = df.duplicated(keep="first")
    dup_all_mask = df.duplicated(keep=False)
    dup_df = df[dup_all_mask]

    dup_revenue_breakdown = (
        dup_df["Revenue"].value_counts().to_dict() if len(dup_df) > 0 else {}
    )

    validity_checks = {
        "missing_total": int(df.isna().sum().sum()),
        "negative_values_count": int(
            (df[NUMERICAL_FEATURES].select_dtypes(include=[np.number]) < 0).sum().sum()
        ),
        "bounce_rate_gt_1": int((df["BounceRates"] > 1.0).sum()),
        "exit_rate_gt_1": int((df["ExitRates"] > 1.0).sum()),
        "special_day_out_of_0_1": int(
            ((df["SpecialDay"] < 0.0) | (df["SpecialDay"] > 1.0)).sum()
        ),
        "bounce_gt_exit_count": int((df["BounceRates"] > df["ExitRates"] + 1e-9).sum()),
    }

    outlier_summary = {}
    for col in NUMERICAL_FEATURES:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        outlier_summary[col] = {
            "min": round(float(df[col].min()), 4),
            "median": round(float(df[col].median()), 4),
            "q3": round(float(q3), 4),
            "p99": round(float(df[col].quantile(0.99)), 4),
            "max": round(float(df[col].max()), 4),
            "iqr_upper_outliers": int((df[col] > upper_fence).sum()),
        }

    return {
        "total_rows": int(len(df)),
        "exact_duplicate_extra_rows": int(dup_mask.sum()),
        "exact_duplicate_pct": round(float(dup_mask.mean() * 100), 2),
        "rows_involved_in_duplicates": int(dup_all_mask.sum()),
        "duplicate_revenue_breakdown": dup_revenue_breakdown,
        "validity_checks": validity_checks,
        "outlier_summary": outlier_summary,
    }


def clean_base_data(df: pd.DataFrame, drop_duplicates: bool = False) -> pd.DataFrame:
    """Apply non-leaking row-level cleaning and standardize categorical types."""
    cleaned = df.copy()

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    # Ensure categorical features (including numeric codes) are clean strings
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(bool)
    return cleaned


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Create a leakage-safe ColumnTransformer for numerical and categorical features."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    drop_duplicates: bool = False,
    save_artifacts: bool = True,
) -> dict:
    """Split data stratifying on Revenue, fit preprocessing on train only, and save artifacts."""
    cleaned_df = clean_base_data(df, drop_duplicates=drop_duplicates)

    X = cleaned_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    y = cleaned_df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = build_preprocessing_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    if save_artifacts:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        cleaned_df.to_csv(PROCESSED_DIR / "cleaned_sessions.csv", index=False)
        X_train.to_csv(PROCESSED_DIR / "X_train_raw.csv", index=False)
        X_test.to_csv(PROCESSED_DIR / "X_test_raw.csv", index=False)
        y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
        y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

        joblib.dump(preprocessor, MODELS_DIR / "preprocessing_pipeline.joblib")

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 4)

    return {
        "cleaned_shape": cleaned_df.shape,
        "X_train_raw_shape": X_train.shape,
        "X_test_raw_shape": X_test.shape,
        "X_train_processed_shape": X_train_processed.shape,
        "X_test_processed_shape": X_test_processed.shape,
        "n_transformed_features": len(feature_names),
        "train_pos_rate_pct": round(float(y_train.mean() * 100), 2),
        "test_pos_rate_pct": round(float(y_test.mean() * 100), 2),
        "recommended_scale_pos_weight": scale_pos_weight,
        "preprocessor": preprocessor,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    raw_df = load_dataset(DATA_PATH)
    audit = audit_duplicates_and_validity(raw_df)

    print("=== Duplicate & Validity Audit ===")
    print(f"Total rows: {audit['total_rows']}")
    print(
        f"Exact duplicate rows (beyond first): {audit['exact_duplicate_extra_rows']} "
        f"({audit['exact_duplicate_pct']}%)"
    )
    print(f"Rows participating in duplicate groups: {audit['rows_involved_in_duplicates']}")
    print(f"Duplicate rows Revenue breakdown: {audit['duplicate_revenue_breakdown']}")
    print(f"Validity checks: {audit['validity_checks']}")

    print("\n=== Numerical Outlier Summary (Top 5 by IQR Outliers) ===")
    top_outliers = sorted(
        audit["outlier_summary"].items(),
        key=lambda kv: kv[1]["iqr_upper_outliers"],
        reverse=True,
    )[:5]
    for col, stats in top_outliers:
        print(f"  - {col}: {stats}")

    prep = prepare_train_test_data(raw_df, drop_duplicates=False, save_artifacts=True)
    print("\n=== Stratified Split & Pipeline Summary ===")
    print(f"Cleaned shape: {prep['cleaned_shape']}")
    print(f"X_train (raw): {prep['X_train_raw_shape']} -> processed: {prep['X_train_processed_shape']}")
    print(f"X_test  (raw): {prep['X_test_raw_shape']} -> processed: {prep['X_test_processed_shape']}")
    print(f"Train positive rate: {prep['train_pos_rate_pct']}% | Test positive rate: {prep['test_pos_rate_pct']}%")
    print(f"Recommended scale_pos_weight (neg/pos in train): {prep['recommended_scale_pos_weight']}")
    print(f"Saved preprocessing pipeline to: {(MODELS_DIR / 'preprocessing_pipeline.joblib').resolve()}")