from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from phase1_audit import DATA_PATH, load_dataset
from preprocessing import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    PROCESSED_DIR,
    prepare_train_test_data,
)

ENGINEERED_NUMERICAL_FEATURES = [
    "TotalPagesViewed",
    "TotalBrowsingDuration",
    "ProductPageRatio",
    "AdministrativePageRatio",
    "InformationalPageRatio",
    "AverageDurationPerPage",
]

ALL_ENGINEERED_NUMERICAL_FEATURES = NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create session-level browsing aggregates and ratios without target leakage."""
    out = df.copy()

    admin_cnt = out["Administrative"].astype(float)
    info_cnt = out["Informational"].astype(float)
    prod_cnt = out["ProductRelated"].astype(float)

    admin_dur = out["Administrative_Duration"].astype(float)
    info_dur = out["Informational_Duration"].astype(float)
    prod_dur = out["ProductRelated_Duration"].astype(float)

    total_pages = admin_cnt + info_cnt + prod_cnt
    total_duration = admin_dur + info_dur + prod_dur

    out["TotalPagesViewed"] = total_pages
    out["TotalBrowsingDuration"] = total_duration

    # Safe division: 0.0 when no pages were viewed in the session
    safe_pages = np.where(total_pages > 0, total_pages, np.nan)
    out["ProductPageRatio"] = np.nan_to_num(prod_cnt / safe_pages, nan=0.0, posinf=0.0, neginf=0.0)
    out["AdministrativePageRatio"] = np.nan_to_num(admin_cnt / safe_pages, nan=0.0, posinf=0.0, neginf=0.0)
    out["InformationalPageRatio"] = np.nan_to_num(info_cnt / safe_pages, nan=0.0, posinf=0.0, neginf=0.0)
    out["AverageDurationPerPage"] = np.nan_to_num(
        total_duration / safe_pages, nan=0.0, posinf=0.0, neginf=0.0
    )

    return out


def build_engineered_preprocessing_pipeline() -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for original + engineered features."""
    cat_clean = [c for c in CATEGORICAL_FEATURES]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ALL_ENGINEERED_NUMERICAL_FEATURES),
            ("cat", cat_pipe, cat_clean),
        ],
        remainder="drop",
    )


def compare_feature_sets_cv(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    base_preprocessor: ColumnTransformer,
    random_state: int = 42,
) -> dict:
    """Compare original vs. engineered feature sets using stratified CV (F1 & ROC-AUC)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    orig_pipe = Pipeline(
        steps=[
            ("prep", base_preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]
    )
    orig_f1 = cross_val_score(orig_pipe, X_train_raw, y_train, cv=cv, scoring="f1")
    orig_auc = cross_val_score(orig_pipe, X_train_raw, y_train, cv=cv, scoring="roc_auc")

    X_train_eng = add_engineered_features(X_train_raw)
    eng_prep = build_engineered_preprocessing_pipeline()
    eng_pipe = Pipeline(
        steps=[
            ("prep", eng_prep),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]
    )
    eng_f1 = cross_val_score(eng_pipe, X_train_eng, y_train, cv=cv, scoring="f1")
    eng_auc = cross_val_score(eng_pipe, X_train_eng, y_train, cv=cv, scoring="roc_auc")

    return {
        "original_cv_f1_mean": round(float(orig_f1.mean()), 4),
        "original_cv_f1_std": round(float(orig_f1.std()), 4),
        "original_cv_roc_auc_mean": round(float(orig_auc.mean()), 4),
        "engineered_cv_f1_mean": round(float(eng_f1.mean()), 4),
        "engineered_cv_f1_std": round(float(eng_f1.std()), 4),
        "engineered_cv_roc_auc_mean": round(float(eng_auc.mean()), 4),
    }


def evaluate_feature_selection(
    X_train_processed: np.ndarray,
    y_train: pd.Series,
    feature_names: list[str],
    top_k: int = 15,
    random_state: int = 42,
) -> dict:
    """Compare Mutual Information, Random Forest importance, and SelectKBest (f_classif)."""
    k_eff = min(top_k, X_train_processed.shape[1])

    # 1. Mutual Information
    mi_scores = mutual_info_classif(X_train_processed, y_train, random_state=random_state)
    mi_df = (
        pd.DataFrame({"feature": feature_names, "mi_score": mi_scores})
        .sort_values("mi_score", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Random Forest Feature Importance
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train_processed, y_train)
    rf_df = (
        pd.DataFrame({"feature": feature_names, "rf_importance": rf.feature_importances_})
        .sort_values("rf_importance", ascending=False)
        .reset_index(drop=True)
    )

    # 3. SelectKBest with ANOVA F-test
    selector = SelectKBest(score_func=f_classif, k=k_eff)
    selector.fit(X_train_processed, y_train)
    f_scores = np.nan_to_num(selector.scores_, nan=0.0)
    skb_df = (
        pd.DataFrame({
            "feature": feature_names,
            "f_score": f_scores,
            "selected_top_k": selector.get_support(),
        })
        .sort_values("f_score", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "top_mi": mi_df.head(k_eff),
        "top_rf": rf_df.head(k_eff),
        "top_skb": skb_df.head(k_eff),
    }


def run_feature_engineering(save_artifacts: bool = True, random_state: int = 42) -> dict:
    """Run engineered feature creation, feature set comparison, and feature selection."""
    raw_df = load_dataset(DATA_PATH)
    prep = prepare_train_test_data(raw_df, random_state=random_state, save_artifacts=save_artifacts)

    X_train_raw = prep["X_train"]
    X_test_raw = prep["X_test"]
    y_train = prep["y_train"]
    y_test = prep["y_test"]

    X_train_eng = add_engineered_features(X_train_raw)
    X_test_eng = add_engineered_features(X_test_raw)

    eng_preprocessor = build_engineered_preprocessing_pipeline()
    X_train_eng_proc = eng_preprocessor.fit_transform(X_train_eng)
    X_test_eng_proc = eng_preprocessor.transform(X_test_eng)
    eng_feature_names = eng_preprocessor.get_feature_names_out().tolist()

    set_comparison = compare_feature_sets_cv(
        X_train_raw=X_train_raw,
        y_train=y_train,
        base_preprocessor=prep["preprocessor"],
        random_state=random_state,
    )

    selection_results = evaluate_feature_selection(
        X_train_processed=X_train_eng_proc,
        y_train=y_train,
        feature_names=eng_feature_names,
        top_k=15,
        random_state=random_state,
    )

    if save_artifacts:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        X_train_eng.to_csv(PROCESSED_DIR / "X_train_engineered.csv", index=False)
        X_test_eng.to_csv(PROCESSED_DIR / "X_test_engineered.csv", index=False)
        joblib.dump(eng_preprocessor, MODELS_DIR / "engineered_preprocessing_pipeline.joblib")

        selection_results["top_mi"].to_csv(PROCESSED_DIR / "feature_selection_mi.csv", index=False)
        selection_results["top_rf"].to_csv(PROCESSED_DIR / "feature_selection_rf.csv", index=False)
        selection_results["top_skb"].to_csv(PROCESSED_DIR / "feature_selection_skb.csv", index=False)

    return {
        "set_comparison": set_comparison,
        "selection_results": selection_results,
        "X_train_eng": X_train_eng,
        "X_test_eng": X_test_eng,
        "X_train_eng_proc": X_train_eng_proc,
        "X_test_eng_proc": X_test_eng_proc,
        "y_train": y_train,
        "y_test": y_test,
        "eng_preprocessor": eng_preprocessor,
        "eng_feature_names": eng_feature_names,
    }


if __name__ == "__main__":
    results = run_feature_engineering(save_artifacts=True, random_state=42)

    print("=== Original vs. Engineered Feature Set (5-Fold Stratified CV) ===")
    for k, v in results["set_comparison"].items():
        print(f"  - {k}: {v}")

    print("\n=== Top 10 Features by Mutual Information ===")
    print(results["selection_results"]["top_mi"].head(10).to_string(index=False))

    print("\n=== Top 10 Features by Random Forest Importance ===")
    print(results["selection_results"]["top_rf"].head(10).to_string(index=False))

    print("\n=== Top 10 Features by SelectKBest (ANOVA F-score) ===")
    print(results["selection_results"]["top_skb"].head(10).to_string(index=False))