import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from feature_engineering import (
    add_engineered_features,
    build_engineered_preprocessing_pipeline,
)
from phase1_audit import DATA_PATH, load_dataset
from preprocessing import MODELS_DIR, PROCESSED_DIR, prepare_train_test_data

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def make_full_pipeline(estimator) -> Pipeline:
    """Combine engineered feature creation, leakage-safe preprocessing, and classifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_engineered_preprocessing_pipeline()),
            ("classifier", estimator),
        ]
    )


def evaluate_fitted_pipeline(
    name: str,
    pipeline: Pipeline,
    X_test_eng: pd.DataFrame,
    y_test: pd.Series,
    best_cv_score: float | None = None,
    best_params: dict | None = None,
) -> dict:
    """Compute required classification metrics and confusion matrix on held-out test set."""
    y_pred = pipeline.predict(X_test_eng)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test_eng)[:, 1]
    else:
        y_prob = pipeline.decision_function(X_test_eng)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "model": name,
        "cv_best_pr_auc": round(float(best_cv_score), 4) if best_cv_score is not None else None,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "best_params": best_params or {},
    }


def compare_imbalance_approaches(
    X_train_eng: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare unweighted vs. imbalance-aware training via 5-fold stratified CV (PR-AUC & F1)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows = []

    variants = [
        (
            "LogReg (Unweighted)",
            LogisticRegression(max_iter=1000, class_weight=None, random_state=random_state),
        ),
        (
            "LogReg (class_weight='balanced')",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        ),
        (
            "RandomForest (Unweighted)",
            RandomForestClassifier(
                n_estimators=200, class_weight=None, random_state=random_state, n_jobs=-1
            ),
        ),
        (
            "RandomForest (class_weight='balanced')",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]

    if HAS_XGBOOST:
        variants.extend([
            (
                "XGBoost (scale_pos_weight=1.0)",
                XGBClassifier(
                    n_estimators=200,
                    scale_pos_weight=1.0,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                f"XGBoost (scale_pos_weight={scale_pos_weight:.2f})",
                XGBClassifier(
                    n_estimators=200,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ])

    for label, est in variants:
        pipe = make_full_pipeline(est)
        from sklearn.model_selection import cross_val_score

        pr_scores = cross_val_score(pipe, X_train_eng, y_train, cv=cv, scoring="average_precision")
        f1_scores = cross_val_score(pipe, X_train_eng, y_train, cv=cv, scoring="f1")
        rows.append({
            "variant": label,
            "cv_pr_auc_mean": round(float(pr_scores.mean()), 4),
            "cv_f1_mean": round(float(f1_scores.mean()), 4),
        })

    return pd.DataFrame(rows)


def train_and_tune_models(random_state: int = 42, save_artifacts: bool = True) -> dict:
    """Train and tune Logistic Regression, Random Forest, and XGBoost/Gradient Boosting."""
    raw_df = load_dataset(DATA_PATH)
    prep = prepare_train_test_data(raw_df, random_state=random_state, save_artifacts=False)

    X_train_eng = add_engineered_features(prep["X_train"])
    X_test_eng = add_engineered_features(prep["X_test"])
    y_train = prep["y_train"]
    y_test = prep["y_test"]
    scale_pos_weight = prep["recommended_scale_pos_weight"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    imbalance_df = compare_imbalance_approaches(
        X_train_eng, y_train, scale_pos_weight=scale_pos_weight, random_state=random_state
    )

    tuned_pipelines: dict[str, Pipeline] = {}
    metrics_rows: list[dict] = []

    # 1. Logistic Regression (Baseline)
    lr_search = RandomizedSearchCV(
        estimator=make_full_pipeline(
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state)
        ),
        param_distributions={
            "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
        n_iter=10,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
    )
    lr_search.fit(X_train_eng, y_train)
    tuned_pipelines["Logistic Regression (Baseline)"] = lr_search.best_estimator_
    metrics_rows.append(
        evaluate_fitted_pipeline(
            "Logistic Regression (Baseline)",
            lr_search.best_estimator_,
            X_test_eng,
            y_test,
            best_cv_score=lr_search.best_score_,
            best_params=lr_search.best_params_,
        )
    )

    # 2. Random Forest Classifier
    rf_search = RandomizedSearchCV(
        estimator=make_full_pipeline(
            RandomForestClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        param_distributions={
            "classifier__n_estimators": [150, 300, 500],
            "classifier__max_depth": [None, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2"],
        },
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
    )
    rf_search.fit(X_train_eng, y_train)
    tuned_pipelines["Random Forest"] = rf_search.best_estimator_
    metrics_rows.append(
        evaluate_fitted_pipeline(
            "Random Forest",
            rf_search.best_estimator_,
            X_test_eng,
            y_test,
            best_cv_score=rf_search.best_score_,
            best_params=rf_search.best_params_,
        )
    )

    # 3. XGBoost Classifier (or HistGradientBoostingClassifier fallback)
    if HAS_XGBOOST:
        xgb_name = "XGBoost Classifier"
        xgb_search = RandomizedSearchCV(
            estimator=make_full_pipeline(
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                )
            ),
            param_distributions={
                "classifier__n_estimators": [150, 300, 450],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__scale_pos_weight": [1.0, round(scale_pos_weight * 0.5, 2), scale_pos_weight],
            },
            n_iter=15,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )
        xgb_search.fit(X_train_eng, y_train)
        tuned_pipelines[xgb_name] = xgb_search.best_estimator_
        metrics_rows.append(
            evaluate_fitted_pipeline(
                xgb_name,
                xgb_search.best_estimator_,
                X_test_eng,
                y_test,
                best_cv_score=xgb_search.best_score_,
                best_params=xgb_search.best_params_,
            )
        )
    else:
        gb_name = "HistGradientBoosting Classifier"
        gb_search = RandomizedSearchCV(
            estimator=make_full_pipeline(
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                )
            ),
            param_distributions={
                "classifier__max_iter": [150, 300],
                "classifier__max_depth": [4, 6, 10, None],
                "classifier__learning_rate": [0.02, 0.05, 0.1],
                "classifier__min_samples_leaf": [20, 40, 60],
            },
            n_iter=12,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )
        gb_search.fit(X_train_eng, y_train)
        tuned_pipelines[gb_name] = gb_search.best_estimator_
        metrics_rows.append(
            evaluate_fitted_pipeline(
                gb_name,
                gb_search.best_estimator_,
                X_test_eng,
                y_test,
                best_cv_score=gb_search.best_score_,
                best_params=gb_search.best_params_,
            )
        )

    metrics_df = pd.DataFrame(metrics_rows)

    # Select best model based on a composite rank of F1 and PR-AUC (not accuracy alone)
    metrics_df["selection_score"] = (
        0.5 * metrics_df["test_f1"] + 0.5 * metrics_df["test_pr_auc"]
    ).round(4)
    best_idx = int(metrics_df["selection_score"].idxmax())
    best_model_name = str(metrics_df.loc[best_idx, "model"])
    best_pipeline = tuned_pipelines[best_model_name]

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
        for m_name, m_pipe in tuned_pipelines.items():
            safe_slug = (
                m_name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_")
            )
            joblib.dump(m_pipe, MODELS_DIR / f"model_{safe_slug}.joblib")

        imbalance_df.to_csv(PROCESSED_DIR / "imbalance_comparison.csv", index=False)
        metrics_df.to_csv(PROCESSED_DIR / "model_comparison_metrics.csv", index=False)
        with open(MODELS_DIR / "best_model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_model_name": best_model_name,
                    "selection_rule": "0.5 * test_f1 + 0.5 * test_pr_auc",
                    "metrics": metrics_df.to_dict(orient="records"),
                },
                f,
                indent=2,
            )

    return {
        "imbalance_comparison": imbalance_df,
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "tuned_pipelines": tuned_pipelines,
    }


if __name__ == "__main__":
    out = train_and_tune_models(random_state=42, save_artifacts=True)

    print("=== Imbalance Strategy Comparison (5-Fold Stratified CV) ===")
    print(out["imbalance_comparison"].to_string(index=False))

    print("\n=== Tuned Model Evaluation on Held-Out Test Set ===")
    display_cols = [
        "model",
        "cv_best_pr_auc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    print(out["metrics_df"][display_cols].to_string(index=False))
    print(f"\nBest model saved to models/best_model.joblib: {out['best_model_name']}")