import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from feature_engineering import add_engineered_features
from phase1_audit import DATA_PATH, load_dataset
from preprocessing import MODELS_DIR, PROCESSED_DIR, clean_base_data

CLUSTERING_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "TotalPagesViewed",
    "TotalBrowsingDuration",
    "AverageDurationPerPage",
]


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_values: list[int] | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate inertia (Elbow) and Silhouette Score across candidate K values."""
    if k_values is None:
        k_values = [2, 3, 4, 5, 6, 7]

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=15, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        rows.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(float(sil), 4),
        })
    return pd.DataFrame(rows)


def assign_behavioral_label(row: pd.Series) -> str:
    """Derive a descriptive behavioral segment name from standardized/mean cluster traits."""
    if row["PageValues"] >= row["PageValues_q75"] and row["conversion_rate_pct"] >= 35.0:
        return "High-Intent Visitors"
    if row["BounceRates"] >= row["BounceRates_q75"] or row["TotalPagesViewed"] <= row["TotalPagesViewed_q25"]:
        return "Casual Browsers"
    if row["ProductRelated_Duration"] >= row["ProductRelated_Duration_q75"]:
        return "Engaged Shoppers"
    return "Product Researchers"


def run_clustering(
    k_values: list[int] | None = None,
    chosen_k: int | None = None,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict:
    """Run K-Means session clustering, PCA 2D projection, and cluster profiling."""
    raw_df = load_dataset(DATA_PATH)
    cleaned_df = clean_base_data(raw_df, drop_duplicates=False)
    eng_df = add_engineered_features(cleaned_df)
    eng_df["Revenue"] = cleaned_df["Revenue"].astype(int)

    X_cluster = eng_df[CLUSTERING_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    k_eval_df = evaluate_k_range(X_scaled, k_values=k_values, random_state=random_state)

    if chosen_k is None:
        # Prefer K in [3, 6] with highest silhouette score for interpretable segments
        candidate_df = k_eval_df[k_eval_df["k"].between(3, 6)]
        if candidate_df.empty:
            candidate_df = k_eval_df
        best_row = candidate_df.sort_values("silhouette_score", ascending=False).iloc[0]
        optimal_k = int(best_row["k"])
    else:
        optimal_k = int(chosen_k)

    kmeans = KMeans(n_clusters=optimal_k, n_init=20, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)

    clustered_df = eng_df.copy()
    clustered_df["cluster"] = cluster_labels
    clustered_df["pca_1"] = pca_coords[:, 0]
    clustered_df["pca_2"] = pca_coords[:, 1]

    # Profile each cluster using mean feature characteristics & conversion rate
    profile = (
        clustered_df.groupby("cluster")
        .agg(
            sessions=("Revenue", "count"),
            share_pct=("Revenue", lambda s: len(s) / len(clustered_df) * 100),
            conversion_rate_pct=("Revenue", lambda s: s.mean() * 100),
            PageValues=("PageValues", "mean"),
            BounceRates=("BounceRates", "mean"),
            ExitRates=("ExitRates", "mean"),
            ProductRelated=("ProductRelated", "mean"),
            ProductRelated_Duration=("ProductRelated_Duration", "mean"),
            TotalPagesViewed=("TotalPagesViewed", "mean"),
            TotalBrowsingDuration=("TotalBrowsingDuration", "mean"),
            AverageDurationPerPage=("AverageDurationPerPage", "mean"),
        )
        .reset_index()
    )

    profile["PageValues_q75"] = profile["PageValues"].quantile(0.75)
    profile["BounceRates_q75"] = profile["BounceRates"].quantile(0.75)
    profile["TotalPagesViewed_q25"] = profile["TotalPagesViewed"].quantile(0.25)
    profile["ProductRelated_Duration_q75"] = profile["ProductRelated_Duration"].quantile(0.75)

    raw_labels = [assign_behavioral_label(r) for _, r in profile.iterrows()]
    # Ensure unique segment names if two clusters share a rule
    seen = {}
    unique_labels = []
    for lbl in raw_labels:
        if lbl not in seen:
            seen[lbl] = 1
            unique_labels.append(lbl)
        else:
            seen[lbl] += 1
            unique_labels.append(f"{lbl} ({seen[lbl]})")

    profile["segment_name"] = unique_labels
    profile = profile.drop(
        columns=["PageValues_q75", "BounceRates_q75", "TotalPagesViewed_q25", "ProductRelated_Duration_q75"]
    )

    for col in [
        "share_pct",
        "conversion_rate_pct",
        "PageValues",
        "ProductRelated",
        "ProductRelated_Duration",
        "TotalPagesViewed",
        "TotalBrowsingDuration",
        "AverageDurationPerPage",
    ]:
        profile[col] = profile[col].round(2)
    for col in ["BounceRates", "ExitRates"]:
        profile[col] = profile[col].round(4)

    segment_map = dict(zip(profile["cluster"], profile["segment_name"]))
    clustered_df["segment_name"] = clustered_df["cluster"].map(segment_map)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "scaler": scaler,
                "kmeans": kmeans,
                "pca": pca,
                "features": CLUSTERING_FEATURES,
                "optimal_k": optimal_k,
                "segment_map": segment_map,
                "explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
            },
            MODELS_DIR / "clustering_model.joblib",
        )
        k_eval_df.to_csv(PROCESSED_DIR / "clustering_k_evaluation.csv", index=False)
        profile.to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
        clustered_df[["cluster", "segment_name", "pca_1", "pca_2", "Revenue"]].to_csv(
            PROCESSED_DIR / "clustered_sessions_pca.csv", index=False
        )
        with open(MODELS_DIR / "clustering_metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "optimal_k": optimal_k,
                    "features": CLUSTERING_FEATURES,
                    "pca_explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
                    "k_evaluation": k_eval_df.to_dict(orient="records"),
                    "cluster_profiles": profile.to_dict(orient="records"),
                },
                f,
                indent=2,
            )

    return {
        "optimal_k": optimal_k,
        "k_eval_df": k_eval_df,
        "profile_df": profile,
        "clustered_df": clustered_df,
        "pca_explained_variance": pca.explained_variance_ratio_.round(4).tolist(),
    }


if __name__ == "__main__":
    res = run_clustering(random_state=42, save_artifacts=True)
    print("=== Elbow & Silhouette Evaluation Across K ===")
    print(res["k_eval_df"].to_string(index=False))

    print(f"\n=== Optimal K = {res['optimal_k']} | PCA 2D Variance Ratio: {res['pca_explained_variance']} ===")
    print(res["profile_df"].to_string(index=False))