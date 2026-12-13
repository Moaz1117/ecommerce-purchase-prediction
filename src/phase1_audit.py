from pathlib import Path
import pandas as pd

# Anchor paths to the project root regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"

UCI_DIRECT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/"
    "online_shoppers_intention.csv"
)

EXPECTED_COLUMNS = [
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
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Revenue",
]


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the official UCI Online Shoppers dataset from disk or UCI source."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(UCI_DIRECT_URL)
        df.to_csv(csv_path, index=False)

    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_cols)}")

    return df


def audit_dataset(df: pd.DataFrame) -> dict:
    """Compute basic structure, variable types, and target distribution."""
    n_rows, n_cols = df.shape

    # Identify numerical vs. categorical/boolean columns based on domain & dtypes
    coded_categoricals = ["OperatingSystems", "Browser", "Region", "TrafficType"]
    text_or_bool_categoricals = ["Month", "VisitorType", "Weekend"]

    categorical_cols = [c for c in coded_categoricals + text_or_bool_categoricals if c in df.columns]
    numerical_cols = [c for c in df.columns if c not in categorical_cols + ["Revenue"]]

    target_counts = df["Revenue"].value_counts(dropna=False)
    target_proportions = df["Revenue"].value_counts(normalize=True, dropna=False) * 100

    return {
        "shape": (n_rows, n_cols),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_per_column": df.isna().sum().to_dict(),
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "target_counts": target_counts.to_dict(),
        "target_pct": target_proportions.round(2).to_dict(),
    }


if __name__ == "__main__":
    df_raw = load_dataset(DATA_PATH)
    summary = audit_dataset(df_raw)

    print("=== Dataset Dimensions ===")
    print(f"Rows: {summary['shape'][0]}, Columns: {summary['shape'][1]}")

    print("\n=== Columns & Data Types ===")
    for col, dtype in summary["dtypes"].items():
        print(f"  - {col}: {dtype} (missing: {summary['missing_per_column'][col]})")

    print("\n=== Variable Classification ===")
    print(f"  Numerical ({len(summary['numerical_cols'])}): {summary['numerical_cols']}")
    print(f"  Categorical ({len(summary['categorical_cols'])}): {summary['categorical_cols']}")
    print("  Target: Revenue")

    print("\n=== Target Distribution (Revenue) ===")
    for k, cnt in summary["target_counts"].items():
        pct = summary["target_pct"][k]
        print(f"  - {k}: {cnt} sessions ({pct}%)")

    print("\n=== Sample Records (First 5 Rows) ===")
    print(df_raw.head(5).to_string())