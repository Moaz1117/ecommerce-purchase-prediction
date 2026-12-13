from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from phase1_audit import load_dataset

# Anchor paths to the project root regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

# Consistent visual styling across all Phase 2 figures
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE_BINARY = {False: "#4C72B0", True: "#2A9D8F"}
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def run_eda(df: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> dict:
    """Generate 11 EDA visualizations and return key numerical findings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["Revenue_Label"] = df["Revenue"].map({False: "No Purchase (False)", True: "Purchase (True)"})
    df["Weekend_Label"] = df["Weekend"].map({False: "Weekday (Mon–Fri)", True: "Weekend (Sat–Sun)"})
    df["Month_Ordered"] = pd.Categorical(df["Month"], categories=MONTH_ORDER, ordered=True)

    findings = {}

    # 1. Purchase vs. Non-Purchase Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["Revenue"].value_counts()
    pcts = df["Revenue"].value_counts(normalize=True) * 100
    labels = ["No Purchase\n(False)", "Purchase\n(True)"]
    vals = [counts.get(False, 0), counts.get(True, 0)]
    colors = [PALETTE_BINARY[False], PALETTE_BINARY[True]]
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    ax.set_title("1. Target Distribution: Purchase vs. Non-Purchase Sessions")
    ax.set_ylabel("Number of Sessions")
    ax.set_ylim(0, max(vals) * 1.15)
    for bar, val, rev_key in zip(bars, vals, [False, True]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(vals) * 0.02,
            f"{val:,}\n({pcts.get(rev_key, 0):.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(output_dir / "01_purchase_distribution.png")
    plt.close(fig)
    findings["overall_conversion_pct"] = round(float(pcts.get(True, 0)), 2)

    # 2. Revenue Distribution Across Visitor Types
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    visitor_order = df["VisitorType"].value_counts().index.tolist()
    ct_visitor = pd.crosstab(df["VisitorType"], df["Revenue"]).reindex(visitor_order)
    ct_visitor.plot(
        kind="bar",
        stacked=True,
        color=[PALETTE_BINARY[False], PALETTE_BINARY[True]],
        ax=axes[0],
    )
    axes[0].set_title("Session Volume by Visitor Type & Outcome")
    axes[0].set_xlabel("Visitor Type")
    axes[0].set_ylabel("Number of Sessions")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(["No Purchase", "Purchase"], title="Revenue")

    conv_visitor = (df.groupby("VisitorType")["Revenue"].mean() * 100).reindex(visitor_order)
    bars_v = axes[1].bar(conv_visitor.index, conv_visitor.values, color="#264653", width=0.5)
    axes[1].set_title("Purchase Conversion Rate (%) by Visitor Type")
    axes[1].set_xlabel("Visitor Type")
    axes[1].set_ylabel("Conversion Rate (%)")
    axes[1].set_ylim(0, max(conv_visitor.values) * 1.2)
    axes[1].tick_params(axis="x", rotation=15)
    for bar, v in zip(bars_v, conv_visitor.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(conv_visitor.values) * 0.03,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.suptitle("2. Revenue & Conversion Across Visitor Types", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "02_visitor_type_revenue.png", bbox_inches="tight")
    plt.close(fig)
    findings["conversion_by_visitor"] = conv_visitor.round(2).to_dict()

    # 3. Monthly Purchase Conversion Rates
    monthly_stats = (
        df.groupby("Month_Ordered", observed=False)
        .agg(sessions=("Revenue", "count"), conversion_rate=("Revenue", lambda s: s.mean() * 100))
        .dropna()
    )
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.bar(
        monthly_stats.index.astype(str),
        monthly_stats["sessions"],
        color="#A8DADC",
        label="Session Count",
    )
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Number of Sessions", color="#1D3557")
    ax1.tick_params(axis="y", labelcolor="#1D3557")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        monthly_stats.index.astype(str),
        monthly_stats["conversion_rate"],
        color="#D95F02",
        marker="o",
        linewidth=2.5,
        label="Conversion Rate (%)",
    )
    ax2.set_ylabel("Conversion Rate (%)", color="#D95F02")
    ax2.tick_params(axis="y", labelcolor="#D95F02")
    ax2.set_ylim(0, max(monthly_stats["conversion_rate"]) * 1.25)

    for x_pos, rate in enumerate(monthly_stats["conversion_rate"]):
        ax2.annotate(
            f"{rate:.1f}%",
            (x_pos, rate),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#9E4200",
        )

    plt.title("3. Monthly Session Volume and Purchase Conversion Rate")
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "03_monthly_conversion.png")
    plt.close(fig)
    findings["conversion_by_month"] = monthly_stats["conversion_rate"].round(2).to_dict()

    # 4. Weekend vs. Weekday Purchasing Behavior
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    wk_order = ["Weekday (Mon–Fri)", "Weekend (Sat–Sun)"]
    wk_counts = df["Weekend_Label"].value_counts().reindex(wk_order)
    bars_wk_c = axes[0].bar(wk_counts.index, wk_counts.values, color=["#457B9D", "#E9C46A"], width=0.5)
    axes[0].set_title("Session Volume: Weekday vs. Weekend")
    axes[0].set_ylabel("Number of Sessions")
    axes[0].set_ylim(0, max(wk_counts.values) * 1.15)
    for bar, v in zip(bars_wk_c, wk_counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150, f"{v:,}", ha="center", fontweight="bold")

    wk_conv = df.groupby("Weekend_Label")["Revenue"].mean().reindex(wk_order) * 100
    bars_wk_r = axes[1].bar(wk_conv.index, wk_conv.values, color=[PALETTE_BINARY[False], PALETTE_BINARY[True]], width=0.5)
    axes[1].set_title("Purchase Conversion Rate: Weekday vs. Weekend")
    axes[1].set_ylabel("Conversion Rate (%)")
    axes[1].set_ylim(0, max(wk_conv.values) * 1.25)
    for bar, v in zip(bars_wk_r, wk_conv.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{v:.2f}%", ha="center", fontweight="bold")

    plt.suptitle("4. Weekday vs. Weekend Shopping Behavior", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "04_weekend_vs_weekday.png", bbox_inches="tight")
    plt.close(fig)
    findings["conversion_weekend_vs_weekday"] = wk_conv.round(2).to_dict()

    # 5. PageValues and Purchase Outcomes
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="PageValues",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("PageValues by Outcome (Outliers Hidden)")
    axes[0].set_xlabel("Session Outcome")
    axes[0].set_ylabel("PageValues")

    df_pos_pv = df[df["PageValues"] > 0]
    sns.boxplot(
        data=df_pos_pv,
        x="Revenue_Label",
        y="PageValues",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("PageValues > 0 Only by Outcome (Outliers Hidden)")
    axes[1].set_xlabel("Session Outcome")
    axes[1].set_ylabel("PageValues (for PageValues > 0)")

    plt.suptitle("5. PageValues Distribution Across Purchase Outcomes", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "05_page_values_outcome.png", bbox_inches="tight")
    plt.close(fig)
    findings["median_page_values_by_revenue"] = (
        df.groupby("Revenue")["PageValues"].median().round(4).to_dict()
    )

    # 6. BounceRates vs. ExitRates
    fig, ax = plt.subplots(figsize=(9, 6))
    sample_df = df.sample(min(len(df), 4000), random_state=42)
    for rev_val, grp in sample_df.groupby("Revenue"):
        ax.scatter(
            grp["BounceRates"],
            grp["ExitRates"],
            alpha=0.45,
            s=22,
            color=PALETTE_BINARY[rev_val],
            label="Purchase (True)" if rev_val else "No Purchase (False)",
        )
    ax.set_title("6. BounceRates vs. ExitRates by Purchase Outcome (Sampled n=4,000)")
    ax.set_xlabel("BounceRates")
    ax.set_ylabel("ExitRates")
    ax.legend(title="Revenue")
    plt.tight_layout()
    plt.savefig(output_dir / "06_bounce_vs_exit_rates.png")
    plt.close(fig)

    # 7. Product-Related Browsing Activity
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="ProductRelated",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("ProductRelated Pages Viewed (Outliers Hidden)")
    axes[0].set_xlabel("Session Outcome")
    axes[0].set_ylabel("ProductRelated Page Count")

    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="ProductRelated_Duration",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("ProductRelated Duration in Seconds (Outliers Hidden)")
    axes[1].set_xlabel("Session Outcome")
    axes[1].set_ylabel("Duration (seconds)")

    plt.suptitle("7. Product-Related Browsing Activity vs. Purchase Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "07_product_related_activity.png", bbox_inches="tight")
    plt.close(fig)

    # 8. Administrative Browsing Patterns
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="Administrative",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("Administrative Pages Viewed (Outliers Hidden)")
    axes[0].set_xlabel("Session Outcome")
    axes[0].set_ylabel("Administrative Page Count")

    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="Administrative_Duration",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Administrative Duration in Seconds (Outliers Hidden)")
    axes[1].set_xlabel("Session Outcome")
    axes[1].set_ylabel("Duration (seconds)")

    plt.suptitle("8. Administrative Browsing Patterns vs. Purchase Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "08_administrative_activity.png", bbox_inches="tight")
    plt.close(fig)

    # 9. Informational Browsing Patterns
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="Informational",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("Informational Pages Viewed (Outliers Hidden)")
    axes[0].set_xlabel("Session Outcome")
    axes[0].set_ylabel("Informational Page Count")

    sns.boxplot(
        data=df,
        x="Revenue_Label",
        y="Informational_Duration",
        hue="Revenue_Label",
        palette={"No Purchase (False)": PALETTE_BINARY[False], "Purchase (True)": PALETTE_BINARY[True]},
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Informational Duration in Seconds (Outliers Hidden)")
    axes[1].set_xlabel("Session Outcome")
    axes[1].set_ylabel("Duration (seconds)")

    plt.suptitle("9. Informational Browsing Patterns vs. Purchase Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "09_informational_activity.png", bbox_inches="tight")
    plt.close(fig)

    # 10. Correlation Heatmap (Numerical Features + Revenue)
    num_cols = [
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
    corr_df = df[num_cols + ["Revenue"]].copy()
    corr_df["Revenue"] = corr_df["Revenue"].astype(int)
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("10. Correlation Heatmap of Numerical Features & Revenue")
    plt.tight_layout()
    plt.savefig(output_dir / "10_correlation_heatmap.png")
    plt.close(fig)
    findings["top_abs_corr_with_revenue"] = (
        corr_matrix["Revenue"].drop("Revenue").abs().sort_values(ascending=False).head(5).round(4).to_dict()
    )

    # 11. Traffic Source & Regional Conversion Patterns
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top_traffic = df["TrafficType"].value_counts().head(8).index
    traffic_conv = (
        df[df["TrafficType"].isin(top_traffic)]
        .groupby("TrafficType")["Revenue"]
        .mean()
        .sort_values(ascending=False)
        * 100
    )
    axes[0].bar(traffic_conv.index.astype(str), traffic_conv.values, color="#2A9D8F")
    axes[0].set_title("Conversion Rate (%) — Top 8 Traffic Types by Volume")
    axes[0].set_xlabel("TrafficType Code")
    axes[0].set_ylabel("Conversion Rate (%)")
    for idx, val in enumerate(traffic_conv.values):
        axes[0].text(idx, val + 0.4, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    region_conv = df.groupby("Region")["Revenue"].mean().sort_values(ascending=False) * 100
    axes[1].bar(region_conv.index.astype(str), region_conv.values, color="#457B9D")
    axes[1].set_title("Conversion Rate (%) Across Regions")
    axes[1].set_xlabel("Region Code")
    axes[1].set_ylabel("Conversion Rate (%)")
    for idx, val in enumerate(region_conv.values):
        axes[1].text(idx, val + 0.4, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("11. Traffic Source & Regional Conversion Patterns", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "11_traffic_and_region_conversion.png", bbox_inches="tight")
    plt.close(fig)

    return findings


if __name__ == "__main__":
    raw_df = load_dataset(DATA_PATH)
    summary = run_eda(raw_df, OUTPUT_DIR)
    print("Saved 11 EDA plots to:", OUTPUT_DIR.resolve())
    for k, v in summary.items():
        print(f"  - {k}: {v}")