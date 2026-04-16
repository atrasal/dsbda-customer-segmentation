"""
================================================================================
  DSBDA Mini Project: Customer Segmentation Using Clustering Techniques
================================================================================
  Objective:
    Perform customer segmentation using clustering techniques to identify
    high-value customers and purchasing patterns.

  Techniques Used:
    1. RFM (Recency, Frequency, Monetary) Analysis
    2. Log Transformation & StandardScaler Preprocessing
    3. K-Means Clustering (with Elbow Method & Silhouette Analysis)
    4. DBSCAN (with K-Distance Graph for eps tuning)
    5. Agglomerative (Hierarchical) Clustering
    6. Gaussian Mixture Model (GMM) — Probabilistic Clustering
    7. PCA (Principal Component Analysis) Visualisation
    8. Multi-Metric Evaluation (Silhouette, Davies-Bouldin, Calinski-Harabasz)
    9. Customer Profiling & Business Insights
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, silhouette_samples,
    davies_bouldin_score, calinski_harabasz_score,
)
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Plot styling
plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 150,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
})
sns.set_style("whitegrid")
PALETTE = sns.color_palette("Set2", 8)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    """
    Load the UCI Online Retail dataset.
    Supports: .xlsx (original UCI format) and .csv
    Auto-detects the file in the project directory.
    """
    print("=" * 70)
    print("STEP 1: Loading UCI Online Retail Dataset")
    print("=" * 70)

    # Auto-detect dataset file
    xlsx_path = "Online Retail.xlsx"
    csv_path = "online_retail.csv"

    if os.path.exists(xlsx_path):
        print(f"  📂 Found: {xlsx_path}")
        print("  ⏳ Loading Excel file (this may take a moment)...")
        df = pd.read_excel(xlsx_path, engine="openpyxl")
        print(f"  → Loaded {len(df):,} rows from Excel file")
    elif os.path.exists(csv_path):
        print(f"  📂 Found: {csv_path}")
        df = pd.read_csv(csv_path, encoding="ISO-8859-1",
                         parse_dates=["InvoiceDate"])
        print(f"  → Loaded {len(df):,} rows from CSV file")
    else:
        print("  ⚠️  No dataset file found!")
        print("  Place 'Online Retail.xlsx' or 'online_retail.csv' in the project dir.")
        print("  Download from: https://archive.ics.uci.edu/ml/datasets/online+retail")
        raise FileNotFoundError(
            "Dataset not found. Place 'Online Retail.xlsx' in this directory."
        )

    # Standardise column names (handle slight variations)
    df.columns = df.columns.str.strip()

    print(f"  → Columns: {list(df.columns)}")
    print(f"  → Shape:   {df.shape}\n")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — DATA PREPROCESSING & EDA
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_and_eda(df):
    """Clean data and perform exploratory data analysis."""
    print("=" * 70)
    print("STEP 2: Data Preprocessing & Exploratory Data Analysis")
    print("=" * 70)

    # ── 2.1  Basic Info ──────────────────────────────────────────────────────
    print("\n📊 Dataset Shape:", df.shape)
    print("\n📋 Column Data Types:")
    print(df.dtypes.to_string())
    print("\n🔍 First 5 Rows:")
    print(df.head().to_string())
    print("\n📈 Statistical Summary:")
    print(df.describe().to_string())

    # ── 2.2  Missing Values ──────────────────────────────────────────────────
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Count": missing, "Percentage": missing_pct})
    print("\n❌ Missing Values:")
    print(missing_df.to_string())

    # ── 2.3  Remove Cancelled Orders & Negative Prices ───────────────────────
    original_len = len(df)
    cancelled = df[df["Quantity"] <= 0].shape[0]
    print(f"\n⚠️  Cancelled/Returned Orders: {cancelled} ({cancelled/len(df)*100:.1f}%)")

    df = df[df["Quantity"] > 0].copy()
    df = df[df["UnitPrice"] > 0].copy()
    df.dropna(subset=["CustomerID"], inplace=True)
    df["CustomerID"] = df["CustomerID"].astype(int)
    print(f"🧹 Cleaned: {original_len:,} → {len(df):,} rows "
          f"(removed {original_len - len(df):,} invalid rows)")

    # ── 2.4  Outlier Detection (IQR Method) ──────────────────────────────────
    print("\n🔎 Outlier Detection (IQR Method):")
    for col in ["Quantity", "UnitPrice"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"  {col:12s}: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}, "
              f"Outliers={outliers} ({outliers/len(df)*100:.1f}%)")

    # ── 2.5  Feature Engineering ─────────────────────────────────────────────
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Month"] = df["InvoiceDate"].dt.month

    # ── 2.6  EDA Visualizations ──────────────────────────────────────────────
    print("\n📈 Generating EDA visualizations...")

    # (a) Top 10 Products by Revenue
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    top_products = (
        df.groupby("Description")["TotalPrice"]
        .sum()
        .nlargest(10)
        .sort_values()
    )
    top_products.plot(kind="barh", ax=axes[0], color=PALETTE[:10])
    axes[0].set_title("Top 10 Products by Revenue")
    axes[0].set_xlabel("Total Revenue (£)")

    # (b) Top 10 Countries by Revenue
    top_countries = (
        df.groupby("Country")["TotalPrice"]
        .sum()
        .nlargest(10)
        .sort_values()
    )
    top_countries.plot(kind="barh", ax=axes[1], color=PALETTE[:10])
    axes[1].set_title("Top 10 Countries by Revenue")
    axes[1].set_xlabel("Total Revenue (£)")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_eda_top_products_countries.png", bbox_inches="tight")
    plt.close()

    # (c) Monthly Revenue Trend
    fig, ax = plt.subplots(figsize=(14, 5))
    monthly = df.set_index("InvoiceDate").resample("M")["TotalPrice"].sum()
    monthly.plot(ax=ax, marker="o", color="#2196F3", linewidth=2, markersize=6)
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color="#2196F3")
    ax.set_title("Monthly Revenue Trend")
    ax.set_ylabel("Revenue (£)")
    ax.set_xlabel("Month")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_eda_monthly_revenue.png", bbox_inches="tight")
    plt.close()

    # (d) Distribution of Quantity & UnitPrice
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df["Quantity"].clip(upper=df["Quantity"].quantile(0.95)).hist(
        bins=50, ax=axes[0], color="#66BB6A", edgecolor="white"
    )
    axes[0].set_title("Distribution of Quantity (clipped at 95th %ile)")
    axes[0].set_xlabel("Quantity")

    df["UnitPrice"].clip(upper=df["UnitPrice"].quantile(0.95)).hist(
        bins=50, ax=axes[1], color="#FFA726", edgecolor="white"
    )
    axes[1].set_title("Distribution of Unit Price (clipped at 95th %ile)")
    axes[1].set_xlabel("Unit Price (£)")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_eda_distributions.png", bbox_inches="tight")
    plt.close()

    # (e) Purchasing Patterns — Hour of Day & Day of Week
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    hourly = df.groupby("Hour")["TotalPrice"].sum()
    axes[0].bar(hourly.index, hourly.values, color="#AB47BC", edgecolor="white")
    axes[0].set_title("Revenue by Hour of Day", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Revenue (£)")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    daily = df.groupby("DayOfWeek")["TotalPrice"].sum().reindex(day_order)
    axes[1].bar(range(7), daily.values, color="#26A69A", edgecolor="white")
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels([d[:3] for d in day_order], rotation=0)
    axes[1].set_title("Revenue by Day of Week", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Revenue (£)")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03b_eda_purchasing_patterns.png", bbox_inches="tight")
    plt.close()

    print("  → Saved EDA plots to outputs/\n")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — RFM ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def compute_rfm(df):
    """Compute Recency, Frequency, Monetary features per customer."""
    print("=" * 70)
    print("STEP 3: RFM (Recency, Frequency, Monetary) Analysis")
    print("=" * 70)

    snapshot_date = df["InvoiceDate"].max() + timedelta(days=1)
    print(f"  Snapshot date: {snapshot_date.date()}")

    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (snapshot_date - x.max()).days,   # Recency
        "InvoiceNo":   "nunique",                                   # Frequency
        "TotalPrice":  "sum",                                       # Monetary
    })
    rfm.columns = ["Recency", "Frequency", "Monetary"]
    rfm = rfm[rfm["Monetary"] > 0].copy()

    print(f"\n📊 RFM Table ({len(rfm)} customers):")
    print(rfm.describe().round(2).to_string())

    # ── Skewness Analysis ────────────────────────────────────────────────────
    print("\n📐 Skewness (before log transform):")
    for col in ["Recency", "Frequency", "Monetary"]:
        print(f"  {col:12s}: {rfm[col].skew():.3f}")

    # ── RFM Distribution Plots ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#EF5350", "#42A5F5", "#66BB6A"]
    titles = ["Recency (days)", "Frequency (# orders)", "Monetary (£)"]

    for i, col in enumerate(["Recency", "Frequency", "Monetary"]):
        data = rfm[col].clip(upper=rfm[col].quantile(0.95))
        axes[i].hist(data, bins=40, color=colors[i], edgecolor="white", alpha=0.85)
        axes[i].set_title(titles[i], fontsize=13, fontweight="bold")
        axes[i].set_ylabel("Count")
        axes[i].axvline(data.median(), color="black", linestyle="--",
                        linewidth=1.2, label=f"Median: {data.median():.0f}")
        axes[i].legend()

    plt.suptitle("RFM Feature Distributions", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_rfm_distributions.png", bbox_inches="tight")
    plt.close()

    # ── Correlation Heatmap ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = rfm.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", mask=mask,
                ax=ax, vmin=-1, vmax=1, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("RFM Feature Correlation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/05_rfm_correlation.png", bbox_inches="tight")
    plt.close()

    print("\n  → Saved RFM plots to outputs/\n")
    return rfm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — LOG TRANSFORMATION & FEATURE SCALING
# ══════════════════════════════════════════════════════════════════════════════
def scale_features(rfm):
    """Apply log transformation to reduce skewness, then standardise."""
    print("=" * 70)
    print("STEP 4: Log Transformation & Feature Scaling")
    print("=" * 70)

    # ── 4.1  Log Transform (reduces right-skew in Frequency & Monetary) ──────
    rfm_log = rfm.copy()
    rfm_log["Recency"]   = np.log1p(rfm["Recency"])
    rfm_log["Frequency"] = np.log1p(rfm["Frequency"])
    rfm_log["Monetary"]  = np.log1p(rfm["Monetary"])

    print("\n📐 Skewness AFTER log transform:")
    for col in ["Recency", "Frequency", "Monetary"]:
        print(f"  {col:12s}: {rfm_log[col].skew():.3f}")

    # ── Before vs After Log Transform visualisation ──────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = ["#EF5350", "#42A5F5", "#66BB6A"]

    for i, col in enumerate(["Recency", "Frequency", "Monetary"]):
        # Before
        rfm[col].clip(upper=rfm[col].quantile(0.95)).hist(
            bins=40, ax=axes[0][i], color=colors[i], edgecolor="white", alpha=0.85
        )
        axes[0][i].set_title(f"{col} — Original", fontweight="bold")
        axes[0][i].set_ylabel("Count")

        # After
        rfm_log[col].hist(
            bins=40, ax=axes[1][i], color=colors[i], edgecolor="white", alpha=0.85
        )
        axes[1][i].set_title(f"{col} — Log Transformed", fontweight="bold")
        axes[1][i].set_ylabel("Count")

    plt.suptitle("Effect of Log Transformation on Feature Distributions",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04b_log_transform_comparison.png", bbox_inches="tight")
    plt.close()

    # ── 4.2  StandardScaler ──────────────────────────────────────────────────
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=rfm.columns, index=rfm.index)

    print("\n  → Scaled features (mean ≈ 0, std ≈ 1):")
    print(rfm_scaled_df.describe().round(2).to_string())
    print()
    return rfm_scaled, scaler


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — K-MEANS CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
def kmeans_clustering(rfm, rfm_scaled):
    """Apply K-Means with Elbow, Silhouette, Davies-Bouldin & Calinski-Harabasz."""
    print("=" * 70)
    print("STEP 5: K-Means Clustering")
    print("=" * 70)

    K_RANGE = range(2, 11)
    inertias = []
    sil_scores = []
    db_scores = []
    ch_scores = []

    print("\n  Evaluating K = 2 to 10...")
    print(f"  {'K':>3s}  {'Inertia':>12s}  {'Silhouette':>11s}  "
          f"{'Davies-Bouldin':>14s}  {'Calinski-Harabasz':>18s}")
    print("  " + "─" * 65)

    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE, max_iter=300)
        labels = km.fit_predict(rfm_scaled)
        inertias.append(km.inertia_)

        sil = silhouette_score(rfm_scaled, labels)
        db = davies_bouldin_score(rfm_scaled, labels)
        ch = calinski_harabasz_score(rfm_scaled, labels)

        sil_scores.append(sil)
        db_scores.append(db)
        ch_scores.append(ch)

        print(f"  {k:3d}  {km.inertia_:12,.1f}  {sil:11.4f}  {db:14.4f}  {ch:18.1f}")

    # ── 5.1  Multi-Metric Evaluation Plot ────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    axes[0][0].plot(list(K_RANGE), inertias, "o-", color="#EF5350",
                    linewidth=2, markersize=7)
    axes[0][0].set_title("Elbow Method (WCSS / Inertia)", fontsize=13, fontweight="bold")
    axes[0][0].set_xlabel("Number of Clusters (K)")
    axes[0][0].set_ylabel("Inertia")
    axes[0][0].set_xticks(list(K_RANGE))

    axes[0][1].plot(list(K_RANGE), sil_scores, "o-", color="#42A5F5",
                    linewidth=2, markersize=7)
    axes[0][1].set_title("Silhouette Score (↑ higher is better)",
                         fontsize=13, fontweight="bold")
    axes[0][1].set_xlabel("Number of Clusters (K)")
    axes[0][1].set_ylabel("Silhouette Score")
    axes[0][1].set_xticks(list(K_RANGE))
    best_k_sil = list(K_RANGE)[np.argmax(sil_scores)]
    axes[0][1].axvline(best_k_sil, color="red", linestyle="--", alpha=0.7,
                       label=f"Best K = {best_k_sil}")
    axes[0][1].legend()

    axes[1][0].plot(list(K_RANGE), db_scores, "o-", color="#FF7043",
                    linewidth=2, markersize=7)
    axes[1][0].set_title("Davies-Bouldin Index (↓ lower is better)",
                         fontsize=13, fontweight="bold")
    axes[1][0].set_xlabel("Number of Clusters (K)")
    axes[1][0].set_ylabel("Davies-Bouldin Index")
    axes[1][0].set_xticks(list(K_RANGE))
    best_k_db = list(K_RANGE)[np.argmin(db_scores)]
    axes[1][0].axvline(best_k_db, color="red", linestyle="--", alpha=0.7,
                       label=f"Best K = {best_k_db}")
    axes[1][0].legend()

    axes[1][1].plot(list(K_RANGE), ch_scores, "o-", color="#66BB6A",
                    linewidth=2, markersize=7)
    axes[1][1].set_title("Calinski-Harabasz Index (↑ higher is better)",
                         fontsize=13, fontweight="bold")
    axes[1][1].set_xlabel("Number of Clusters (K)")
    axes[1][1].set_ylabel("Calinski-Harabasz Index")
    axes[1][1].set_xticks(list(K_RANGE))

    plt.suptitle("K-Means: Multi-Metric Cluster Evaluation",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_kmeans_multi_metric.png", bbox_inches="tight")
    plt.close()

    # ── 5.2  Final K-Means with K=4 ─────────────────────────────────────────
    OPTIMAL_K = 4
    print(f"\n  → Using K = {OPTIMAL_K} (best silhouette K = {best_k_sil}, "
          f"best DB K = {best_k_db})")
    print(f"    (K=4 is standard for customer segmentation: "
          f"Low / Mid / High / VIP tiers)")

    km_final = KMeans(n_clusters=OPTIMAL_K, n_init=20, random_state=RANDOM_STATE)
    rfm["KMeans_Cluster"] = km_final.fit_predict(rfm_scaled)

    sil_final = silhouette_score(rfm_scaled, rfm["KMeans_Cluster"])
    db_final = davies_bouldin_score(rfm_scaled, rfm["KMeans_Cluster"])
    ch_final = calinski_harabasz_score(rfm_scaled, rfm["KMeans_Cluster"])
    print(f"  → Silhouette:        {sil_final:.4f}")
    print(f"  → Davies-Bouldin:    {db_final:.4f}")
    print(f"  → Calinski-Harabasz: {ch_final:.1f}")

    # ── 5.3  Silhouette Plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    sample_sil = silhouette_samples(rfm_scaled, rfm["KMeans_Cluster"])
    y_lower = 10

    for i in range(OPTIMAL_K):
        cluster_sil = np.sort(sample_sil[rfm["KMeans_Cluster"] == i])
        size_cluster = cluster_sil.shape[0]
        y_upper = y_lower + size_cluster
        color = plt.cm.Set2(float(i) / OPTIMAL_K)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil,
                         facecolor=color, edgecolor=color, alpha=0.8)
        ax.text(-0.05, y_lower + 0.5 * size_cluster, str(i), fontsize=12,
                fontweight="bold")
        y_lower = y_upper + 10

    ax.axvline(sil_final, color="red", linestyle="--", linewidth=1.5,
               label=f"Avg. Silhouette = {sil_final:.3f}")
    ax.set_title(f"Silhouette Plot (K-Means, K={OPTIMAL_K})",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster Label")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/07_kmeans_silhouette_plot.png", bbox_inches="tight")
    plt.close()

    # ── 5.4  2D Scatter (Frequency vs Monetary) ─────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        rfm["Frequency"], rfm["Monetary"],
        c=rfm["KMeans_Cluster"], cmap="Set2", alpha=0.6, edgecolors="white",
        linewidth=0.5, s=40,
    )
    # Plot centroids in original space
    centroids_scaled = km_final.cluster_centers_
    scaler_temp = StandardScaler().fit(
        np.log1p(rfm[["Recency", "Frequency", "Monetary"]])
    )
    centroids_orig = np.expm1(scaler_temp.inverse_transform(centroids_scaled))
    ax.scatter(centroids_orig[:, 1], centroids_orig[:, 2], c="black", marker="X",
               s=200, edgecolors="red", linewidths=2, zorder=5, label="Centroids")
    ax.set_title("K-Means Clusters (Frequency vs Monetary)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (# orders)")
    ax.set_ylabel("Monetary (£)")
    ax.legend()
    cbar = plt.colorbar(scatter, ax=ax, label="Cluster")
    cbar.set_ticks(range(OPTIMAL_K))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/08_kmeans_scatter.png", bbox_inches="tight")
    plt.close()

    print("  → Saved K-Means plots to outputs/\n")
    return rfm, km_final


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — DBSCAN CLUSTERING (with K-Distance Graph)
# ══════════════════════════════════════════════════════════════════════════════
def dbscan_clustering(rfm, rfm_scaled):
    """Apply DBSCAN with automated eps selection using K-distance graph."""
    print("=" * 70)
    print("STEP 6: DBSCAN Clustering (with K-Distance Graph)")
    print("=" * 70)

    # ── 6.1  K-Distance Graph for eps selection ──────────────────────────────
    k = 2 * rfm_scaled.shape[1]  # rule of thumb: k = 2 × dimensions
    print(f"\n  Computing {k}-nearest-neighbor distances for eps selection...")

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(rfm_scaled)
    distances, _ = nn.kneighbors(rfm_scaled)
    k_distances = np.sort(distances[:, -1])[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(range(len(k_distances)), k_distances, color="#FF7043", linewidth=1.5)
    ax.set_title(f"K-Distance Graph (K={k}) — Find the 'Knee' for eps",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Points (sorted by distance)")
    ax.set_ylabel(f"{k}-th Nearest Neighbor Distance")

    # Heuristic: find knee using gradient change
    gradient = np.gradient(k_distances)
    knee_idx = np.argmax(gradient < np.percentile(gradient, 10))
    eps_optimal = k_distances[knee_idx]
    ax.axhline(y=eps_optimal, color="red", linestyle="--", alpha=0.7,
               label=f"Suggested eps ≈ {eps_optimal:.2f}")
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/09a_kdistance_graph.png", bbox_inches="tight")
    plt.close()

    print(f"  → Suggested eps from K-distance graph: {eps_optimal:.2f}")

    # ── 6.2  Apply DBSCAN ───────────────────────────────────────────────────
    dbscan = DBSCAN(eps=eps_optimal, min_samples=k)
    rfm["DBSCAN_Cluster"] = dbscan.fit_predict(rfm_scaled)

    n_clusters = len(set(rfm["DBSCAN_Cluster"])) - \
                 (1 if -1 in rfm["DBSCAN_Cluster"].values else 0)
    n_noise = (rfm["DBSCAN_Cluster"] == -1).sum()

    print(f"  → Clusters found: {n_clusters}")
    print(f"  → Noise points:   {n_noise} ({n_noise / len(rfm) * 100:.1f}%)")

    if n_clusters >= 2:
        mask = rfm["DBSCAN_Cluster"] != -1
        sil = silhouette_score(rfm_scaled[mask], rfm.loc[mask, "DBSCAN_Cluster"])
        print(f"  → Silhouette Score (excl. noise): {sil:.4f}")

    # ── 6.3  Scatter Plot ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))
    unique_labels = sorted(rfm["DBSCAN_Cluster"].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(unique_labels), 2)))

    for i, label in enumerate(unique_labels):
        mask = rfm["DBSCAN_Cluster"] == label
        if label == -1:
            ax.scatter(rfm.loc[mask, "Frequency"], rfm.loc[mask, "Monetary"],
                       c="gray", alpha=0.3, s=20, label=f"Noise ({mask.sum()})")
        else:
            ax.scatter(rfm.loc[mask, "Frequency"], rfm.loc[mask, "Monetary"],
                       c=[colors[i]], alpha=0.6, s=40, edgecolors="white",
                       linewidth=0.5, label=f"Cluster {label} ({mask.sum()})")

    ax.set_title(f"DBSCAN Clusters (eps={eps_optimal:.2f}, min_samples={k})",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (# orders)")
    ax.set_ylabel("Monetary (£)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/09b_dbscan_scatter.png", bbox_inches="tight")
    plt.close()

    print("  → Saved DBSCAN plots to outputs/\n")
    return rfm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — HIERARCHICAL (AGGLOMERATIVE) CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
def hierarchical_clustering(rfm, rfm_scaled):
    """Apply Agglomerative Clustering with dendrogram."""
    print("=" * 70)
    print("STEP 7: Hierarchical (Agglomerative) Clustering")
    print("=" * 70)

    # ── 7.1  Dendrogram (on a sample for readability) ────────────────────────
    sample_size = min(200, len(rfm))
    sample_idx = np.random.choice(len(rfm_scaled), sample_size, replace=False)
    rfm_sample = rfm_scaled[sample_idx]

    linked = linkage(rfm_sample, method="ward")

    fig, ax = plt.subplots(figsize=(16, 7))
    dendrogram(linked, truncate_mode="lastp", p=30, leaf_rotation=90,
               leaf_font_size=9, ax=ax,
               color_threshold=0.7 * max(linked[:, 2]))
    ax.set_title("Dendrogram (Ward Linkage, Sampled 200 Customers)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Cluster Size / Sample Index")
    ax.set_ylabel("Distance")
    ax.axhline(y=8, color="red", linestyle="--", alpha=0.7, label="Cut-off")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/10_dendrogram.png", bbox_inches="tight")
    plt.close()

    # ── 7.2  Agglomerative Clustering ────────────────────────────────────────
    agg = AgglomerativeClustering(n_clusters=4, linkage="ward")
    rfm["Hierarchical_Cluster"] = agg.fit_predict(rfm_scaled)

    sil = silhouette_score(rfm_scaled, rfm["Hierarchical_Cluster"])
    db = davies_bouldin_score(rfm_scaled, rfm["Hierarchical_Cluster"])
    print(f"  → Clusters: 4 (Ward linkage)")
    print(f"  → Silhouette Score:     {sil:.4f}")
    print(f"  → Davies-Bouldin Index: {db:.4f}")

    # ── Scatter Plot ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        rfm["Frequency"], rfm["Monetary"],
        c=rfm["Hierarchical_Cluster"], cmap="Set2", alpha=0.6,
        edgecolors="white", linewidth=0.5, s=40,
    )
    ax.set_title("Hierarchical Clusters (Frequency vs Monetary)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (# orders)")
    ax.set_ylabel("Monetary (£)")
    cbar = plt.colorbar(scatter, ax=ax, label="Cluster")
    cbar.set_ticks(range(4))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/11_hierarchical_scatter.png", bbox_inches="tight")
    plt.close()

    print("  → Saved Hierarchical plots to outputs/\n")
    return rfm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — GAUSSIAN MIXTURE MODEL (GMM)
# ══════════════════════════════════════════════════════════════════════════════
def gmm_clustering(rfm, rfm_scaled):
    """Apply Gaussian Mixture Model — probabilistic soft clustering."""
    print("=" * 70)
    print("STEP 8: Gaussian Mixture Model (GMM) — Probabilistic Clustering")
    print("=" * 70)

    # ── 8.1  BIC / AIC for model selection ───────────────────────────────────
    K_RANGE = range(2, 9)
    bic_scores = []
    aic_scores = []

    for k in K_RANGE:
        gmm = GaussianMixture(n_components=k, random_state=RANDOM_STATE,
                              covariance_type="full", n_init=3)
        gmm.fit(rfm_scaled)
        bic_scores.append(gmm.bic(rfm_scaled))
        aic_scores.append(gmm.aic(rfm_scaled))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(list(K_RANGE), bic_scores, "o-", color="#EF5350", linewidth=2,
            markersize=7, label="BIC (↓ lower is better)")
    ax.plot(list(K_RANGE), aic_scores, "s--", color="#42A5F5", linewidth=2,
            markersize=7, label="AIC (↓ lower is better)")
    ax.set_title("GMM: Model Selection (BIC & AIC)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Components (K)")
    ax.set_ylabel("Score")
    ax.set_xticks(list(K_RANGE))
    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/11b_gmm_bic_aic.png", bbox_inches="tight")
    plt.close()

    best_k_bic = list(K_RANGE)[np.argmin(bic_scores)]
    print(f"  → Best K by BIC: {best_k_bic}")
    print(f"  → Using K = 4 for consistency with other methods")

    # ── 8.2  Fit GMM with K=4 ───────────────────────────────────────────────
    gmm = GaussianMixture(n_components=4, random_state=RANDOM_STATE,
                          covariance_type="full", n_init=5)
    rfm["GMM_Cluster"] = gmm.fit_predict(rfm_scaled)
    probs = gmm.predict_proba(rfm_scaled)

    sil = silhouette_score(rfm_scaled, rfm["GMM_Cluster"])
    db = davies_bouldin_score(rfm_scaled, rfm["GMM_Cluster"])
    print(f"  → Silhouette Score:     {sil:.4f}")
    print(f"  → Davies-Bouldin Index: {db:.4f}")

    # ── 8.3  Cluster membership probability ──────────────────────────────────
    print(f"\n  📊 Average Cluster Membership Probabilities:")
    for i in range(4):
        mask = rfm["GMM_Cluster"] == i
        avg_prob = probs[mask, i].mean()
        print(f"    Cluster {i}: {avg_prob:.3f} "
              f"({mask.sum()} customers, avg confidence {avg_prob*100:.1f}%)")

    # ── 8.4  Scatter Plot ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))

    # Size points by max probability (confidence)
    max_probs = probs.max(axis=1)
    scatter = ax.scatter(
        rfm["Frequency"], rfm["Monetary"],
        c=rfm["GMM_Cluster"], cmap="Set2", alpha=0.6,
        s=max_probs * 80, edgecolors="white", linewidth=0.5,
    )
    ax.set_title("GMM Clusters (size = membership confidence)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (# orders)")
    ax.set_ylabel("Monetary (£)")
    cbar = plt.colorbar(scatter, ax=ax, label="Cluster")
    cbar.set_ticks(range(4))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/11c_gmm_scatter.png", bbox_inches="tight")
    plt.close()

    print("  → Saved GMM plots to outputs/\n")
    return rfm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — PCA VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
def pca_visualisation(rfm, rfm_scaled):
    """Reduce to 2D using PCA and visualise clusters."""
    print("=" * 70)
    print("STEP 9: PCA (Principal Component Analysis) Visualisation")
    print("=" * 70)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    rfm_pca = pca.fit_transform(rfm_scaled)

    print(f"  → Explained variance: PC1={pca.explained_variance_ratio_[0]:.3f}, "
          f"PC2={pca.explained_variance_ratio_[1]:.3f}")
    print(f"  → Total explained:    {sum(pca.explained_variance_ratio_):.3f} "
          f"({sum(pca.explained_variance_ratio_)*100:.1f}%)")

    # ── PCA Component Loading ────────────────────────────────────────────────
    print("\n  📐 PCA Component Loadings:")
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=["PC1", "PC2"],
        index=["Recency", "Frequency", "Monetary"],
    )
    print(loadings.round(3).to_string())

    # ── 9.1  PCA scatter for each method ─────────────────────────────────────
    methods = [
        ("KMeans_Cluster", "K-Means"),
        ("Hierarchical_Cluster", "Hierarchical"),
        ("GMM_Cluster", "GMM"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    for i, (col, title) in enumerate(methods):
        scatter = axes[i].scatter(
            rfm_pca[:, 0], rfm_pca[:, 1],
            c=rfm[col], cmap="Set2", alpha=0.6, s=30,
            edgecolors="white", linewidth=0.3,
        )
        axes[i].set_title(f"{title} Clusters", fontsize=13, fontweight="bold")
        axes[i].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        axes[i].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        plt.colorbar(scatter, ax=axes[i], label="Cluster")

    plt.suptitle("PCA Projection — Clustering Methods Comparison",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/12a_pca_comparison.png", bbox_inches="tight")
    plt.close()

    # ── 9.2  PCA Biplot (loadings + data) ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        rfm_pca[:, 0], rfm_pca[:, 1],
        c=rfm["KMeans_Cluster"], cmap="Set2", alpha=0.5, s=25,
        edgecolors="white", linewidth=0.3,
    )

    # Draw loading vectors
    feature_names = ["Recency", "Frequency", "Monetary"]
    arrow_colors = ["#EF5350", "#42A5F5", "#66BB6A"]
    scale = 3.0
    for j, (name, color) in enumerate(zip(feature_names, arrow_colors)):
        ax.annotate(
            name,
            xy=(pca.components_[0, j] * scale, pca.components_[1, j] * scale),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=color, lw=2.5),
            fontsize=12, fontweight="bold", color=color,
            ha="center", va="center",
        )

    ax.set_title("PCA Biplot (K-Means + Feature Loadings)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/12b_pca_biplot.png", bbox_inches="tight")
    plt.close()

    print("  → Saved PCA plots to outputs/\n")
    return rfm_pca


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — CLUSTER PROFILING
# ══════════════════════════════════════════════════════════════════════════════
def profile_clusters(rfm):
    """Generate detailed customer profiles for K-Means clusters."""
    print("=" * 70)
    print("STEP 10: Customer Profiling & Segment Analysis")
    print("=" * 70)

    # ── 10.1  Cluster Summary Statistics ─────────────────────────────────────
    cluster_summary = rfm.groupby("KMeans_Cluster").agg(
        Count=("Recency", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum"),
        Med_Recency=("Recency", "median"),
        Med_Frequency=("Frequency", "median"),
        Med_Monetary=("Monetary", "median"),
    ).round(2)

    # Sort by Avg_Monetary to assign labels
    cluster_summary = cluster_summary.sort_values("Avg_Monetary")

    # Assign intuitive labels
    segment_labels = ["💤 Low-Value", "🔄 Mid-Value", "⭐ High-Value", "👑 VIP / Champions"]
    if len(cluster_summary) <= 4:
        labels = segment_labels[:len(cluster_summary)]
    else:
        labels = [f"Segment {i}" for i in range(len(cluster_summary))]

    cluster_summary["Segment"] = labels

    print("\n📊 K-Means Cluster Profiles:\n")
    print(cluster_summary.to_string())

    # ── 10.2  Radar / Spider Chart of Cluster Centres ────────────────────────
    norm_rfm = rfm[["Recency", "Frequency", "Monetary", "KMeans_Cluster"]].copy()
    for col in ["Recency", "Frequency", "Monetary"]:
        norm_rfm[col] = (norm_rfm[col] - norm_rfm[col].min()) / \
                        (norm_rfm[col].max() - norm_rfm[col].min())
    # Invert Recency so lower is better → higher score
    norm_rfm["Recency"] = 1 - norm_rfm["Recency"]

    cluster_means = norm_rfm.groupby("KMeans_Cluster")[
        ["Recency", "Frequency", "Monetary"]
    ].mean()

    categories = ["Recency\n(recent=high)", "Frequency", "Monetary"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors_radar = ["#EF5350", "#42A5F5", "#66BB6A", "#FFA726"]

    for i, (idx, row) in enumerate(cluster_means.iterrows()):
        values = row.values.tolist()
        values += values[:1]
        lbl = labels[i] if i < len(labels) else f"Cluster {idx}"
        ax.plot(angles, values, "o-", linewidth=2, color=colors_radar[i % 4],
                label=lbl, markersize=6)
        ax.fill(angles, values, alpha=0.15, color=colors_radar[i % 4])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_title("Customer Segment Profiles (Radar Chart)",
                 fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/13_segment_radar.png", bbox_inches="tight")
    plt.close()

    # ── 10.3  Box Plots per Cluster ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for i, col in enumerate(["Recency", "Frequency", "Monetary"]):
        data_clipped = rfm[[col, "KMeans_Cluster"]].copy()
        data_clipped[col] = data_clipped[col].clip(
            upper=data_clipped[col].quantile(0.95)
        )
        sns.boxplot(x="KMeans_Cluster", y=col, data=data_clipped,
                    palette="Set2", ax=axes[i])
        axes[i].set_title(f"{col} by Cluster", fontsize=13, fontweight="bold")
        axes[i].set_xlabel("Cluster")

    plt.suptitle("RFM Feature Distribution per K-Means Cluster",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/14_cluster_boxplots.png", bbox_inches="tight")
    plt.close()

    # ── 10.4  Cluster Size Pie Chart ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))
    cluster_counts = rfm["KMeans_Cluster"].value_counts().sort_index()
    sorted_idx = cluster_summary.index.tolist()
    cluster_counts = cluster_counts.reindex(sorted_idx)

    colors_pie = ["#EF5350", "#42A5F5", "#66BB6A", "#FFA726"]
    wedges, texts, autotexts = ax.pie(
        cluster_counts.values,
        labels=[labels[i] if i < len(labels) else f"C{c}"
                for i, c in enumerate(cluster_counts.index)],
        autopct="%1.1f%%",
        colors=colors_pie[:len(cluster_counts)],
        startangle=90,
        explode=[0.03] * len(cluster_counts),
        shadow=True,
        textprops={"fontsize": 11},
    )
    for autotext in autotexts:
        autotext.set_fontweight("bold")
    ax.set_title("Customer Segment Distribution",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/15_segment_pie.png", bbox_inches="tight")
    plt.close()

    # ── 10.5  Revenue Contribution Bar ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    rev_by_cluster = rfm.groupby("KMeans_Cluster")["Monetary"].sum().reindex(sorted_idx)
    rev_pct = (rev_by_cluster / rev_by_cluster.sum() * 100).round(1)

    bars = ax.bar(
        [labels[i] if i < len(labels) else f"C{c}"
         for i, c in enumerate(rev_by_cluster.index)],
        rev_pct.values,
        color=colors_pie[:len(rev_by_cluster)],
        edgecolor="white",
        linewidth=1.5,
    )
    for bar, pct in zip(bars, rev_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{pct}%", ha="center", fontweight="bold", fontsize=12)

    ax.set_title("Revenue Contribution by Customer Segment",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("% of Total Revenue")
    ax.set_ylim(0, max(rev_pct.values) * 1.15)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/16_revenue_contribution.png", bbox_inches="tight")
    plt.close()

    # ── 10.6  Pair Plot (RFM colored by cluster) ────────────────────────────
    print("\n  Generating pair plot...")
    pair_df = rfm[["Recency", "Frequency", "Monetary", "KMeans_Cluster"]].copy()
    pair_df["Recency"] = pair_df["Recency"].clip(upper=pair_df["Recency"].quantile(0.95))
    pair_df["Frequency"] = pair_df["Frequency"].clip(upper=pair_df["Frequency"].quantile(0.95))
    pair_df["Monetary"] = pair_df["Monetary"].clip(upper=pair_df["Monetary"].quantile(0.95))
    pair_df["KMeans_Cluster"] = pair_df["KMeans_Cluster"].astype(str)

    g = sns.pairplot(pair_df, hue="KMeans_Cluster", palette="Set2",
                     diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
    g.figure.suptitle("Pair Plot — RFM Features by K-Means Cluster",
                     fontsize=14, fontweight="bold", y=1.02)
    g.savefig(f"{OUTPUT_DIR}/16b_pairplot.png", bbox_inches="tight")
    plt.close()

    # ── 10.7  Heatmap of Cluster Characteristics ─────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    heat_data = cluster_summary[["Avg_Recency", "Avg_Frequency", "Avg_Monetary"]].copy()
    heat_data.index = labels[:len(heat_data)]
    heat_data.columns = ["Avg Recency (days)", "Avg Frequency", "Avg Monetary (£)"]

    # Normalize for heatmap
    heat_norm = heat_data.copy()
    for col in heat_norm.columns:
        heat_norm[col] = (heat_norm[col] - heat_norm[col].min()) / \
                         (heat_norm[col].max() - heat_norm[col].min())
    # Invert Recency
    heat_norm["Avg Recency (days)"] = 1 - heat_norm["Avg Recency (days)"]

    sns.heatmap(heat_norm, annot=heat_data.round(1).values, fmt="",
                cmap="RdYlGn", linewidths=2, ax=ax, vmin=0, vmax=1,
                cbar_kws={"label": "Score (normalised)"})
    ax.set_title("Cluster Characteristics Heatmap",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/16c_cluster_heatmap.png", bbox_inches="tight")
    plt.close()

    print("  → Saved profiling plots to outputs/\n")
    return rfm, cluster_summary


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 — COMPREHENSIVE METHOD COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
def compare_methods(rfm, rfm_scaled):
    """Multi-metric comparison of all clustering methods."""
    print("=" * 70)
    print("STEP 11: Comprehensive Method Comparison")
    print("=" * 70)

    methods = [
        ("KMeans_Cluster", "K-Means (K=4)"),
        ("DBSCAN_Cluster", "DBSCAN"),
        ("Hierarchical_Cluster", "Hierarchical (Ward)"),
        ("GMM_Cluster", "GMM (K=4)"),
    ]

    # ── Side-by-side scatter ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    for i, (col, title) in enumerate(methods):
        ax = axes[i // 2][i % 2]
        scatter = ax.scatter(
            rfm["Frequency"], rfm["Monetary"],
            c=rfm[col], cmap="Set2", alpha=0.6, s=30,
            edgecolors="white", linewidth=0.3,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Monetary (£)")
        plt.colorbar(scatter, ax=ax, label="Cluster")

    plt.suptitle("Clustering Methods Comparison (4 Methods)",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/17_methods_comparison.png", bbox_inches="tight")
    plt.close()

    # ── Multi-Metric Comparison Table ────────────────────────────────────────
    results = []
    for col, name in methods:
        valid = rfm[col] != -1
        if valid.sum() > 0 and rfm.loc[valid, col].nunique() >= 2:
            scaled_valid = rfm_scaled[valid]
            labels_valid = rfm.loc[valid, col]
            results.append({
                "Method": name,
                "Clusters": rfm.loc[valid, col].nunique(),
                "Silhouette": silhouette_score(scaled_valid, labels_valid),
                "Davies-Bouldin": davies_bouldin_score(scaled_valid, labels_valid),
                "Calinski-Harabasz": calinski_harabasz_score(scaled_valid, labels_valid),
            })

    results_df = pd.DataFrame(results)
    print("\n  📊 Multi-Metric Comparison:")
    print(results_df.to_string(index=False))

    # ── Bar chart comparison ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = [
        ("Silhouette", "↑ Higher is Better", "#42A5F5"),
        ("Davies-Bouldin", "↓ Lower is Better", "#EF5350"),
        ("Calinski-Harabasz", "↑ Higher is Better", "#66BB6A"),
    ]

    for i, (metric, subtitle, color) in enumerate(metrics):
        bars = axes[i].bar(
            results_df["Method"], results_df[metric],
            color=color, edgecolor="white", linewidth=1.5,
        )
        for bar, val in zip(bars, results_df[metric]):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         f"{val:.3f}" if metric != "Calinski-Harabasz" else f"{val:.0f}",
                         ha="center", va="bottom", fontweight="bold", fontsize=10)
        axes[i].set_title(f"{metric}\n({subtitle})", fontsize=12, fontweight="bold")
        axes[i].tick_params(axis="x", rotation=15)

    plt.suptitle("Clustering Evaluation Metrics Comparison",
                 fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/18_metrics_comparison.png", bbox_inches="tight")
    plt.close()

    print("\n  → Saved comparison plots to outputs/\n")
    return results_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 12 — 3D VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
def plot_3d_clusters(rfm):
    """3D scatter plot of RFM with K-Means clusters."""
    print("=" * 70)
    print("STEP 12: 3D Visualisation of Customer Segments")
    print("=" * 70)

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Clip outliers for better visualisation
    r = rfm["Recency"].clip(upper=rfm["Recency"].quantile(0.95))
    f = rfm["Frequency"].clip(upper=rfm["Frequency"].quantile(0.95))
    m = rfm["Monetary"].clip(upper=rfm["Monetary"].quantile(0.95))

    scatter = ax.scatter(
        r, f, m,
        c=rfm["KMeans_Cluster"], cmap="Set2", alpha=0.6, s=30,
        edgecolors="white", linewidth=0.3,
    )
    ax.set_xlabel("Recency (days)")
    ax.set_ylabel("Frequency (# orders)")
    ax.set_zlabel("Monetary (£)")
    ax.set_title("3D Customer Segments (K-Means)", fontsize=14, fontweight="bold")
    fig.colorbar(scatter, shrink=0.5, label="Cluster")
    ax.view_init(elev=25, azim=135)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/19_3d_clusters.png", bbox_inches="tight")
    plt.close()

    print("  → Saved 3D plot to outputs/\n")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 13 — SUMMARY & CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════════
def print_summary(rfm, cluster_summary):
    """Print final summary and actionable insights."""
    print("=" * 70)
    print("STEP 13: Summary & Business Insights")
    print("=" * 70)

    print("""
┌──────────────────────────────────────────────────────────────────────┐
│                    CUSTOMER SEGMENTATION RESULTS                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Methodology:                                                        │
│    • RFM (Recency, Frequency, Monetary) feature engineering          │
│    • Log transformation + StandardScaler normalisation               │
│    • K-Means, DBSCAN, Hierarchical, and GMM Clustering               │
│    • PCA dimensionality reduction & biplot analysis                  │
│    • Multi-metric evaluation (Silhouette, Davies-Bouldin, C-H)      │
│                                                                      │
│  Key Segments Identified (K-Means):                                  │
│                                                                      │""")

    for _, row in cluster_summary.iterrows():
        seg = row["Segment"]
        n = int(row["Count"])
        avgm = row["Avg_Monetary"]
        avgr = row["Avg_Recency"]
        avgf = row["Avg_Frequency"]
        print(f"│    {seg:25s}  "
              f"n={n:5d}  Avg£={avgm:8.0f}  "
              f"AvgFreq={avgf:5.1f}  AvgRec={avgr:5.0f}d │")

    print("""│                                                                      │
│  Business Recommendations:                                           │
│    👑 VIP / Champions:                                               │
│       → Exclusive loyalty programs, early access to new products     │
│       → Personal account managers, premium customer support          │
│                                                                      │
│    ⭐ High-Value:                                                    │
│       → Upselling & cross-selling campaigns                          │
│       → Targeted promotions to push towards VIP tier                 │
│                                                                      │
│    🔄 Mid-Value:                                                     │
│       → Re-engagement email campaigns with personalised offers       │
│       → Bundle deals and quantity discounts                          │
│                                                                      │
│    💤 Low-Value / At-Risk:                                           │
│       → Win-back campaigns with special discounts                    │
│       → Survey for feedback on why they left                         │
│       → Cost-effective retention strategies                          │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
""")

    # Save RFM with clusters to CSV
    rfm.to_csv(f"{OUTPUT_DIR}/rfm_clustered.csv")
    cluster_summary.to_csv(f"{OUTPUT_DIR}/cluster_summary.csv")
    print(f"  💾 Saved: {OUTPUT_DIR}/rfm_clustered.csv")
    print(f"  💾 Saved: {OUTPUT_DIR}/cluster_summary.csv")
    print(f"  📊 All visualisations saved in: {OUTPUT_DIR}/\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "▓" * 70)
    print("  DSBDA Mini Project — Customer Segmentation Using Clustering")
    print("▓" * 70 + "\n")

    # Step 1: Load Dataset
    df = load_data()

    # Step 2: Preprocess + EDA
    df = preprocess_and_eda(df)

    # Step 3: RFM Analysis
    rfm = compute_rfm(df)

    # Step 4: Log Transform + Feature Scaling
    rfm_scaled, scaler = scale_features(rfm)

    # Step 5: K-Means Clustering
    rfm, km_model = kmeans_clustering(rfm, rfm_scaled)

    # Step 6: DBSCAN Clustering (with K-distance graph)
    rfm = dbscan_clustering(rfm, rfm_scaled)

    # Step 7: Hierarchical Clustering
    rfm = hierarchical_clustering(rfm, rfm_scaled)

    # Step 8: Gaussian Mixture Model
    rfm = gmm_clustering(rfm, rfm_scaled)

    # Step 9: PCA Visualisation
    pca_visualisation(rfm, rfm_scaled)

    # Step 10: Customer Profiling
    rfm, cluster_summary = profile_clusters(rfm)

    # Step 11: Method Comparison
    compare_methods(rfm, rfm_scaled)

    # Step 12: 3D Visualisation
    plot_3d_clusters(rfm)

    # Step 13: Summary
    print_summary(rfm, cluster_summary)

    print("✅ Pipeline complete! All outputs saved.\n")


if __name__ == "__main__":
    main()
