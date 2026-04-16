# Customer Segmentation Using Clustering Techniques

> **DSBDA Mini Project** — Identify high-value customers and purchasing patterns using RFM analysis and multiple clustering algorithms on the UCI Online Retail Dataset.

---

## 📋 Problem Statement

Perform customer segmentation using clustering techniques to identify high-value customers and purchasing patterns from retail transaction data.

## 📁 Dataset

**UCI Online Retail Dataset** — Real-world transactional data from a UK-based online retailer.

| Property | Details |
|----------|---------|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/online+retail) |
| Records | 541,909 transactions |
| Customers | 4,338 unique customers |
| Period | Dec 2010 — Dec 2011 |
| Countries | 38 countries |

Place `Online Retail.xlsx` in the project root directory before running.

## 🏗️ Project Structure

```
dsbda-customer-segmentation/
├── customer_segmentation.py   # Main 13-step analysis pipeline
├── dashboard.py               # Interactive Streamlit dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── Online Retail.xlsx         # UCI dataset (user-provided)
└── outputs/                   # Generated visualisations & CSVs
    ├── 01_eda_top_products_countries.png
    ├── 02_eda_monthly_revenue.png
    ├── 03_eda_distributions.png
    ├── 03b_eda_purchasing_patterns.png
    ├── 04_rfm_distributions.png
    ├── 04b_log_transform_comparison.png
    ├── 05_rfm_correlation.png
    ├── 06_kmeans_multi_metric.png
    ├── 07_kmeans_silhouette_plot.png
    ├── 08_kmeans_scatter.png
    ├── 09a_kdistance_graph.png
    ├── 09b_dbscan_scatter.png
    ├── 10_dendrogram.png
    ├── 11_hierarchical_scatter.png
    ├── 11b_gmm_bic_aic.png
    ├── 11c_gmm_scatter.png
    ├── 12a_pca_comparison.png
    ├── 12b_pca_biplot.png
    ├── 13_segment_radar.png
    ├── 14_cluster_boxplots.png
    ├── 15_segment_pie.png
    ├── 16_revenue_contribution.png
    ├── 16b_pairplot.png
    ├── 16c_cluster_heatmap.png
    ├── 17_methods_comparison.png
    ├── 18_metrics_comparison.png
    ├── 19_3d_clusters.png
    ├── rfm_clustered.csv
    └── cluster_summary.csv
```

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full analysis pipeline (generates all plots + CSVs)
python customer_segmentation.py

# 3. Launch the interactive dashboard
streamlit run dashboard.py
```

## 🔬 Methodology (13-Step Pipeline)

### Step 1 — Data Loading
Loads the UCI Online Retail dataset from `Online Retail.xlsx` (541,909 transactions).

### Step 2 — Data Preprocessing & EDA
- Handle missing values (CustomerID nulls), cancelled orders (negative quantities)
- Outlier detection using IQR method
- Feature engineering: TotalPrice, Hour, DayOfWeek, Month
- EDA: Top products/countries, monthly revenue trends, purchasing patterns by hour/day

### Step 3 — RFM Feature Engineering
| Feature     | Definition                          |
|-------------|-------------------------------------|
| **Recency** | Days since last purchase            |
| **Frequency** | Number of unique orders           |
| **Monetary** | Total amount spent (£)             |

### Step 4 — Log Transformation & Feature Scaling
- **Log1p transformation** to reduce right-skewness in Frequency & Monetary
- Before vs. After comparison visualisation
- **StandardScaler** normalisation (μ=0, σ=1)

### Step 5 — K-Means Clustering
- **4-metric evaluation**: Elbow (WCSS), Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index
- K=2 to K=10 evaluated; K=4 selected for business interpretability
- Per-cluster silhouette visualisation

### Step 6 — DBSCAN Clustering
- **K-distance graph** for automated eps parameter selection (not guesswork)
- Density-based clustering with noise/outlier detection

### Step 7 — Hierarchical (Agglomerative) Clustering
- Ward linkage dendrogram (sampled 200 customers)
- 4-cluster agglomerative model

### Step 8 — Gaussian Mixture Model (GMM)
- **BIC/AIC** model selection for optimal K
- Probabilistic soft clustering with membership confidence
- Point size = membership probability visualisation

### Step 9 — PCA Visualisation
- **2-component PCA** — 93.9% variance explained
- PCA biplot with feature loading vectors
- Side-by-side PCA projection for K-Means, Hierarchical, and GMM

### Step 10 — Customer Profiling
- Radar chart, box plots, pair plot, pie chart
- Revenue contribution per segment
- **Cluster characteristics heatmap** (normalised scores)

### Step 11 — Method Comparison
- Side-by-side scatter (4 methods)
- **Multi-metric bar chart**: Silhouette, Davies-Bouldin, Calinski-Harabasz

### Step 12 — 3D Visualisation
- 3D scatter of Recency × Frequency × Monetary

### Step 13 — Business Insights
- Actionable recommendations per segment
- Final summary statistics

## 📊 Results (Real UCI Data)

| Segment | Count | Avg Monetary (£) | Avg Frequency | Avg Recency (days) |
|---------|-------|-------------------|---------------|---------------------|
| 💤 Low-Value | 1,617 | 351 | 1.3 | 183 |
| 🔄 Mid-Value | 840 | 544 | 2.1 | 18 |
| ⭐ High-Value | 1,176 | 1,820 | 4.1 | 70 |
| 👑 VIP / Champions | 705 | 8,151 | 13.8 | 12 |

### Clustering Performance
| Method | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|--------|-------------|-----------------|---------------------|
| **K-Means (K=4)** | **0.337** | **1.012** | **3,329** |
| Hierarchical | 0.242 | 1.120 | 2,615 |
| GMM (K=4) | 0.173 | 1.721 | 2,151 |

### Business Recommendations

| Segment | Strategy |
|---------|----------|
| 👑 VIP | Loyalty programs, early access, personal account managers |
| ⭐ High-Value | Upselling, cross-selling, push to VIP tier |
| 🔄 Mid-Value | Re-engagement campaigns, bundle deals |
| 💤 Low-Value | Win-back campaigns, feedback surveys, cost-effective retention |

## 🖥️ Interactive Dashboard

The Streamlit dashboard (`dashboard.py`) provides:
- **Real-time cluster tuning** — change method (K-Means/Hierarchical/GMM) and K
- **PCA biplot** with interactive feature loadings
- **Segment profiling** — radar chart, heatmap, recommendations
- **Data explorer** — filter, sort, and download customer data

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.8+ |
| Data | pandas, numpy |
| ML | scikit-learn (K-Means, DBSCAN, Agglomerative, GMM, PCA) |
| Visualisation | matplotlib, seaborn |
| Dashboard | Streamlit |
| Statistics | scipy |
| Evaluation | Silhouette, Davies-Bouldin, Calinski-Harabasz |

## 📝 License

Academic project — DSBDA Mini Project.
