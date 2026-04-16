"""
================================================================================
  DSBDA Mini Project — Interactive Customer Segmentation Dashboard
================================================================================
  Run with: streamlit run dashboard.py
================================================================================
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
)
from sklearn.decomposition import PCA

# ──────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS for premium look
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric { background: linear-gradient(135deg, #1a1f2e 0%, #2d3548 100%);
                border-radius: 12px; padding: 16px; border: 1px solid #3a4358; }
    .segment-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #252d3d 100%);
        border-radius: 16px; padding: 20px; margin: 10px 0;
        border-left: 4px solid; box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .card-vip { border-color: #FFA726; }
    .card-high { border-color: #66BB6A; }
    .card-mid { border-color: #42A5F5; }
    .card-low { border-color: #EF5350; }
    h1 { text-align: center; }
    .plot-container { background: #1a1f2e; border-radius: 12px; padding: 10px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process_data():
    """Load the clustered RFM data from the pipeline output."""
    rfm_path = "outputs/rfm_clustered.csv"
    summary_path = "outputs/cluster_summary.csv"

    if not os.path.exists(rfm_path):
        st.error("⚠️ Run `python customer_segmentation.py` first to generate data!")
        st.stop()

    rfm = pd.read_csv(rfm_path, index_col=0)
    summary = pd.read_csv(summary_path, index_col=0)
    return rfm, summary


@st.cache_data
def compute_clustering(rfm, n_clusters, method):
    """Recompute clustering with user-selected parameters."""
    rfm_features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    rfm_log = rfm_features.copy()
    rfm_log["Recency"] = np.log1p(rfm_log["Recency"])
    rfm_log["Frequency"] = np.log1p(rfm_log["Frequency"])
    rfm_log["Monetary"] = np.log1p(rfm_log["Monetary"])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm_log)

    if method == "K-Means":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
    elif method == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = model.fit_predict(scaled)
    elif method == "GMM":
        model = GaussianMixture(n_components=n_clusters, random_state=42)
        labels = model.fit_predict(scaled)
    else:
        labels = rfm["KMeans_Cluster"].values

    return labels, scaled


# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("# 🎯 Customer Segmentation Dashboard")
    st.markdown(
        "<p style='text-align:center; color:#888; font-size:1.1em;'>"
        "DSBDA Mini Project — Interactive Clustering Analysis</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    rfm, summary = load_and_process_data()

    # ── Sidebar Controls ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Controls")

        method = st.selectbox(
            "Clustering Method",
            ["K-Means", "Hierarchical", "GMM"],
            index=0,
        )

        n_clusters = st.slider(
            "Number of Clusters",
            min_value=2, max_value=8, value=4,
        )

        st.markdown("---")
        st.markdown("### 📊 Dataset Info")
        st.metric("Total Customers", f"{len(rfm):,}")
        st.metric("Total Revenue", f"£{rfm['Monetary'].sum():,.0f}")
        st.metric("Avg Order Value", f"£{rfm['Monetary'].mean():,.2f}")

        st.markdown("---")
        st.markdown(
            "<p style='color:#888; font-size:0.85em;'>"
            "Built for DSBDA Mini Project<br>"
            "Customer Segmentation Using Clustering</p>",
            unsafe_allow_html=True,
        )

    # ── Recompute Clustering ─────────────────────────────────────────────────
    labels, scaled = compute_clustering(rfm, n_clusters, method)
    rfm_display = rfm.copy()
    rfm_display["Cluster"] = labels

    # ── KPI Cards ────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    sil = silhouette_score(scaled, labels)
    db = davies_bouldin_score(scaled, labels)
    ch = calinski_harabasz_score(scaled, labels)

    col1.metric("🎯 Clusters", n_clusters)
    col2.metric("📈 Silhouette Score", f"{sil:.4f}")
    col3.metric("📉 Davies-Bouldin", f"{db:.4f}")
    col4.metric("📊 Calinski-Harabasz", f"{ch:.0f}")

    st.markdown("---")

    # ── Tab Layout ───────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Cluster Overview",
        "🔍 PCA Visualisation",
        "📈 RFM Distributions",
        "🏷️ Segment Profiles",
        "📋 Data Explorer",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # Tab 1: Cluster Overview
    # ══════════════════════════════════════════════════════════════════════════
    with tab1:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("### Frequency vs Monetary")
            fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(
                rfm_display["Frequency"], rfm_display["Monetary"],
                c=rfm_display["Cluster"], cmap="Set2", alpha=0.6,
                s=30, edgecolors="white", linewidth=0.3,
            )
            ax.set_xlabel("Frequency (# orders)")
            ax.set_ylabel("Monetary (£)")
            ax.set_title(f"{method} Clusters", fontweight="bold")
            plt.colorbar(scatter, ax=ax, label="Cluster")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_right:
            st.markdown("### Recency vs Monetary")
            fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(
                rfm_display["Recency"], rfm_display["Monetary"],
                c=rfm_display["Cluster"], cmap="Set2", alpha=0.6,
                s=30, edgecolors="white", linewidth=0.3,
            )
            ax.set_xlabel("Recency (days)")
            ax.set_ylabel("Monetary (£)")
            ax.set_title(f"{method} Clusters", fontweight="bold")
            plt.colorbar(scatter, ax=ax, label="Cluster")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Cluster size distribution
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("### Segment Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            counts = pd.Series(labels).value_counts().sort_index()
            colors_pie = plt.cm.Set2(np.linspace(0, 0.8, n_clusters))
            ax.pie(counts.values, labels=[f"Cluster {i}" for i in counts.index],
                   autopct="%1.1f%%", colors=colors_pie, startangle=90,
                   explode=[0.03] * len(counts), shadow=True,
                   textprops={"fontsize": 11})
            ax.set_title("Customer Segment Distribution", fontweight="bold")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_b:
            st.markdown("### Revenue by Cluster")
            fig, ax = plt.subplots(figsize=(8, 6))
            rev = rfm_display.groupby("Cluster")["Monetary"].sum()
            rev_pct = (rev / rev.sum() * 100).round(1)
            bars = ax.bar(
                [f"C{i}" for i in rev.index], rev_pct.values,
                color=plt.cm.Set2(np.linspace(0, 0.8, len(rev))),
                edgecolor="white",
            )
            for bar, pct in zip(bars, rev_pct.values):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5, f"{pct}%",
                        ha="center", fontweight="bold")
            ax.set_title("Revenue Contribution (%)", fontweight="bold")
            ax.set_ylabel("% of Total Revenue")
            st.pyplot(fig, use_container_width=True)
            plt.close()

    # ══════════════════════════════════════════════════════════════════════════
    # Tab 2: PCA Visualisation
    # ══════════════════════════════════════════════════════════════════════════
    with tab2:
        pca = PCA(n_components=2, random_state=42)
        rfm_pca = pca.fit_transform(scaled)

        col_l, col_r = st.columns([2, 1])

        with col_l:
            st.markdown("### PCA Biplot")
            fig, ax = plt.subplots(figsize=(10, 8))
            scatter = ax.scatter(
                rfm_pca[:, 0], rfm_pca[:, 1],
                c=labels, cmap="Set2", alpha=0.5, s=25,
                edgecolors="white", linewidth=0.3,
            )

            feature_names = ["Recency", "Frequency", "Monetary"]
            arrow_colors = ["#EF5350", "#42A5F5", "#66BB6A"]
            scale = 3.0
            for j, (name, color) in enumerate(zip(feature_names, arrow_colors)):
                ax.annotate(
                    name,
                    xy=(pca.components_[0, j] * scale,
                        pca.components_[1, j] * scale),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.5),
                    fontsize=12, fontweight="bold", color=color,
                )

            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
            ax.set_title("PCA Biplot with Feature Loadings", fontweight="bold")
            plt.colorbar(scatter, ax=ax, label="Cluster")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_r:
            st.markdown("### PCA Details")

            ev1 = pca.explained_variance_ratio_[0] * 100
            ev2 = pca.explained_variance_ratio_[1] * 100
            st.metric("PC1 Variance", f"{ev1:.1f}%")
            st.metric("PC2 Variance", f"{ev2:.1f}%")
            st.metric("Total Explained", f"{ev1+ev2:.1f}%")

            st.markdown("#### Component Loadings")
            loadings = pd.DataFrame(
                pca.components_.T,
                columns=["PC1", "PC2"],
                index=["Recency", "Frequency", "Monetary"],
            ).round(3)
            st.dataframe(loadings, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # Tab 3: RFM Distributions
    # ══════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("### RFM Feature Distributions by Cluster")

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for i, col in enumerate(["Recency", "Frequency", "Monetary"]):
            data_clipped = rfm_display[[col, "Cluster"]].copy()
            data_clipped[col] = data_clipped[col].clip(
                upper=data_clipped[col].quantile(0.95)
            )
            sns.boxplot(x="Cluster", y=col, data=data_clipped,
                        palette="Set2", ax=axes[i])
            axes[i].set_title(f"{col} by Cluster", fontweight="bold")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("### Pair Plot")
        pair_df = rfm_display[["Recency", "Frequency", "Monetary", "Cluster"]].copy()
        pair_df["Recency"] = pair_df["Recency"].clip(upper=pair_df["Recency"].quantile(0.95))
        pair_df["Frequency"] = pair_df["Frequency"].clip(upper=pair_df["Frequency"].quantile(0.95))
        pair_df["Monetary"] = pair_df["Monetary"].clip(upper=pair_df["Monetary"].quantile(0.95))
        pair_df["Cluster"] = pair_df["Cluster"].astype(str)

        g = sns.pairplot(pair_df, hue="Cluster", palette="Set2",
                         diag_kind="kde", plot_kws={"alpha": 0.4, "s": 15},
                         height=2.5)
        st.pyplot(g.figure, use_container_width=True)
        plt.close()

    # ══════════════════════════════════════════════════════════════════════════
    # Tab 4: Segment Profiles
    # ══════════════════════════════════════════════════════════════════════════
    with tab4:
        cluster_stats = rfm_display.groupby("Cluster").agg(
            Count=("Recency", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
        ).round(2).sort_values("Avg_Monetary")

        segment_labels = ["💤 Low-Value", "🔄 Mid-Value", "⭐ High-Value",
                          "👑 VIP / Champions"]
        if len(cluster_stats) <= 4:
            cluster_stats["Segment"] = segment_labels[:len(cluster_stats)]
        else:
            cluster_stats["Segment"] = [f"Segment {i}" for i in range(len(cluster_stats))]

        st.markdown("### Segment Summary Table")
        st.dataframe(cluster_stats, use_container_width=True)

        # Radar chart
        col_radar, col_heat = st.columns(2)

        with col_radar:
            st.markdown("### Radar Chart")
            norm_rfm = rfm_display[["Recency", "Frequency", "Monetary", "Cluster"]].copy()
            for col in ["Recency", "Frequency", "Monetary"]:
                norm_rfm[col] = (norm_rfm[col] - norm_rfm[col].min()) / \
                                (norm_rfm[col].max() - norm_rfm[col].min())
            norm_rfm["Recency"] = 1 - norm_rfm["Recency"]

            cluster_means = norm_rfm.groupby("Cluster")[
                ["Recency", "Frequency", "Monetary"]
            ].mean()

            categories = ["Recency\n(recent=high)", "Frequency", "Monetary"]
            N = len(categories)
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]

            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
            radar_colors = ["#EF5350", "#42A5F5", "#66BB6A", "#FFA726",
                            "#AB47BC", "#26A69A", "#FF7043", "#78909C"]

            for i, (idx, row) in enumerate(cluster_means.iterrows()):
                values = row.values.tolist() + row.values.tolist()[:1]
                ax.plot(angles, values, "o-", linewidth=2,
                        color=radar_colors[i % len(radar_colors)],
                        label=f"C{idx}", markersize=5)
                ax.fill(angles, values, alpha=0.1,
                        color=radar_colors[i % len(radar_colors)])

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, fontsize=9, fontweight="bold")
            ax.set_ylim(0, 1)
            ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
            ax.set_title("Segment Profiles", fontweight="bold", pad=15)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_heat:
            st.markdown("### Cluster Heatmap")
            heat_data = cluster_stats[["Avg_Recency", "Avg_Frequency", "Avg_Monetary"]].copy()
            heat_data.index = cluster_stats["Segment"].values
            heat_data.columns = ["Recency", "Frequency", "Monetary"]

            heat_norm = heat_data.copy()
            for col in heat_norm.columns:
                rng = heat_norm[col].max() - heat_norm[col].min()
                if rng > 0:
                    heat_norm[col] = (heat_norm[col] - heat_norm[col].min()) / rng
            heat_norm["Recency"] = 1 - heat_norm["Recency"]

            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(heat_norm, annot=heat_data.round(1).values, fmt="",
                        cmap="RdYlGn", linewidths=2, ax=ax, vmin=0, vmax=1)
            ax.set_title("Cluster Characteristics", fontweight="bold")
            ax.set_ylabel("")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Business recommendations
        st.markdown("---")
        st.markdown("### 💡 Business Recommendations")

        rec_cols = st.columns(min(n_clusters, 4))
        recommendations = {
            "👑 VIP / Champions": (
                "card-vip",
                "• Exclusive loyalty programs\n"
                "• Early access to new products\n"
                "• Personal account managers\n"
                "• Premium support",
            ),
            "⭐ High-Value": (
                "card-high",
                "• Upselling & cross-selling\n"
                "• Targeted promotions → VIP\n"
                "• Referral incentives\n"
                "• Personalised recommendations",
            ),
            "🔄 Mid-Value": (
                "card-mid",
                "• Re-engagement campaigns\n"
                "• Bundle deals & discounts\n"
                "• Email marketing\n"
                "• Seasonal offers",
            ),
            "💤 Low-Value": (
                "card-low",
                "• Win-back campaigns\n"
                "• Feedback surveys\n"
                "• Cost-effective retention\n"
                "• Special discounts",
            ),
        }

        for i, (seg, (css_class, recs)) in enumerate(recommendations.items()):
            if i < len(rec_cols):
                with rec_cols[i]:
                    st.markdown(
                        f'<div class="segment-card {css_class}">'
                        f'<h4>{seg}</h4>'
                        f'<pre style="color:#ccc;font-size:0.9em;">{recs}</pre>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # Tab 5: Data Explorer
    # ══════════════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("### 🔍 Interactive Data Explorer")

        col_filter, col_search = st.columns(2)

        with col_filter:
            selected_clusters = st.multiselect(
                "Filter by Cluster",
                options=sorted(rfm_display["Cluster"].unique()),
                default=sorted(rfm_display["Cluster"].unique()),
            )

        with col_search:
            monetary_range = st.slider(
                "Monetary Range (£)",
                min_value=0,
                max_value=int(rfm_display["Monetary"].max()),
                value=(0, int(rfm_display["Monetary"].max())),
            )

        filtered = rfm_display[
            (rfm_display["Cluster"].isin(selected_clusters)) &
            (rfm_display["Monetary"] >= monetary_range[0]) &
            (rfm_display["Monetary"] <= monetary_range[1])
        ]

        st.markdown(f"**Showing {len(filtered):,} of {len(rfm_display):,} customers**")
        st.dataframe(
            filtered[["Recency", "Frequency", "Monetary", "Cluster"]]
            .sort_values("Monetary", ascending=False)
            .head(500),
            use_container_width=True,
            height=400,
        )

        # Download button
        csv = filtered.to_csv()
        st.download_button(
            label="📥 Download Filtered Data (CSV)",
            data=csv,
            file_name="customer_segments.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
