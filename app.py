"""
Interactive Streamlit Application for Customer Segmentation using K-Means Clustering.
"""
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.clustering import (
    load_data, 
    calculate_inertia, 
    fit_kmeans, 
    predict_cluster, 
    get_cluster_profiles
)
from src.visualize import plot_elbow, plot_clusters, PALETTE

# Configure Streamlit page layout and title
st.set_page_config(
    page_title="Customer Segmentation using K-Means Clustering",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling and rich aesthetics
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #f8fafc;
    }
    /* Gradient Header Title */
    .hero-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #475569;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }
    /* Persona prediction badge card */
    .prediction-card {
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
        border-left: 6px solid #3b82f6;
        padding: 1.25rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-top: 1rem;
        margin-bottom: 1.5rem;
    }
    .cluster-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.95rem;
        color: #ffffff;
        margin-top: 0.5rem;
    }
    /* Metric cards styling */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_processed_data(k_val: int = 5):
    """Load dataset, run clustering pipeline, and return cached artifacts."""
    data_path = "data/Mall_Customers.csv"
    if not os.path.exists(data_path):
        from data.get_data import ensure_dataset_exists
        ensure_dataset_exists(data_path)
        
    df, X = load_data(data_path)
    inertias = calculate_inertia(X, max_k=10)
    model, labels = fit_kmeans(X, k=k_val)
    profiles = get_cluster_profiles(df, labels, model)
    return df, X, inertias, model, labels, profiles

# Header Section
st.markdown('<div class="hero-header">🛍️ Customer Segmentation using K-Means Clustering</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Customer segmentation using the Mall Customers dataset and K-Means clustering.</div>', unsafe_allow_html=True)

# Sidebar - Configuration and Real-time Persona Prediction
st.sidebar.markdown("## ⚙️ Model Settings")
selected_k = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=8, value=5, step=1, help="Choose the number of customer segments.")

# Load cached clustering artifacts
df, X, inertias, model, labels, profiles = get_processed_data(selected_k)

st.sidebar.markdown("---")
st.sidebar.markdown("## 🎯 Interactive Persona Simulator")
st.sidebar.write("Input custom customer metrics to instantly classify their segment:")

input_income = st.sidebar.slider("Annual Income (k$)", min_value=10, max_value=150, value=65, step=1)
input_spend = st.sidebar.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50, step=1)

# Real-time cluster prediction
predicted_cluster = predict_cluster(model, input_income, input_spend)
persona_info = profiles[profiles["Cluster"] == predicted_cluster].iloc[0]
badge_color = PALETTE[predicted_cluster % len(PALETTE)]

st.sidebar.markdown(f"""
<div class="prediction-card">
    <div style="font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase;">Predicted Segment</div>
    <div style="font-size:1.3rem; font-weight:800; color:#0f172a; margin-top:0.2rem;">Cluster {predicted_cluster}</div>
    <div class="cluster-badge" style="background-color: {badge_color};">{persona_info['Persona']}</div>
    <hr style="margin: 0.8rem 0; border: none; border-top: 1px solid #e2e8f0;">
    <div style="font-size:0.85rem; color:#334155;">
        <b>Segment Size:</b> {persona_info['Customer Count']} shoppers ({persona_info['Percentage (%)']}%)<br>
        <b>Centroid:</b> ${persona_info['Mean Annual Income (k$)']}k income / {persona_info['Mean Spending Score']} spend
    </div>
</div>
""", unsafe_allow_html=True)

# Top KPI Overview
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Shoppers Analyzed", f"{len(df):,}")
col2.metric("Active Segments (k)", selected_k)
col3.metric("Avg Annual Income", f"${df['Annual Income (k$)'].mean():.1f}k")
col4.metric("Avg Spending Score", f"{df['Spending Score (1-100)'].mean():.1f}")

st.markdown("---")

# Main Content Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Cluster Visualizer", 
    "📝 Segment Persona Profiles", 
    "📈 Elbow Method Validation", 
    "📂 Dataset Inspector"
])

with tab1:
    st.subheader("Interactive 2D Customer Segmentation Map")
    st.write("Customers plotted across Annual Income vs. Spending Score. Large cross markers denote cluster centroids.")
    fig_clusters = plot_clusters(X, labels, model.cluster_centers_, profiles)
    st.pyplot(fig_clusters)

with tab2:
    st.subheader("Customer Segment Persona Profiles")
    st.write("Summary statistics and persona classifications across all identified customer segments:")
    
    # Styled table
    display_cols = ["Cluster", "Persona", "Customer Count", "Percentage (%)", "Mean Annual Income (k$)", "Mean Spending Score", "Centroid (Income, Spend)"]
    st.dataframe(
        profiles[display_cols].style.format({
            "Percentage (%)": "{:.1f}%",
            "Mean Annual Income (k$)": "${:.1f}k",
            "Mean Spending Score": "{:.1f}"
        }),
        width="stretch",
        hide_index=True
    )

with tab3:
    st.subheader("Model Validation: The Elbow Method")
    st.write("We evaluate the Within-Cluster Sum of Squares (Inertia) across values of $k$ from 1 to 10. The sharp bend ('elbow') indicates optimal balance between cluster compactness and model simplicity.")
    fig_elbow = plot_elbow(inertias, optimal_k=5)
    st.pyplot(fig_elbow)

with tab4:
    st.subheader("Raw Demographics & Features")
    st.dataframe(df, width="stretch")
    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().T, width="stretch")
