"""
Visualization module for Customer Segmentation using K-Means Clustering.
"""
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set clean aesthetic defaults
sns.set_theme(style="whitegrid", palette="deep")
PALETTE = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC949", "#AF7AA1"]

def plot_elbow(inertias: Dict[int, float], optimal_k: int = 5) -> plt.Figure:
    """
    Generate the Elbow Method plot showing Inertia vs. Number of Clusters k.
    
    Args:
        inertias: Dictionary mapping k values to inertia.
        optimal_k: Chosen optimal number of clusters to highlight.
        
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    k_vals = list(inertias.keys())
    inertia_vals = list(inertias.values())
    
    ax.plot(k_vals, inertia_vals, marker="o", linewidth=2.5, markersize=8, color="#2b5c8f", label="Inertia (WCSS)")
    
    if optimal_k in inertias:
        ax.axvline(x=optimal_k, color="#e15759", linestyle="--", linewidth=2, label=f"Optimal k = {optimal_k}")
        ax.scatter([optimal_k], [inertias[optimal_k]], color="#e15759", s=150, zorder=5)
        
    ax.set_title("Elbow Method For Optimal Number of Clusters (k)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    ax.set_xticks(k_vals)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    plt.tight_layout()
    return fig

def plot_clusters(
    X: pd.DataFrame, 
    labels: np.ndarray, 
    centroids: np.ndarray, 
    profiles: pd.DataFrame
) -> plt.Figure:
    """
    Generate a 2D scatter plot visualizing customer segments and centroids.
    
    Args:
        X: Feature matrix containing 'Annual Income (k$)' and 'Spending Score (1-100)'.
        labels: Array of cluster assignment labels.
        centroids: Coordinates of cluster centers (shape: [k, 2]).
        profiles: DataFrame containing cluster summary profiles including 'Persona'.
        
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    
    # Create mapping from cluster index to persona name
    persona_map = dict(zip(profiles["Cluster"], profiles["Persona"]))
    
    # Scatter plot for each cluster
    unique_clusters = sorted(list(set(labels)))
    for idx, k in enumerate(unique_clusters):
        mask = labels == k
        color = PALETTE[idx % len(PALETTE)]
        persona_name = persona_map.get(k, f"Cluster {k}")
        ax.scatter(
            X.loc[mask, "Annual Income (k$)"],
            X.loc[mask, "Spending Score (1-100)"],
            s=70,
            alpha=0.8,
            color=color,
            edgecolors="w",
            linewidth=0.5,
            label=f"Cluster {k}: {persona_name}"
        )
        
    # Plot centroids
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=300,
        marker="X",
        c="black",
        edgecolors="white",
        linewidths=1.5,
        label="Centroids",
        zorder=10
    )
    
    ax.set_title("Customer Segmentation using K-Means Clustering", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="white", title="Customer Segments", title_fontsize=11)
    plt.tight_layout()
    return fig
