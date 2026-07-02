"""
Core clustering module for Customer Segmentation using K-Means Clustering.
"""
from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FEATURE_COLS = ["Annual Income (k$)", "Spending Score (1-100)"]

def load_data(filepath: str = "data/Mall_Customers.csv") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load customer segmentation dataset and extract clustering feature matrix X.
    
    Args:
        filepath: Path to the CSV dataset.
        
    Returns:
        df: Full customer dataframe.
        X: Feature matrix containing Annual Income and Spending Score.
    """
    df = pd.read_csv(filepath)
    for col in FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required feature column: {col}")
    X = df[FEATURE_COLS].copy()
    return df, X

def calculate_inertia(X: pd.DataFrame, max_k: int = 10, random_state: int = 42) -> Dict[int, float]:
    """
    Calculate K-Means inertia (within-cluster sum of squares) across k values for the elbow method.
    
    Args:
        X: Feature matrix.
        max_k: Maximum number of clusters to test.
        random_state: Random seed for reproducibility.
        
    Returns:
        Dictionary mapping number of clusters k to its inertia value.
    """
    inertias = {}
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        kmeans.fit(X)
        inertias[k] = kmeans.inertia_
    return inertias

def fit_kmeans(X: pd.DataFrame, k: int = 5, random_state: int = 42) -> Tuple[KMeans, np.ndarray]:
    """
    Fit K-Means clustering model with the specified number of clusters k.
    
    Args:
        X: Feature matrix.
        k: Number of clusters.
        random_state: Random seed.
        
    Returns:
        model: Fitted scikit-learn KMeans object.
        labels: Array of cluster assignments for each sample.
    """
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    return model, labels

def predict_cluster(model: KMeans, income: float, spending_score: float) -> int:
    """
    Predict the customer segment cluster for new input values.
    
    Args:
        model: Fitted KMeans model.
        income: Annual Income in k$.
        spending_score: Spending Score (1-100).
        
    Returns:
        Cluster label index (int).
    """
    features = np.array([[income, spending_score]])
    return int(model.predict(features)[0])

def generate_persona_name(income_mean: float, spend_mean: float) -> str:
    """
    Dynamically assign a meaningful behavioral persona based on mean income and spending score.
    """
    if income_mean < 45:
        inc_label = "Low Income"
    elif income_mean > 70:
        inc_label = "High Income"
    else:
        inc_label = "Moderate Income"
        
    if spend_mean < 35:
        spend_label = "Low Spend"
    elif spend_mean > 65:
        spend_label = "High Spend"
    else:
        spend_label = "Moderate Spend"
        
    # Assign evocative retail persona
    if inc_label == "High Income" and spend_label == "High Spend":
        persona = "Target / Champions"
    elif inc_label == "High Income" and spend_label == "Low Spend":
        persona = "Careful / Savers"
    elif inc_label == "Low Income" and spend_label == "High Spend":
        persona = "Impulsive / Spenders"
    elif inc_label == "Low Income" and spend_label == "Low Spend":
        persona = "Conservative / Practical"
    elif inc_label == "Moderate Income" and spend_label == "Moderate Spend":
        persona = "Standard / Regulars"
    else:
        persona = f"{inc_label}, {spend_label}"
        
    return f"{inc_label}, {spend_label} ({persona})"

def get_cluster_profiles(df: pd.DataFrame, labels: np.ndarray, model: KMeans) -> pd.DataFrame:
    """
    Generate detailed summary profiles for each customer segment.
    
    Args:
        df: Full dataframe or feature matrix.
        labels: Cluster assignment labels.
        model: Fitted KMeans model.
        
    Returns:
        pd.DataFrame summarizing segment characteristics and persona names.
    """
    df_temp = df.copy()
    df_temp["Cluster"] = labels
    
    profiles = []
    for k_idx in range(model.n_clusters):
        cluster_data = df_temp[df_temp["Cluster"] == k_idx]
        count = len(cluster_data)
        percentage = (count / len(df_temp)) * 100
        mean_inc = cluster_data["Annual Income (k$)"].mean()
        mean_spend = cluster_data["Spending Score (1-100)"].mean()
        std_inc = cluster_data["Annual Income (k$)"].std()
        std_spend = cluster_data["Spending Score (1-100)"].std()
        
        persona = generate_persona_name(mean_inc, mean_spend)
        
        profiles.append({
            "Cluster": k_idx,
            "Persona": persona,
            "Customer Count": count,
            "Percentage (%)": round(percentage, 1),
            "Mean Annual Income (k$)": round(mean_inc, 1),
            "Mean Spending Score": round(mean_spend, 1),
            "Centroid (Income, Spend)": f"({round(model.cluster_centers_[k_idx][0], 1)}, {round(model.cluster_centers_[k_idx][1], 1)})"
        })
        
    profile_df = pd.DataFrame(profiles)
    return profile_df
