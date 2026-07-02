"""
Data download utility for Kaggle Mall Customers dataset.
"""
import os
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/arienugroho050396/Mall-Customer-Segmentation-Unsupervised-ML/main/Mall_Customers.csv"
ALT_DATA_URL = "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2024%20-%20K_Means/Mall_Customers.csv"

def ensure_dataset_exists(filepath: str = "data/Mall_Customers.csv") -> str:
    """Ensure that the Mall_Customers.csv dataset exists at the given filepath."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        print(f"Dataset already exists at {filepath}")
        return filepath

    print(f"Downloading dataset from mirror...")
    try:
        urllib.request.urlretrieve(DATA_URL, filepath)
        print(f"Successfully downloaded dataset to {filepath}")
    except Exception as e:
        print(f"Primary download failed ({e}), trying alternative URL...")
        urllib.request.urlretrieve(ALT_DATA_URL, filepath)
        print(f"Successfully downloaded dataset to {filepath}")
    return filepath

if __name__ == "__main__":
    ensure_dataset_exists()
