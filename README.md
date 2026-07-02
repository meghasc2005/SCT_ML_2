# Customer Segmentation using K-Means Clustering

## Project Overview
This repository provides an end-to-end Python machine learning project implementing unsupervised **K-Means Clustering** to segment retail customers based on **Annual Income** and **Spending Score**. Customer segmentation enables businesses to understand distinct shopper behaviors, optimize marketing strategies, and deliver personalized customer experiences.

## Features
- **Automated Data Ingestion**: Built-in utility to load and verify dataset integrity.
- **Optimal Cluster Discovery**: Implementation of the **Elbow Method** (plotting within-cluster sum of squares inertia vs. $k$) to scientifically determine the optimal number of segments ($k=5$).
- **K-Means Model Training**: Scikit-learn K-Means clustering pipeline with clean abstraction and reproducibility.
- **Visual Analytics**: High-resolution 2D customer segmentation scatter plots with highlighted cluster centroids and clear legends.
- **Persona Profiling**: Comprehensive statistical profiling of each customer segment with actionable behavioral personas.
- **Interactive Streamlit GUI**: A modern web dashboard allowing users to explore visual clusters, review summary metrics, and predict the cluster assignment of custom user inputs in real time.

## Dataset
We utilize the standard Kaggle **Mall Customers** dataset (`Mall_Customers.csv`), consisting of 200 customer profiles.
- **Features Used for Clustering**:
  - `Annual Income (k$)`: Customer's annual earnings in thousands of dollars.
  - `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and spending habits.

## Project Structure
```text
SCT_ML_2/
├── data/
│   ├── Mall_Customers.csv                # Standard 200-row Kaggle dataset
│   └── get_data.py                       # Automated downloader utility
├── notebooks/
│   └── customer_segmentation_analysis.ipynb # Complete Jupyter Notebook walkthrough
├── src/
│   ├── __init__.py
│   ├── clustering.py                     # Data loading, elbow method & KMeans logic
│   └── visualize.py                      # Matplotlib/Seaborn plot generators
├── app.py                                # Interactive Streamlit GUI dashboard
├── requirements.txt                      # Project dependencies
└── README.md                             # Project documentation
```

## Installation
1. Clone the repository and navigate into the project directory:
   ```bash
   git clone <repository-url>
   cd SCT_ML_2
   ```
2. Create and activate a Python virtual environment (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Streamlit App
Launch the interactive Streamlit web dashboard locally:
```bash
streamlit run app.py
```
Open the provided URL (typically `http://localhost:8501`) in your web browser to view interactive cluster maps, inspect data statistics, and simulate customer classifications.

## Results
Using the **Elbow Method**, we determined that **$k = 5$** provides the optimal clustering structure. The resulting customer personas are:

| Cluster | Behavioral Persona | Mean Income (k$) | Mean Spending Score | Segment Description |
| :---: | :--- | :---: | :---: | :--- |
| **Cluster 0** | **Moderate Income, Moderate Spend (Standard / Regulars)** | $55.3k | 49.6 | Consistent average earners and moderate spenders forming the core retail base. |
| **Cluster 1** | **High Income, High Spend (Target / Champions)** | $86.5k | 82.1 | Premium high-earning shoppers who actively spend high amounts. |
| **Cluster 2** | **Low Income, High Spend (Impulsive / Spenders)** | $25.7k | 79.3 | Lower-income customers who exhibit high spending behavior. |
| **Cluster 3** | **High Income, Low Spend (Careful / Savers)** | $88.2k | 17.1 | High earners who spend carefully and selectively. |
| **Cluster 4** | **Low Income, Low Spend (Conservative / Practical)** | $26.3k | 20.9 | Budget-conscious shoppers prioritizing essential savings. |

## Technologies Used
- **Python 3**: Core programming language
- **Scikit-Learn**: Machine learning (`KMeans` clustering)
- **Pandas & NumPy**: Data wrangling and vector operations
- **Matplotlib & Seaborn**: Data visualization and aesthetic plotting
- **Streamlit**: Web GUI development
- **Jupyter**: Interactive exploratory analysis

## Future Improvements
- **Multi-dimensional Clustering**: Incorporate demographic features such as `Age` and `Gender` using hierarchical clustering or 3D visual plotting.
- **Silhouette Analysis**: Implement silhouette coefficient scoring as a complementary metric to the Elbow Method for automated $k$ selection.
- **Model Export**: Serialize the trained KMeans pipeline using `joblib` for production deployment and REST API integrations.
