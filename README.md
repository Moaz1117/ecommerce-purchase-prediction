# E-Commerce Purchase Prediction & Behavior Mining

End-to-end Data Mining and Machine Learning project built on the **UCI Online Shoppers Purchasing Intention Dataset** (`12,330` sessions, `18` attributes, binary target `Revenue`).

## Project Overview
- **Dataset**: Official UCI Online Shoppers Purchasing Intention dataset (`12,330` browsing sessions; `84.53%` non-purchase and `15.47%` purchase).
- **Preprocessing & Feature Engineering**: Stratified `80/20` train/test split (`9,864` train, `2,466` test), leakage-safe `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), and session-level engineered features (`TotalPagesViewed`, `TotalBrowsingDuration`, `ProductPageRatio`, `AdministrativePageRatio`, `InformationalPageRatio`, `AverageDurationPerPage`).
- **Classification Models**: Evaluated Logistic Regression (baseline), Random Forest, and XGBoost with stratified cross-validation and imbalance handling; saved the top-performing pipeline to `models/best_model.joblib`.
- **Unsupervised Session Segmentation**: Independent K-Means clustering pipeline (`K=3`, saved to `models/clustering_model.joblib`) with 2D PCA projection and behavioral segment profiling (*Product Researchers*, *Casual Browsers*, *Engaged Shoppers*).
- **Interactive Web Application**: Multi-page Streamlit application (`app/Home.py` and `app/pages/1_`–`4_`) supporting dashboard analytics, single-session prediction, visitor segmentation, behavioral exploration, and batch CSV prediction.

## Repository Structure
- `app/`: Streamlit web application (`Home.py` and `pages/1_Purchase_Prediction.py` through `4_Batch_Prediction.py`).
- `src/`: Modular pipeline scripts (`phase1_audit.py`, `phase2_eda.py`, `preprocessing.py`, `feature_engineering.py`, `train_models.py`, `clustering.py`, `evaluation.py`, `prediction.py`).
- `models/`: Saved `.joblib` models/pipelines and JSON metadata.
- `data/`: Raw dataset (`data/raw/online_shoppers_intention.csv`) and processed outputs (`data/processed/`).
- `notebooks/`: Jupyter Notebook workflow.
- `reports/`: EDA charts, evaluation summaries, and business insights.

## Local Setup & Running the App
1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
