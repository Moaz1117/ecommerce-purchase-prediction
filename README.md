# E-Commerce Purchase Prediction & Behavior Mining

An end-to-end Data Mining and Machine Learning analytics system built on the **UCI Online Shoppers Purchasing Intention Dataset**. The project combines exploratory data analysis, leakage-safe preprocessing, domain-driven feature engineering, supervised purchase prediction, unsupervised K-Means session segmentation, and an interactive multi-page **Streamlit** web application.

---

## 1. Project Overview & Objectives

- **Analyze Online Shopping Sessions:** Investigate browsing duration, page types, exit/bounce behavior, seasonality, visitor types, and traffic channels across `12,330` e-commerce sessions.
- **Predict Purchase Intention (`Revenue`):** Train, tune, and evaluate supervised classifiers under class imbalance (`15.47%` positive purchase rate) to identify high-intent visitors.
- **Discover Visitor Segments:** Apply K-Means clustering and PCA dimensionality reduction to uncover distinct behavioral shopper profiles and compare their conversion rates.
- **Deliver Actionable Business Insights & Live App:** Translate analytical findings into evidence-based recommendations and deploy an interactive dashboard supporting real-time single-session and batch CSV predictions.

---

## 2. Dataset Summary

- **Source:** [UCI Machine Learning Repository — Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Dimensions:** `12,330` rows (sessions) × `18` columns (`0` missing values).
- **Target Variable (`Revenue`):**
  - `False` (No Purchase): `10,422` sessions (`84.53%`)
  - `True` (Purchase): `1,908` sessions (`15.47%`)
- **Features:**
  - **Numerical (`10`):** `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
  - **Categorical / Boolean (`7`):** `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`

---

## 3. Methodology & Pipeline Architecture

1. **Exploratory Data Analysis (`src/phase2_eda.py`):** Generated `11` visualizations covering target balance, visitor types, monthly seasonality, weekday vs. weekend behavior, `PageValues`, `BounceRates` vs. `ExitRates`, product/administrative/informational browsing, correlation heatmap, and traffic/region conversion rates.
2. **Leakage-Safe Preprocessing (`src/preprocessing.py`):**
   - Audited `125` exact duplicate rows (`1.01%`, all `Revenue = False`) and retained them to preserve natural session frequency.
   - Applied a stratified `80/20` train/test split (`9,864` train / `2,466` test).
   - Built a `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerical features; `SimpleImputer` + `OneHotEncoder` for categorical features) fit strictly on training data.
3. **Feature Engineering & Selection (`src/feature_engineering.py`):**
   - Engineered `6` leakage-free session features: `TotalPagesViewed`, `TotalBrowsingDuration`, `ProductPageRatio`, `AdministrativePageRatio`, `InformationalPageRatio`, and `AverageDurationPerPage`.
   - Evaluated feature importance using **Mutual Information**, **Random Forest Feature Importance**, and **SelectKBest (ANOVA F-test)**.
4. **Supervised Classification (`src/train_models.py`):**
   - Trained and tuned **Logistic Regression (Baseline)**, **Random Forest**, and **XGBoost** using 5-fold stratified cross-validation (`RandomizedSearchCV`) and imbalance weighting (`class_weight="balanced"` / `scale_pos_weight`).
   - Selected **XGBoost Classifier** as the best model (`models/best_model.joblib`).
5. **Unsupervised Session Segmentation (`src/clustering.py`):**
   - Built a separate `StandardScaler` + `KMeans` (`K=3`) + `PCA (2D)` pipeline (`models/clustering_model.joblib`) evaluated via the Elbow Method and Silhouette Score (`0.4557` at `K=3`).
6. **Model Interpretation & Error Analysis (`src/evaluation.py`):**
   - Computed held-out test set **Permutation Importance**, analyzed False Positives (`164`) and False Negatives (`105`), and extracted `6` evidence-backed business insights.

---

## 4. Key Experimental Results

### Supervised Classification Performance (Held-Out Test Set, `n = 2,466`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.8500 | 0.5106 | 0.7592 | 0.6105 | 0.8989 | 0.6284 |
| **Random Forest Classifier** | 0.8978 | 0.6901 | 0.6178 | 0.6519 | 0.9205 | 0.7228 |
| **XGBoost Classifier (Best)** | **0.8909** | **0.6281** | **0.7251** | **0.6731** | **0.9308** | **0.7416** |

### Unsupervised Visitor Segments (`K-Means, K = 3`)

| Cluster | Behavioral Segment | Sessions | Share (%) | Conversion Rate (%) | Avg `PageValues` | Avg Total Pages | Avg Duration (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Product Researchers** | 9,956 | 80.75% | 15.09% | 6.09 | 25.43 | 922.27 |
| **1** | **Casual Browsers** | 1,027 | 8.33% | 0.58% | 0.00 | 2.96 | 40.34 |
| **2** | **Engaged Shoppers** | 1,347 | 10.92% | 29.70% | 8.89 | 126.06 | 5,144.15 |

---

## 5. Repository Structure

```text
ecommerce-purchase-prediction/
├── app/
│   ├── Home.py                        # Dashboard Overview page
│   └── pages/
│       ├── 1_Purchase_Prediction.py   # Single-session interactive predictor
│       ├── 2_Visitor_Segmentation.py  # K-Means clusters & 2D PCA Explorer
│       ├── 3_Behavioral_Analytics.py  # Seasonality, traffic & feature importance
│       └── 4_Batch_Prediction.py      # CSV upload, validation & batch scoring
├── data/
│   ├── raw/                           # Official UCI dataset CSV
│   └── processed/                     # Train/test splits, profiles & metric tables
├── models/
│   ├── best_model.joblib              # Tuned end-to-end XGBoost pipeline
│   ├── clustering_model.joblib        # Separate K-Means + StandardScaler + PCA bundle
│   ├── preprocessing_pipeline.joblib  # Fitted ColumnTransformer pipeline
│   └── *.json                         # Saved model & clustering metadata
├── notebooks/
│   └── ecommerce_analysis.ipynb       # End-to-end reproducible notebook
├── reports/
│   ├── eda/                           # 11 high-resolution EDA plots
│   ├── phase7_insights.md             # Interpretation & business recommendations
│   └── phase7_insights.json           # Structured insights consumed by Streamlit
├── src/
│   ├── __init__.py
│   ├── phase1_audit.py                # Dataset loading & schema verification
│   ├── phase2_eda.py                  # EDA visualizations
│   ├── preprocessing.py               # Cleaning, stratified split & ColumnTransformer
│   ├── feature_engineering.py         # Session feature creation & selection
│   ├── train_models.py                # Model training, tuning & artifact saving
│   ├── clustering.py                  # K-Means clustering & PCA profiling
│   ├── evaluation.py                  # Permutation importance & error analysis
│   └── prediction.py                  # Shared validation & inference engine for Streamlit
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 6. Local Setup & Execution

1. **Clone the repository and navigate to the project root:**
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd ecommerce-purchase-prediction
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* **Re-run the data mining & training pipelines to regenerate all artifacts:**
   ```bash
   python src/phase1_audit.py
   python src/phase2_eda.py
   python src/preprocessing.py
   python src/feature_engineering.py
   python src/train_models.py
   python src/clustering.py
   python src/evaluation.py
   ```

5. **Launch the Streamlit web application:**
   ```bash
   streamlit run app/Home.py
   ```

---

## 7. Streamlit Cloud Deployment

1. Push all code, `requirements.txt`, `data/raw/online_shoppers_intention.csv`, `reports/`, and `models/*.joblib` artifacts to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**, and select this repository and branch (`main`).
3. Set **Main file path** to `app/Home.py` and click **Deploy**.
4. **Live Application URL:** `<insert-your-deployed-streamlit-url-here>`

---

## 8. Limitations & Future Improvements

- **Session-Level Granularity:** Sessions lack persistent user IDs and exact timestamps; future work with multi-visit logs could model cross-session shopper journeys.
- **Cost-Sensitive Threshold Optimization:** Sweeping decision thresholds against marketing/retention cost ratios can further optimize precision-recall trade-offs without retraining.
- **Probability Calibration & Drift Alerts:** Applying probability calibration (`CalibratedClassifierCV`) and automated input distribution drift warnings in batch scoring would strengthen production reliability.
