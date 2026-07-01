# Supply Chain Late Delivery Risk Prediction using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-blue.svg?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Framework-black.svg?style=flat-square)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An end-to-end industrial machine learning pipeline built to predict fulfillment delays and optimize operational logistics using the DataCo Smart Supply Chain Dataset. By analyzing 180,519 multi-regional commercial shipment records across 53 original features, this framework applies advanced feature engineering, data leakage auditing, and a structured nine-model tournament to identify high-risk orders prior to dispatch.


## Table of Contents

* [Business Problem & Context](#business-problem--context)
* [System Architecture & Workflow Layout](#system-architecture--workflow-layout)
* [Dataset Specifications](#dataset-specifications)
* [Data Cleaning & Leakage Prevention](#data-cleaning--leakage-prevention)
* [Machine Learning Tournament Leaderboard](#machine-learning-tournament-leaderboard)
* [Champion Model Optimization & Diagnostics](#champion-model-optimization--diagnostics)
* [Project Directory Structure](#project-directory-structure)
* [Environment Setup & Installation](#environment-setup--installation)
* [Future Improvements](#future-improvements)
* [Author Info](#author-info)


## Business Problem & Context

Late deliveries drastically degrade customer satisfaction, create strict Service Level Agreement (SLA) violations, and inflate operational overhead through emergency expediting fees. In massive, multi-regional logistics operations, manually isolating which shipments are vulnerable to transit delays remains highly impractical.

This project resolves this friction by building a proactive **Binary Classification Engine**. Predicting `Late_delivery_risk` prior to packaging allows supply chain managers to optimize routing configurations, modify shipping modes dynamically, and manage customer expectations transparently to preserve long-term retention.


## System Architecture & Workflow Layout

The project structure enforces clean separations of concerns across four execution phases:



[01_Data_Understanding_EDA] ──> [02_Preprocessing_Engineering] ──> [03_Model_Tournament] ──> [04_Optimization_Explainability]
│                                 │                                │                              │
▼                                 ▼                                ▼                              ▼
• Shape & Null Audit             • Drop Leakage Features           • Train 9 Classifiers          • RandomizedSearchCV Tuning
• Multicollinearity Scan         • Label Encoding Mapping          • Extract F1 / ROC AUC         • Extract Feature Importance
• Target Base Assessment         • Stratified Train/Test Split     • Benchmark Metrics            • Export Final Production Model



## Dataset Specifications

* **Dataset Profile:** DataCo Smart Supply Chain Dataset.
* **Data Volume:** 180,519 initial enterprise records.
* **Dimensions Evaluated:** Customer Demographics, Product Profiles, Order Details, Local Market Geographies, and Shipping Specifications.
* **Target Array Configuration (`Late_delivery_risk`):**
  * `0` $\longrightarrow$ **On-Time Delivery**
  * `1` $\longrightarrow$ **Late Delivery**


## Data Cleaning & Leakage Prevention

### 1. Missing Value Remediation
Columns exhibiting unrecoverable missing percentages were completely dropped from the training arrays to prevent synthetic data distortions:
* **Product Description:** 100% missing records.
* **Order Zipcode:** 86.24% missing records.

### 2. Information Redundancy & Constants Filtering
* **Constant Fields Dropped:** `Customer Email`, `Customer Password`, and `Product Status` were omitted due to zero variance.
* **Raw Identifier Fields Dropped:** `Order Item Id`, `Customer Id`, and `Order Customer Id`.

### 3. Critical Data Leakage Controls
The following features were flagged for data leakage and meticulously dropped. Because they contain post-delivery metrics, leaving them in would cause realistic model inflation during evaluation while completely failing in live production:
* `Delivery Status`, `Days for shipping (real)`, `Shipping Date`, and `Order Status`.

### 4. Multicollinearity Duplication Audit
Pairs showing extreme linear correlation coefficient values were evaluated, retaining only one representative index:

| Original Variable Kept | Duplicate Column Excised |
| :--- | :--- |
| `Benefit per order` | `Order Profit Per Order` |
| `Category Id` | `Product Category Id` |
| `Product Card Id` | `Order Item Cardprod Id` |
| `Customer Id` | `Order Customer Id` |
| `Product Price` | `Order Item Product Price` |


## Machine Learning Tournament Leaderboard

Nine distinct classification structures were trained and tested using an 80/20 stratified split. The complete performance matrix below outlines their raw metrics:

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | **0.9067** | **0.9135** | **0.9165** | **0.9150** | **0.9056** |
| Extra Trees | 0.8941 | 0.9434 | 0.8584 | 0.8989 | 0.9656 |
| Random Forest | 0.8913 | 0.9403 | 0.8560 | 0.8962 | 0.9648 |
| XGBoost | 0.7563 | 0.8351 | 0.6923 | 0.7570 | 0.8456 |
| CatBoost | 0.7566 | 0.8525 | 0.6724 | 0.7518 | 0.8530 |
| LightGBM | 0.7110 | 0.8474 | 0.5769 | 0.6864 | 0.8007 |
| Gradient Boosting | 0.7000 | 0.8415 | 0.5578 | 0.6709 | 0.7552 |
| Logistic Regression | 0.6918 | 0.7964 | 0.5883 | 0.6767 | 0.7267 |
| AdaBoost | 0.6956 | 0.8132 | 0.5774 | 0.6753 | 0.7422 |



## Champion Model Optimization & Diagnostics

### 🏆 Selection: Unoptimized Baseline Decision Tree
While ensemble methods like Random Forest and Extra Trees demonstrated higher raw ROC-AUC curves, the **Baseline Decision Tree Classifier** achieved the strongest balance across all primary metrics, locking in a dominant **91.50% F1-Score**. 

### Post-Tournament Optimization Tuning
* **Hyperparameter Search:** Executed a structured `RandomizedSearchCV` pattern across the Decision Tree space. Although it slightly widened the ROC-AUC profile, it degraded general Accuracy, Recall, and F1 boundaries, leading us to stick with the clean baseline configuration for deployment.
* **Threshold Calibration:** Evaluations across alternative decision boundaries showed no significant improvements to the F1 baseline, as the tree leaves produced highly polarized, confident class probabilities. The production system therefore retains the default threshold of **0.50**.

### Production Classification Report

```text
              precision    recall  f1-score   support

           0       0.90      0.89      0.90     16308
           1       0.91      0.92      0.92     19796

    accuracy                           0.91     36104
   macro avg       0.91      0.91      0.91     36104
weighted avg       0.91      0.91      0.91     36104


## Environment Setup & Installation

### 1. Repository Setup

Clone the project repository to your local runtime workspace:

```bash
git clone [https://github.com/workkrishnpatel/supply-chain-late-delivery-prediction.git](https://github.com/workkrishnpatel/supply-chain-late-delivery-prediction.git)
cd supply-chain-late-delivery-prediction

```

### 2. Environment Activation

Initialize an isolated virtual workspace environment to handle dependencies cleanly:

```bash
python -m venv sc_env
source sc_env/bin/activate  # On Windows platforms use: sc_env\Scripts\activate

```

### 3. Core Package Ingestion

Install all required libraries for data manipulation, machine learning modeling, and web deployment:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost streamlit joblib matplotlib

```

### 4. Launching the Streamlit Application

Run the local presentation interface dashboard:

```bash
streamlit run app.py

```


## Future Improvements

* **API Streamlining:** Build an agile REST API backend using FastAPI to support seamless corporate integration.
* **External Variable Enrichment:** Incorporate dynamic transit metrics, such as real-time weather alerts and port congestion APIs, to capture environmental constraints.
* **Ensemble Exploration:** Evaluate advanced model stacking and calibration routines to further smooth predictive probabilities.
* **Enterprise Containerization:** Package the pipeline using Docker and establish CI/CD integration pathways for cloud deployment on AWS or Azure instances.


## Author Info

* **Author:** Krishn Patel
* **Institutional Affiliation:** Indian Institute of Technology Bombay (IIT Bombay)
* **Academic Track:** Master of Science (M.Sc.) in Mathematics
* **Core Specialization:** Advanced Topological Structures, Linear Algebra, Real Analysis, and Python Data Architectures
* **GitHub Profile:** [workkrishnpatel](https://www.google.com/search?q=https://github.com/workkrishnpatel)
* **Email Contact:** work.krishnpatel@gmail.com

