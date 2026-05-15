# Predicting Customer Reorder Behavior
### An Ensemble Machine Learning Approach to Next-Basket Recommendation

**CSCI 4930 – Machine Learning | University of Colorado Denver**  
**Author: Malsawm Dawngliana Pachuau**

---

## Overview

This project predicts which previously purchased products a customer will reorder in their next grocery order, using the [Instacart Market Basket Analysis dataset](https://www.kaggle.com/c/instacart-market-basket-analysis/data) (~3.4 million orders, 200k+ users, 50k products).

It is a **multi-label binary classification** problem optimized for **F1-score**, with a key focus on:
- Temporal feature engineering (reorder cycles, recency, streaks)
- Weighted ensemble of XGBoost + LightGBM + Random Forest + Logistic Regression
- F1 threshold optimization (target 0.18–0.22)
- Fairness analysis across user segments (low / medium / high frequency shoppers)

---

## Project Structure

```
Project_nextbasket/
├── data/                        # Place Instacart CSV files here
├── src/
│   ├── __init__.py
│   ├── data_prep.py             # Data loading, splits, label construction
│   ├── eda.py                   # Exploratory data analysis + visualizations
│   ├── features.py              # Feature engineering (37 features)
│   ├── models.py                # Model training (LR, RF, XGBoost, LightGBM)
│   ├── ensemble.py              # Weighted ensemble + threshold optimization
│   └── evaluate.py             # Metrics, fairness analysis, plots, reports
├── outputs/
│   ├── figures/                 # All saved plots (EDA, evaluation, fairness)
│   ├── models/                  # Saved model files (.pkl)
│   ├── reports/                 # Plain-text evaluation report
│   └── cache/                   # Cached feature matrices (speeds up re-runs)
├── main.py                      # Full pipeline orchestration
└── README.md
```

---

## Setup

### 1. Install dependencies

Install all required packages with one command:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm scipy matplotlib joblib
```

Required packages and what they do:

| Package | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| numpy | Numerical computations |
| scikit-learn | Logistic Regression, Random Forest, metrics |
| xgboost | XGBoost model |
| lightgbm | LightGBM model |
| scipy | Nelder-Mead ensemble weight optimization |
| matplotlib | All plots and visualizations |
| joblib | Saving and loading trained models |

> Python 3.10 or higher is required.

### 2. Download the Instacart dataset

1. Go to https://www.kaggle.com/c/instacart-market-basket-analysis/data
2. Download and unzip into the `data/` folder.

You should have exactly these six files:

```
data/
├── orders.csv
├── order_products__prior.csv
├── order_products__train.csv
├── products.csv
├── aisles.csv
└── departments.csv
```

---

## Running the Pipeline

Open a terminal, navigate to the project folder and run:

### Full run (EDA + training + evaluation):
```bash
python main.py
```

### EDA only:
```bash
python main.py --eda
```

### Feature engineering + model training only:
```bash
python main.py --train
```

### Evaluation using saved models (skips training):
```bash
python main.py --eval
```

> **Note:** Feature engineering takes approximately 20–40 minutes on the full dataset. After the first run, features are cached in `outputs/cache/` so subsequent runs load instantly.

---

## Features Engineered (37 total)

| Category | Count | Examples |
|---|---|---|
| User-level | 16 | total orders, avg basket size, reorder rate, preferred hour/dow, days between orders |
| Product-level | 8 | global reorder probability, avg cart position, unique users, dept/aisle reorder rates |
| User-product interaction | 13 | times purchased, days since last purchase, order streak, recency, personal reorder rate, buy ratio |

---

## Models

| Model | Role | Notes |
|---|---|---|
| Logistic Regression | Baseline | Simple, interpretable, linear boundary |
| Random Forest | Baseline | 300 trees, non-linear, parallel |
| XGBoost | Ensemble member | Sequential boosting, 1000 trees |
| LightGBM | Primary model | Leaf-wise boosting, stopped at 3 trees |
| Weighted Ensemble | Final predictions | Weights learned via Nelder-Mead optimization |

Ensemble weights are learned by optimizing F1 on the validation set using Nelder-Mead optimization (20 random restarts).  
The prediction threshold is grid-searched across 300 values in [0.10, 0.40] to maximize F1.

---

## Actual Results

| Model | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.2351 | 0.1340 | 0.9583 | 0.8258 |
| Random Forest | 0.2431 | 0.1393 | 0.9547 | 0.8324 |
| XGBoost | 0.2492 | 0.1434 | 0.9501 | 0.8352 |
| LightGBM | 0.4260 | 0.4118 | 0.4412 | 0.8267 |
| **Ensemble** | **0.4318** | **0.3720** | **0.5144** | **0.8283** |

**Best threshold:** 0.2003  
**Learned ensemble weights:** LightGBM=0.983, XGBoost=0.013, RF=0.002, LR=0.001

---

## Evaluation Targets

| Metric | Target | Achieved |
|---|---|---|
| Ensemble F1 | > 0.40 | 0.4318 ✅ |
| ROC-AUC | > 0.80 | 0.8283 ✅ |
| Threshold | 0.18–0.22 | 0.2003 ✅ |

---

## Fairness Analysis

Users are segmented by prior order count:
- **low_freq**: < 5 orders
- **med_freq**: 5–15 orders
- **high_freq**: > 15 orders

| Segment | Users | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| low_freq | 3,855 | 0.4278 | 0.3600 | 0.5269 | 0.7518 |
| med_freq | 5,103 | 0.4279 | 0.3634 | 0.5203 | 0.7977 |
| high_freq | 4,161 | 0.4374 | 0.3867 | 0.5034 | 0.8521 |

F1 scores are nearly identical across all segments (0.428–0.437), confirming the model does not significantly disadvantage new or casual customers.

---

## Outputs

After a full run, the following are generated automatically:

**Figures (`outputs/figures/`):**
- `eda_order_frequency.png` — distribution of order counts per user
- `eda_basket_size.png` — basket size distribution
- `eda_order_timing.png` — orders by day of week and hour of day
- `eda_reorder_by_dept.png` — reorder rates per department
- `eda_days_between_orders.png` — inter-order timing distribution
- `threshold_curve_ensemble.png` — F1/precision/recall vs threshold
- `model_comparison.png` — side-by-side bar chart of all models
- `feature_importance.png` — top-25 LightGBM feature importances
- `fairness_by_segment.png` — performance breakdown by user segment

**Report (`outputs/reports/evaluation_report.txt`):**  
Full plain-text summary of all metrics and fairness results.

**Saved Models (`outputs/models/`):**  
Trained model files: `lr.pkl`, `rf.pkl`, `xgb.pkl`, `lgb.pkl`

---

## References

- Wan et al. (2020). Addressing cold-start in recommendation with attribute-based product description.
- Rendle et al. (2010). Factorizing Personalized Markov Chains for next-basket recommendation. *WWW 2010*.
- Yu et al. (2016). A dynamic recurrent model for next basket recommendation. *SIGIR 2016*.
- Instacart Kaggle Competition (2017): https://www.kaggle.com/c/instacart-market-basket-analysis
