"""
models.py
Train baseline and boosting models for next-basket prediction.
Models: Logistic Regression, Random Forest, XGBoost, LightGBM.
All models handle class imbalance via scale_pos_weight / class_weight.
"""

import numpy as np
import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

BASE_DIR   = os.path.expanduser("~/Desktop/Project_nextbasket")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")


def _imbalance_ratio(y: np.ndarray) -> float:
    """Ratio of negatives to positives (for scale_pos_weight)."""
    pos = y.sum()
    neg = len(y) - pos
    return neg / max(pos, 1)


def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """Logistic Regression with L2 regularization and StandardScaler."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=0.1,
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=-1,
            random_state=42,
        ))
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Random Forest with balanced class weights."""
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
) -> xgb.XGBClassifier:
    """XGBoost with early stopping and imbalance handling."""
    spw = _imbalance_ratio(y_train)
    clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
        verbosity=1,
    )
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    return clf


def train_lightgbm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    feature_names: list[str] | None = None,
) -> lgb.LGBMClassifier:
    """LightGBM with early stopping and imbalance handling."""
    spw = _imbalance_ratio(y_train)
    clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    callbacks = [lgb.early_stopping(50, verbose=True), lgb.log_evaluation(100)]
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
        feature_name=feature_names or "auto",
    )
    return clf


def train_all(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    feature_names: list[str] | None = None,
) -> dict:
    """
    Train all four models and return them in a dict.
    Also saves each model to outputs/models/.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    models = {}

    print("\n=== Training Logistic Regression ===")
    models["lr"] = train_logistic_regression(X_train, y_train)
    joblib.dump(models["lr"], os.path.join(MODELS_DIR, "lr.pkl"))

    print("\n=== Training Random Forest ===")
    models["rf"] = train_random_forest(X_train, y_train)
    joblib.dump(models["rf"], os.path.join(MODELS_DIR, "rf.pkl"))

    print("\n=== Training XGBoost ===")
    models["xgb"] = train_xgboost(X_train, y_train, X_val, y_val)
    joblib.dump(models["xgb"], os.path.join(MODELS_DIR, "xgb.pkl"))

    print("\n=== Training LightGBM ===")
    models["lgb"] = train_lightgbm(X_train, y_train, X_val, y_val, feature_names)
    joblib.dump(models["lgb"], os.path.join(MODELS_DIR, "lgb.pkl"))

    print("\nAll models saved to", MODELS_DIR)
    return models


def load_models() -> dict:
    """Load previously saved models from disk."""
    names = ["lr", "rf", "xgb", "lgb"]
    models = {}
    for name in names:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def get_probabilities(models: dict, X: np.ndarray) -> pd.DataFrame:
    """Return a DataFrame of probability scores for each model."""
    probs = {}
    for name, clf in models.items():
        probs[name] = clf.predict_proba(X)[:, 1]
    return pd.DataFrame(probs)
