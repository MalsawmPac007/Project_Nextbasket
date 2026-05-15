"""
ensemble.py
Build a weighted ensemble of the top models, then optimize
the F1 prediction threshold (target range 0.18–0.22).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score


# ─── WEIGHTED ENSEMBLE ───────────────────────────────────────────────────────

def uniform_ensemble(prob_df: pd.DataFrame) -> np.ndarray:
    """Simple average of all model probabilities."""
    return prob_df.mean(axis=1).values


def weighted_ensemble(prob_df: pd.DataFrame, weights: dict) -> np.ndarray:
    """
    Weighted average. `weights` is a dict {model_name: weight}.
    Weights are normalized to sum to 1.
    """
    cols = list(weights.keys())
    w = np.array([weights[c] for c in cols], dtype=float)
    w /= w.sum()
    return (prob_df[cols].values * w).sum(axis=1)


def learn_ensemble_weights(
    prob_df: pd.DataFrame,
    y_true: np.ndarray,
    threshold: float = 0.20,
) -> dict:
    """
    Learn optimal ensemble weights by maximizing F1 on the validation set
    using Nelder-Mead optimization. Returns a weight dict.
    """
    cols = prob_df.columns.tolist()
    n = len(cols)

    def neg_f1(w):
        w = np.abs(w)
        w /= w.sum() + 1e-9
        preds = (prob_df.values @ w) >= threshold
        return -f1_score(y_true, preds, zero_division=0)

    best_result = None
    best_score  = np.inf
    rng = np.random.default_rng(42)

    for _ in range(20):          # multi-start for robustness
        w0 = rng.dirichlet(np.ones(n))
        result = minimize(neg_f1, w0, method="Nelder-Mead",
                          options={"maxiter": 2000, "xatol": 1e-5})
        if result.fun < best_score:
            best_score  = result.fun
            best_result = result

    w_opt = np.abs(best_result.x)
    w_opt /= w_opt.sum()
    return dict(zip(cols, w_opt))


# ─── THRESHOLD OPTIMIZATION ──────────────────────────────────────────────────

def find_best_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    lo: float = 0.10,
    hi: float = 0.40,
    steps: int = 300,
) -> tuple[float, float]:
    """
    Grid-search the threshold that maximises macro F1 on validation data.
    Returns (best_threshold, best_f1).
    """
    thresholds = np.linspace(lo, hi, steps)
    best_t, best_f = lo, 0.0
    for t in thresholds:
        preds = (scores >= t).astype(int)
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return best_t, best_f


def threshold_curve(
    scores: np.ndarray,
    y_true: np.ndarray,
    lo: float = 0.05,
    hi: float = 0.50,
    steps: int = 200,
) -> pd.DataFrame:
    """
    Return a DataFrame of (threshold, F1, precision, recall) for plotting.
    """
    from sklearn.metrics import precision_score, recall_score
    rows = []
    for t in np.linspace(lo, hi, steps):
        preds = (scores >= t).astype(int)
        rows.append({
            "threshold": t,
            "f1":        f1_score(      y_true, preds, zero_division=0),
            "precision": precision_score(y_true, preds, zero_division=0),
            "recall":    recall_score(  y_true, preds, zero_division=0),
        })
    return pd.DataFrame(rows)


# ─── PREDICT ─────────────────────────────────────────────────────────────────

def predict(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Apply threshold to probability scores to get binary predictions."""
    return (scores >= threshold).astype(int)


def predict_user_baskets(
    candidates_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """
    Given candidate (user_id, product_id) pairs and raw probability scores,
    return a DataFrame of predicted next-basket products per user.
    """
    out = candidates_df[["user_id", "product_id"]].copy()
    out["score"] = scores
    out["predicted"] = (scores >= threshold).astype(int)
    return out[out["predicted"] == 1].sort_values(["user_id", "score"], ascending=[True, False])
