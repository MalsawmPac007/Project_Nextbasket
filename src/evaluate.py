"""
evaluate.py
Model evaluation: F1, precision, recall, ROC-AUC, per-model comparison.
Fairness analysis: performance across customer segments (order frequency,
basket size, product diversity).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os

from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
)

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "reports")


# ─── OVERALL METRICS ─────────────────────────────────────────────────────────

def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    name: str = "model",
) -> dict:
    """Return dict of all key metrics for a single model."""
    return {
        "model":     name,
        "f1":        f1_score(         y_true, y_pred,  zero_division=0),
        "precision": precision_score(  y_true, y_pred,  zero_division=0),
        "recall":    recall_score(     y_true, y_pred,  zero_division=0),
        "roc_auc":   roc_auc_score(    y_true, y_score),
        "pr_auc":    average_precision_score(y_true, y_score),
        "n_pos_pred": int(y_pred.sum()),
        "n_pos_true": int(y_true.sum()),
    }


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Pretty-print comparison table of all models."""
    df = pd.DataFrame(results).set_index("model")
    df = df.round(4)
    print("\n=== Model Comparison ===")
    print(df.to_string())
    return df


# ─── VISUALIZATIONS ──────────────────────────────────────────────────────────

def plot_threshold_curve(curve_df: pd.DataFrame, best_threshold: float, model_name: str = "ensemble"):
    """Plot F1, precision, recall vs threshold."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve_df["threshold"], curve_df["f1"],        label="F1",        lw=2)
    ax.plot(curve_df["threshold"], curve_df["precision"],  label="Precision",  lw=2, linestyle="--")
    ax.plot(curve_df["threshold"], curve_df["recall"],     label="Recall",     lw=2, linestyle=":")
    ax.axvline(best_threshold, color="red", linestyle="-.", lw=1.5, label=f"Best threshold ({best_threshold:.3f})")
    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel("Score",     fontsize=12)
    ax.set_title(f"Threshold Optimization – {model_name}", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, f"threshold_curve_{model_name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_model_comparison(results_df: pd.DataFrame):
    """Bar chart comparing F1 / ROC-AUC across models."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    metrics = ["f1", "precision", "recall", "roc_auc"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 5))
    for ax, metric in zip(axes, metrics):
        results_df[metric].plot(kind="bar", ax=ax, color="#4C72B0", edgecolor="black")
        ax.set_title(metric.upper().replace("_", " "), fontsize=11)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(axis="y", alpha=0.3)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.01),
                        ha="center", va="bottom", fontsize=8)
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_feature_importance(feature_names: list[str], importances: np.ndarray,
                            top_n: int = 25, title: str = "Feature Importance"):
    """Horizontal bar chart of top-N feature importances."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(np.array(feature_names)[idx], importances[idx], color="#55A868")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ─── FAIRNESS ANALYSIS ───────────────────────────────────────────────────────

def segment_users(orders: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each user to a segment based on order frequency (total prior orders).
    Returns DataFrame with columns [user_id, segment].
    Segments: low (<5 orders), medium (5-15), high (>15).
    """
    order_counts = (
        orders[orders["eval_set"] == "prior"]
        .groupby("user_id")["order_number"]
        .max()
        .reset_index()
        .rename(columns={"order_number": "n_orders"})
    )
    bins   = [0, 5, 15, np.inf]
    labels = ["low_freq", "med_freq", "high_freq"]
    order_counts["segment"] = pd.cut(order_counts["n_orders"], bins=bins, labels=labels)
    return order_counts[["user_id", "segment"]]


def fairness_analysis(
    candidates_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute F1, precision, recall, ROC-AUC broken down by user segment.
    Returns a DataFrame with one row per segment.
    """
    segments = segment_users(orders)
    df = candidates_df[["user_id", "product_id"]].copy()
    df["y_true"]  = y_true
    df["y_pred"]  = y_pred
    df["y_score"] = y_score
    df = df.merge(segments, on="user_id", how="left")
    df["segment"] = df["segment"].fillna("unknown")

    rows = []
    for seg, grp in df.groupby("segment"):
        yt = grp["y_true"].values
        yp = grp["y_pred"].values
        ys = grp["y_score"].values
        if yt.sum() == 0:
            continue
        rows.append({
            "segment":    seg,
            "n_users":    grp["user_id"].nunique(),
            "n_pairs":    len(grp),
            "f1":         f1_score(       yt, yp, zero_division=0),
            "precision":  precision_score(yt, yp, zero_division=0),
            "recall":     recall_score(   yt, yp, zero_division=0),
            "roc_auc":    roc_auc_score(  yt, ys) if len(np.unique(yt)) > 1 else np.nan,
        })
    result = pd.DataFrame(rows).set_index("segment").round(4)
    print("\n=== Fairness Analysis by User Segment ===")
    print(result.to_string())
    return result


def plot_fairness(fairness_df: pd.DataFrame):
    """Bar chart of F1 by segment."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    metrics = ["f1", "precision", "recall"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 5))
    colors = {"low_freq": "#E07B54", "med_freq": "#5B8DB8", "high_freq": "#59A86F"}
    for ax, metric in zip(axes, metrics):
        bars = ax.bar(
            fairness_df.index,
            fairness_df[metric],
            color=[colors.get(s, "#999") for s in fairness_df.index],
            edgecolor="black"
        )
        ax.set_title(metric.upper(), fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9,
            )
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle("Fairness Analysis: Performance by User Segment", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fairness_by_segment.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ─── SAVE REPORT ─────────────────────────────────────────────────────────────

def save_evaluation_report(
    model_results: pd.DataFrame,
    fairness_results: pd.DataFrame,
    best_threshold: float,
    ensemble_f1: float,
):
    """Save a plain-text summary report."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "evaluation_report.txt")
    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("NEXT-BASKET PREDICTION — EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("INDIVIDUAL MODEL RESULTS\n")
        f.write("-" * 40 + "\n")
        f.write(model_results.to_string() + "\n\n")

        f.write("ENSEMBLE RESULTS\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Best threshold : {best_threshold:.4f}\n")
        f.write(f"  Ensemble F1    : {ensemble_f1:.4f}\n\n")

        f.write("FAIRNESS ANALYSIS\n")
        f.write("-" * 40 + "\n")
        f.write(fairness_results.to_string() + "\n")

    print(f"Report saved: {path}")
