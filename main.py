"""
main.py
Full pipeline: EDA → feature engineering → model training →
ensemble → threshold optimization → evaluation → fairness analysis.

Usage:
    python main.py            # run full pipeline
    python main.py --eda      # EDA only
    python main.py --train    # feature engineering + training
    python main.py --eval     # load saved models and evaluate
"""

import argparse
import os
import sys
import pickle
import numpy as np
import pandas as pd

# ── Locate the src/ package ───────────────────────────────────────────────────
BASE_DIR = os.path.expanduser("~/Desktop/Project_nextbasket")
SRC_DIR  = os.path.join(BASE_DIR, "src")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_prep import (
    load_raw, merge_product_meta, build_prior_orders,
    split_users, build_labels, get_user_candidate_products,
)
from src.eda      import run_full_eda
from src.features  import build_feature_matrix, get_feature_cols
from src.models    import train_all, get_probabilities
from src.ensemble  import (
    learn_ensemble_weights, weighted_ensemble,
    find_best_threshold, threshold_curve, predict_user_baskets,
)
from src.evaluate  import (
    evaluate_model, compare_models,
    plot_threshold_curve, plot_model_comparison,
    plot_feature_importance, fairness_analysis,
    plot_fairness, save_evaluation_report,
)

CACHE_DIR = os.path.join(BASE_DIR, "outputs", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache(name: str, obj=None):
    """Simple pickle cache to avoid re-computing features."""
    path = os.path.join(CACHE_DIR, f"{name}.pkl")
    if obj is None:
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main(run_eda=True, run_train=True, run_eval=True):
    # ── 1. LOAD DATA ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading data")
    print("="*60)
    dfs      = load_raw()
    products = merge_product_meta(dfs)
    prior    = build_prior_orders(dfs)

    # ── 2. EDA ───────────────────────────────────────────────────────────────
    if run_eda:
        print("\n" + "="*60)
        print("STEP 2: Exploratory Data Analysis")
        print("="*60)
        run_full_eda(dfs)

    # ── 3. TRAIN / VAL / TEST SPLIT ──────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Splitting users")
    print("="*60)
    train_users, val_users, test_users = split_users(dfs)
    print(f"  Train users: {len(train_users):,}  |  Val: {len(val_users):,}  |  Test: {len(test_users):,}")

    # ── 4. BUILD LABELS ──────────────────────────────────────────────────────
    labels = build_labels(dfs)

    # ── 5. FEATURE ENGINEERING ───────────────────────────────────────────────
    if run_train:
        print("\n" + "="*60)
        print("STEP 4: Feature engineering")
        print("="*60)
        candidates = get_user_candidate_products(prior)
        X_full = build_feature_matrix(candidates, prior, dfs["orders"], products)
        X_full = X_full.merge(labels[["user_id","product_id","label"]], on=["user_id","product_id"], how="left")
        X_full["label"] = X_full["label"].fillna(0).astype(int)

        feat_cols = get_feature_cols(X_full)
        print(f"  Total features: {len(feat_cols)}")

        def subset(users):
            mask = X_full["user_id"].isin(users)
            sub  = X_full[mask].reset_index(drop=True)
            return sub[feat_cols].values, sub["label"].values, sub

        X_tr, y_tr, df_tr = subset(train_users)
        X_vl, y_vl, df_vl = subset(val_users)
        X_te, y_te, df_te = subset(test_users)

        _cache("X_tr", X_tr); _cache("y_tr", y_tr); _cache("df_tr", df_tr)
        _cache("X_vl", X_vl); _cache("y_vl", y_vl); _cache("df_vl", df_vl)
        _cache("X_te", X_te); _cache("y_te", y_te); _cache("df_te", df_te)
        _cache("feat_cols", feat_cols)

    else:
        print("Loading cached features...")
        X_tr, y_tr, df_tr = _cache("X_tr"), _cache("y_tr"), _cache("df_tr")
        X_vl, y_vl, df_vl = _cache("X_vl"), _cache("y_vl"), _cache("df_vl")
        X_te, y_te, df_te = _cache("X_te"), _cache("y_te"), _cache("df_te")
        feat_cols          = _cache("feat_cols")

    # ── 6. MODEL TRAINING ────────────────────────────────────────────────────
    if run_train:
        print("\n" + "="*60)
        print("STEP 5: Model training")
        print("="*60)
        models = train_all(X_tr, y_tr, X_vl, y_vl, feature_names=feat_cols)
    else:
        from src.models import load_models
        models = load_models()

    # ── 7. ENSEMBLE + THRESHOLD OPTIMIZATION (on val set) ────────────────────
    if run_eval:
        print("\n" + "="*60)
        print("STEP 6: Ensemble & threshold optimization")
        print("="*60)
        prob_val = get_probabilities(models, X_vl)
        ensemble_weights = learn_ensemble_weights(prob_val, y_vl)
        print("  Learned weights:", {k: f"{v:.3f}" for k, v in ensemble_weights.items()})

        val_scores = weighted_ensemble(prob_val, ensemble_weights)
        best_t, best_f1_val = find_best_threshold(val_scores, y_vl)
        print(f"  Best threshold: {best_t:.4f}  |  Val F1: {best_f1_val:.4f}")

        curve = threshold_curve(val_scores, y_vl)
        plot_threshold_curve(curve, best_t, model_name="ensemble")

        # ── 8. EVALUATION ON TEST SET ─────────────────────────────────────────
        print("\n" + "="*60)
        print("STEP 7: Evaluation on test set")
        print("="*60)
        prob_test = get_probabilities(models, X_te)
        ensemble_scores_test = weighted_ensemble(prob_test, ensemble_weights)

        results = []
        for name, clf in models.items():
            probs = prob_test[name].values
            preds = (probs >= best_t).astype(int)
            results.append(evaluate_model(y_te, preds, probs, name=name))

        # ensemble
        ens_preds = (ensemble_scores_test >= best_t).astype(int)
        results.append(evaluate_model(y_te, ens_preds, ensemble_scores_test, name="ensemble"))
        results_df = compare_models(results)
        plot_model_comparison(results_df)

        # ── 9. FEATURE IMPORTANCE ─────────────────────────────────────────────
        # Use LightGBM importances
        lgb_model = models.get("lgb")
        if lgb_model is not None:
            importances = lgb_model.feature_importances_
            plot_feature_importance(feat_cols, importances, top_n=25, title="LightGBM Feature Importance")

        # ── 10. FAIRNESS ANALYSIS ─────────────────────────────────────────────
        print("\n" + "="*60)
        print("STEP 8: Fairness analysis")
        print("="*60)
        fairness_df = fairness_analysis(
            df_te, y_te, ens_preds, ensemble_scores_test, dfs["orders"]
        )
        plot_fairness(fairness_df)

        # ── 11. SAVE REPORT ───────────────────────────────────────────────────
        ens_f1 = results_df.loc["ensemble", "f1"] if "ensemble" in results_df.index else 0.0
        save_evaluation_report(results_df, fairness_df, best_t, ens_f1)

        # ── 12. SAMPLE PREDICTIONS ────────────────────────────────────────────
        print("\n=== Sample Predicted Baskets (first 5 users in test set) ===")
        sample_users = df_te["user_id"].unique()[:5]
        mask = df_te["user_id"].isin(sample_users)
        basket_preds = predict_user_baskets(
            df_te[mask].reset_index(drop=True),
            ensemble_scores_test[mask.values],
            best_t,
        )
        print(basket_preds.groupby("user_id").head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eda",   action="store_true", help="Run EDA only")
    parser.add_argument("--train", action="store_true", help="Run feature eng + training")
    parser.add_argument("--eval",  action="store_true", help="Evaluate saved models")
    args = parser.parse_args()

    if args.eda:
        main(run_eda=True,  run_train=False, run_eval=False)
    elif args.train:
        main(run_eda=False, run_train=True,  run_eval=False)
    elif args.eval:
        main(run_eda=False, run_train=False, run_eval=True)
    else:
        main(run_eda=True,  run_train=True,  run_eval=True)
