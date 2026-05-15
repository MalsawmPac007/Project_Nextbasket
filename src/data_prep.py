"""
data_prep.py
Load and prepare Instacart dataset. Splits users into train/val/test
using a chronological (temporal) approach.
"""

import os
import pandas as pd
import numpy as np


BASE_DIR = os.path.expanduser("~/Desktop/Project_nextbasket")
DATA_DIR = os.path.join(BASE_DIR, "data")


def load_raw(data_dir: str = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all six Instacart CSV files into a dict of DataFrames."""
    files = {
        "orders":             "orders.csv",
        "prior":              "order_products__prior.csv",
        "train":              "order_products__train.csv",
        "products":           "products.csv",
        "aisles":             "aisles.csv",
        "departments":        "departments.csv",
    }
    dfs = {}
    for key, fname in files.items():
        path = os.path.join(data_dir, fname)
        dfs[key] = pd.read_csv(path)
        print(f"  Loaded {key}: {dfs[key].shape}")
    return dfs


def merge_product_meta(dfs: dict) -> pd.DataFrame:
    """Attach aisle and department names to products."""
    products = (
        dfs["products"]
        .merge(dfs["aisles"],       on="aisle_id",      how="left")
        .merge(dfs["departments"],  on="department_id",  how="left")
    )
    return products


def build_prior_orders(dfs: dict) -> pd.DataFrame:
    """
    Merge prior order-products with order metadata.
    Returns one row per (order, product) with user/timing context.
    """
    prior_orders = dfs["orders"][dfs["orders"]["eval_set"] == "prior"]
    prior = dfs["prior"].merge(prior_orders, on="order_id", how="left")
    return prior


def split_users(dfs: dict, val_frac: float = 0.1, test_frac: float = 0.1,
                seed: int = 42) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Split users with 'train' eval_set into train / val / test subsets.
    Stratified by order count bucket to preserve distribution.

    Returns three Series of user_ids.
    """
    train_orders = dfs["orders"][dfs["orders"]["eval_set"] == "train"]
    all_users = train_orders["user_id"].unique()

    # Stratify by number of prior orders (low / medium / high)
    prior_counts = (
        dfs["orders"][dfs["orders"]["eval_set"] == "prior"]
        .groupby("user_id")["order_number"]
        .max()
        .reindex(all_users)
        .fillna(1)
    )
    buckets = pd.qcut(prior_counts, q=3, labels=["low", "med", "high"])

    rng = np.random.default_rng(seed)
    val_ids, test_ids = [], []

    for bucket in ["low", "med", "high"]:
        group = all_users[buckets == bucket]
        rng.shuffle(group)
        n_val  = int(len(group) * val_frac)
        n_test = int(len(group) * test_frac)
        val_ids.extend(group[:n_val])
        test_ids.extend(group[n_val:n_val + n_test])

    val_set  = set(val_ids)
    test_set = set(test_ids)
    train_ids  = [u for u in all_users if u not in val_set and u not in test_set]

    return (
        pd.Series(train_ids,  name="user_id"),
        pd.Series(val_ids,    name="user_id"),
        pd.Series(test_ids,   name="user_id"),
    )


def build_labels(dfs: dict) -> pd.DataFrame:
    """
    Build ground-truth labels: one row per (user_id, product_id)
    for the 'train' eval_set orders. label=1 if product appears.
    """
    train_orders = dfs["orders"][dfs["orders"]["eval_set"] == "train"][["order_id", "user_id"]]
    labels = dfs["train"].merge(train_orders, on="order_id", how="left")[["user_id", "product_id", "reordered"]]
    labels = labels.rename(columns={"reordered": "label"})
    return labels


def get_user_candidate_products(prior: pd.DataFrame) -> pd.DataFrame:
    """
    For each user, the candidate products are every product they've
    ever purchased in prior orders. We only predict over this set.
    Returns DataFrame with columns [user_id, product_id].
    """
    candidates = (
        prior[["user_id", "product_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    return candidates
