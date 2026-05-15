"""
eda.py
Exploratory Data Analysis for the Instacart dataset.
Generates summary statistics and visualizations for the EDA notebook / report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os

BASE_DIR    = os.path.expanduser("~/Desktop/Project_nextbasket")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")


def print_dataset_summary(dfs: dict):
    """Print key statistics about the raw dataset."""
    orders       = dfs["orders"]
    prior        = dfs["prior"]
    train        = dfs["train"]
    products     = dfs["products"]

    n_users      = orders["user_id"].nunique()
    n_products   = products["product_id"].nunique()
    n_orders     = orders["order_id"].nunique()
    n_prior      = len(prior)
    reorder_rate = prior["reordered"].mean()

    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"  Users:                {n_users:>10,}")
    print(f"  Products:             {n_products:>10,}")
    print(f"  Total orders:         {n_orders:>10,}")
    print(f"  Prior order-products: {n_prior:>10,}")
    print(f"  Overall reorder rate: {reorder_rate:>10.3f}")
    print(f"  Train labels pos:     {train['reordered'].sum():>10,}")
    print(f"  Train label neg:      {(train['reordered']==0).sum():>10,}")
    imbalance = (train["reordered"] == 0).sum() / train["reordered"].sum()
    print(f"  Class imbalance:      {imbalance:>9.1f}:1")
    print("=" * 50)


def plot_order_frequency(orders: pd.DataFrame):
    """Distribution of prior order counts per user."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    prior_counts = (
        orders[orders["eval_set"] == "prior"]
        .groupby("user_id")["order_number"]
        .max()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(prior_counts, bins=50, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(prior_counts.mean(), color="red", linestyle="--", label=f"Mean = {prior_counts.mean():.1f}")
    ax.set_xlabel("Number of prior orders per user", fontsize=12)
    ax.set_ylabel("Number of users",                 fontsize=12)
    ax.set_title("Distribution of Prior Order Count per User", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "eda_order_frequency.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_basket_size(prior: pd.DataFrame, orders: pd.DataFrame):
    """Distribution of basket sizes (products per order)."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    basket_sizes = prior.groupby("order_id")["product_id"].count()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(basket_sizes.clip(upper=60), bins=60, color="#55A868", edgecolor="white", alpha=0.85)
    ax.axvline(basket_sizes.mean(), color="red", linestyle="--", label=f"Mean = {basket_sizes.mean():.1f}")
    ax.set_xlabel("Basket size (# products per order)", fontsize=12)
    ax.set_ylabel("Number of orders",                   fontsize=12)
    ax.set_title("Distribution of Basket Size",          fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "eda_basket_size.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_order_timing(orders: pd.DataFrame):
    """Orders by day of week and hour of day."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    dow_counts = orders["order_dow"].value_counts().sort_index()
    axes[0].bar(dow_counts.index, dow_counts.values, color="#C44E52", edgecolor="black", alpha=0.85)
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels(["Sun","Mon","Tue","Wed","Thu","Fri","Sat"])
    axes[0].set_xlabel("Day of Week", fontsize=12)
    axes[0].set_ylabel("Number of Orders", fontsize=12)
    axes[0].set_title("Orders by Day of Week", fontsize=13)
    axes[0].grid(axis="y", alpha=0.3)

    hour_counts = orders["order_hour_of_day"].value_counts().sort_index()
    axes[1].bar(hour_counts.index, hour_counts.values, color="#8172B2", edgecolor="black", alpha=0.85)
    axes[1].set_xlabel("Hour of Day (0–23)", fontsize=12)
    axes[1].set_ylabel("Number of Orders",   fontsize=12)
    axes[1].set_title("Orders by Hour of Day", fontsize=13)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "eda_order_timing.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_reorder_rate_by_department(prior: pd.DataFrame, products: pd.DataFrame):
    """Reorder rates per department."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = prior.merge(products[["product_id", "department_id"]], on="product_id", how="left")
    dept_reorder = (
        df.groupby("department_id")["reordered"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(dept_reorder["department_id"].astype(str), dept_reorder["reordered"],
            color="#4C72B0", edgecolor="black", alpha=0.85)
    ax.set_xlabel("Reorder Rate", fontsize=12)
    ax.set_ylabel("Department ID", fontsize=12)
    ax.set_title("Reorder Rate by Department", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "eda_reorder_by_dept.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_days_between_orders(orders: pd.DataFrame):
    """Distribution of days_since_prior_order."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    vals = orders["days_since_prior_order"].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(vals, bins=30, color="#E07B54", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Days since prior order", fontsize=12)
    ax.set_ylabel("Count",                  fontsize=12)
    ax.set_title("Days Between Orders", fontsize=13)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "eda_days_between_orders.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def run_full_eda(dfs: dict):
    """Run all EDA steps and save all figures."""
    print_dataset_summary(dfs)
    products = dfs["products"].merge(dfs["departments"], on="department_id", how="left")
    plot_order_frequency(dfs["orders"])
    plot_basket_size(dfs["prior"], dfs["orders"])
    plot_order_timing(dfs["orders"])
    plot_reorder_rate_by_department(dfs["prior"], products)
    plot_days_between_orders(dfs["orders"])
    print("EDA complete. All figures saved.")
