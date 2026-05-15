"""
features.py
Engineer all 50-60 features across three categories:
  1. User-level features
  2. Product-level features
  3. User-product interaction features

All functions take the 'prior' DataFrame (one row per prior order-product)
and the 'orders' DataFrame, returning a DataFrame indexed by the entity.
"""

import pandas as pd
import numpy as np


# ─── 1. USER-LEVEL FEATURES ──────────────────────────────────────────────────

def user_features(prior: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-user aggregate statistics from prior orders.
    ~15 features.
    """
    prior_orders = orders[orders["eval_set"] == "prior"].copy()

    # --- basket size per order
    basket = (
        prior.groupby(["user_id", "order_id"])["product_id"]
        .count()
        .reset_index()
        .rename(columns={"product_id": "basket_size"})
    )
    basket_stats = basket.groupby("user_id")["basket_size"].agg(
        u_avg_basket_size="mean",
        u_std_basket_size="std",
        u_max_basket_size="max",
        u_min_basket_size="min",
    ).fillna(0)

    # --- order-level stats
    order_stats = prior_orders.groupby("user_id").agg(
        u_total_orders=("order_number", "max"),
        u_avg_dow=("order_dow", "mean"),
        u_std_dow=("order_dow", "std"),
        u_avg_hour=("order_hour_of_day", "mean"),
        u_std_hour=("order_hour_of_day", "std"),
        u_avg_days_between=("days_since_prior_order", "mean"),
        u_std_days_between=("days_since_prior_order", "std"),
        u_max_days_between=("days_since_prior_order", "max"),
        u_days_since_last=("days_since_prior_order", "last"),
    ).fillna(0)

    # --- reorder rate
    reorder_rate = (
        prior.groupby("user_id")["reordered"]
        .mean()
        .rename("u_reorder_rate")
    )

    # --- unique products ever purchased
    unique_products = (
        prior.groupby("user_id")["product_id"]
        .nunique()
        .rename("u_unique_products")
    )

    # --- total items purchased (across all prior orders)
    total_items = (
        prior.groupby("user_id")["product_id"]
        .count()
        .rename("u_total_items")
    )

    feats = (
        basket_stats
        .join(order_stats,    how="outer")
        .join(reorder_rate,   how="outer")
        .join(unique_products, how="outer")
        .join(total_items,    how="outer")
        .fillna(0)
        .reset_index()
    )
    return feats


# ─── 2. PRODUCT-LEVEL FEATURES ───────────────────────────────────────────────

def product_features(prior: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-product aggregate statistics.
    ~12 features.
    """
    # --- global reorder probability
    prod_reorder = prior.groupby("product_id")["reordered"].mean().rename("p_global_reorder_prob")

    # --- times product appeared across all orders
    prod_orders = prior.groupby("product_id")["order_id"].nunique().rename("p_total_order_count")

    # --- unique users who bought it
    prod_users = prior.groupby("product_id")["user_id"].nunique().rename("p_unique_users")

    # --- avg and std cart position
    cart_stats = prior.groupby("product_id")["add_to_cart_order"].agg(
        p_avg_cart_position="mean",
        p_std_cart_position="std",
    ).fillna(0)

    # --- total quantity (proxy: count of rows)
    prod_qty = prior.groupby("product_id")["product_id"].count().rename("p_total_qty")

    # --- department and aisle reorder rates (from products meta)
    dept_reorder = (
        prior.merge(products[["product_id", "department_id", "aisle_id"]], on="product_id", how="left")
    )
    dept_rate = (
        dept_reorder.groupby("department_id")["reordered"]
        .mean()
        .rename("dept_reorder_rate")
    )
    aisle_rate = (
        dept_reorder.groupby("aisle_id")["reordered"]
        .mean()
        .rename("aisle_reorder_rate")
    )
    prod_dept_aisle = (
        products[["product_id", "department_id", "aisle_id"]]
        .merge(dept_rate.reset_index(),  on="department_id", how="left")
        .merge(aisle_rate.reset_index(), on="aisle_id",      how="left")
        [["product_id", "dept_reorder_rate", "aisle_reorder_rate"]]
    )

    feats = (
        prod_reorder.reset_index()
        .merge(prod_orders.reset_index(),    on="product_id", how="outer")
        .merge(prod_users.reset_index(),     on="product_id", how="outer")
        .merge(cart_stats.reset_index(),     on="product_id", how="outer")
        .merge(prod_qty.reset_index(),       on="product_id", how="outer")
        .merge(prod_dept_aisle,              on="product_id", how="left")
        .fillna(0)
    )
    return feats


# ─── 3. USER-PRODUCT INTERACTION FEATURES ────────────────────────────────────

def user_product_features(prior: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-(user, product) interaction features.
    ~25 features.
    """
    # prior already has order_number, order_dow, order_hour_of_day,
    # days_since_prior_order merged in via build_prior_orders — use directly.
    # Merging again would create _x/_y duplicate columns and break groupby.
    df = prior.copy()

    # Separate order-level frame (one row per order) for cumulative day calc
    prior_orders = orders[orders["eval_set"] == "prior"][
        ["order_id", "user_id", "order_number", "days_since_prior_order"]
    ].drop_duplicates("order_id")

    # Max order number per user (how many total prior orders)
    max_order = df.groupby("user_id")["order_number"].max().rename("u_max_order_number")
    df = df.merge(max_order, on="user_id", how="left")

    up = df.groupby(["user_id", "product_id"])

    # times purchased
    times_bought = up["order_id"].count().rename("up_times_bought")

    # times reordered
    times_reordered = up["reordered"].sum().rename("up_times_reordered")

    # personal reorder rate for this product
    personal_reorder = up["reordered"].mean().rename("up_personal_reorder_rate")

    # avg cart position
    avg_cart = up["add_to_cart_order"].mean().rename("up_avg_cart_position")

    # first and last order number this product appeared
    first_order = up["order_number"].min().rename("up_first_order_number")
    last_order  = up["order_number"].max().rename("up_last_order_number")

    # order streak: consecutive orders ending at last order
    def _streak(group):
        orders_sorted = sorted(group["order_number"].tolist())
        streak = 1
        for i in range(len(orders_sorted) - 1, 0, -1):
            if orders_sorted[i] - orders_sorted[i-1] == 1:
                streak += 1
            else:
                break
        return streak

    streak = df.groupby(["user_id", "product_id"])[["order_number"]].apply(
        lambda g: _streak(g), include_groups=False
    ).rename("up_streak")

    # days since last purchase (days_since_prior_order of the order AFTER last purchase)
    # approximate: cumsum of days_since_prior_order from last purchase order to current
    last_order_num = up["order_number"].max().reset_index()
    last_order_num.columns = ["user_id", "product_id", "last_order_num"]

    # days since last purchase: sum of days_since_prior for orders after last purchase
    order_days = prior_orders[["user_id", "order_number", "days_since_prior_order"]].drop_duplicates()

    # Vectorized alternative (much faster than apply row-by-row)
    # cumulative days per user per order
    order_cumdays = (
        order_days
        .sort_values(["user_id", "order_number"])
        .assign(cum_days=lambda d: d.groupby("user_id")["days_since_prior_order"].cumsum())
    )
    # cumdays at last order for this product
    last_order_num2 = last_order.reset_index()
    last_order_num2.columns = ["user_id", "product_id", "last_order_number"]
    merge_cum = last_order_num2.merge(
        order_cumdays[["user_id", "order_number", "cum_days"]].rename(
            columns={"order_number": "last_order_number", "cum_days": "cum_at_last"}
        ),
        on=["user_id", "last_order_number"], how="left"
    )
    # cumdays at max order for this user
    max_cum = order_cumdays.groupby("user_id")["cum_days"].max().rename("cum_at_max")
    merge_cum = merge_cum.merge(max_cum, on="user_id", how="left")
    merge_cum["up_days_since_last"] = merge_cum["cum_at_max"] - merge_cum["cum_at_last"].fillna(0)
    days_since_last = merge_cum.set_index(["user_id", "product_id"])["up_days_since_last"]

    # ratio: times bought / total user orders
    up_buy_ratio = (times_bought / df.groupby(["user_id", "product_id"])["u_max_order_number"].first()).rename("up_buy_ratio")

    # recency: last_order_number / u_max_order_number
    max_ord_per_user = prior_orders.groupby("user_id")["order_number"].max()
    last_ord_df = last_order.reset_index()
    last_ord_df["u_max_order"] = last_ord_df["user_id"].map(max_ord_per_user)
    last_ord_df["up_recency"] = last_ord_df["up_last_order_number"] / last_ord_df["u_max_order"].replace(0, 1)
    up_recency = last_ord_df.set_index(["user_id", "product_id"])["up_recency"]

    # order_number span (last - first)
    span = (last_order - first_order).rename("up_order_span")

    # avg order_dow when buying this product
    up_avg_dow  = up["order_dow"].mean().rename("up_avg_dow")
    up_avg_hour = up["order_hour_of_day"].mean().rename("up_avg_hour")

    feats = (
        times_bought.reset_index()
        .merge(times_reordered.reset_index(),   on=["user_id","product_id"], how="outer")
        .merge(personal_reorder.reset_index(),  on=["user_id","product_id"], how="outer")
        .merge(avg_cart.reset_index(),          on=["user_id","product_id"], how="outer")
        .merge(first_order.reset_index(),       on=["user_id","product_id"], how="outer")
        .merge(last_order.reset_index(),        on=["user_id","product_id"], how="outer")
        .merge(streak.reset_index(),            on=["user_id","product_id"], how="outer")
        .merge(days_since_last.reset_index(),   on=["user_id","product_id"], how="left")
        .merge(up_buy_ratio.reset_index(),      on=["user_id","product_id"], how="left")
        .merge(up_recency.reset_index(),        on=["user_id","product_id"], how="left")
        .merge(span.reset_index(),              on=["user_id","product_id"], how="left")
        .merge(up_avg_dow.reset_index(),        on=["user_id","product_id"], how="left")
        .merge(up_avg_hour.reset_index(),       on=["user_id","product_id"], how="left")
        .fillna(0)
    )
    return feats


# ─── MASTER FEATURE BUILDER ──────────────────────────────────────────────────

def build_feature_matrix(
    candidates: pd.DataFrame,
    prior: pd.DataFrame,
    orders: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join all feature groups onto the candidate (user_id, product_id) pairs.
    Returns a feature matrix ready for model training.
    """
    print("Computing user features...")
    uf = user_features(prior, orders)

    print("Computing product features...")
    pf = product_features(prior, products)

    print("Computing user-product interaction features...")
    upf = user_product_features(prior, orders)

    print("Joining all features...")
    X = (
        candidates
        .merge(uf,  on="user_id",               how="left")
        .merge(pf,  on="product_id",             how="left")
        .merge(upf, on=["user_id","product_id"], how="left")
        .fillna(0)
    )
    return X


def get_feature_cols(X: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (excludes user_id, product_id, label)."""
    drop = {"user_id", "product_id", "label"}
    return [c for c in X.columns if c not in drop]
