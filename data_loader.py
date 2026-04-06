"""
data_loader.py
--------------
Downloads and preprocesses the MovieLens 100K dataset.
Produces train/test splits suitable for the bandit simulation.
"""

import os
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from collections import defaultdict

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def download_movielens(data_dir: str = DATA_DIR) -> str:
    """Download MovieLens 100K if not already present. Returns path to u.data."""
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-100k.zip")
    extracted_path = os.path.join(data_dir, "ml-100k")

    if not os.path.exists(extracted_path):
        print("Downloading MovieLens 100K ...")
        urllib.request.urlretrieve(MOVIELENS_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)
        print("Download complete.")
    else:
        print("MovieLens 100K already present.")

    return os.path.join(extracted_path, "u.data")


def load_ratings(data_path: str) -> pd.DataFrame:
    """Load u.data into a DataFrame with zero-based user/item IDs."""
    df = pd.read_csv(
        data_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    # Re-index to zero-based
    df["user_id"] = df["user_id"] - 1
    df["item_id"] = df["item_id"] - 1
    return df


def normalize_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ratings to [0, 1]."""
    df = df.copy()
    df["reward"] = (df["rating"] - 1.0) / 4.0   # scale 1-5 → 0-1
    return df


def train_test_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporal split: for each user, the most recent `test_ratio` interactions
    go to test, the rest to train. This mimics the cold-start online setting.
    """
    rng = np.random.default_rng(seed)
    df_sorted = df.sort_values(["user_id", "timestamp"])

    train_rows, test_rows = [], []
    for _, group in df_sorted.groupby("user_id"):
        n = len(group)
        n_test = max(1, int(n * test_ratio))
        train_rows.append(group.iloc[: n - n_test])
        test_rows.append(group.iloc[n - n_test:])

    train = pd.concat(train_rows).reset_index(drop=True)
    test = pd.concat(test_rows).reset_index(drop=True)
    return train, test


def build_interaction_matrix(
    df: pd.DataFrame, n_users: int, n_items: int
) -> np.ndarray:
    """Sparse-style dense matrix R[u, i] = normalized reward (0 if unobserved)."""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    for row in df.itertuples(index=False):
        R[row.user_id, row.item_id] = row.reward
    return R


def build_ground_truth(
    test_df: pd.DataFrame, threshold: float = 0.6
) -> dict[int, set]:
    """
    Returns dict: user_id → set of item_ids the user liked in the test set.
    'Liked' means normalized reward >= threshold (i.e., rating >= 4 out of 5).
    """
    liked: dict[int, set] = defaultdict(set)
    for row in test_df.itertuples(index=False):
        if row.reward >= threshold:
            liked[row.user_id].add(row.item_id)
    return dict(liked)


def get_dataset(
    data_dir: str = DATA_DIR,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """
    One-call helper. Returns:
        train_df, test_df, R_train, ground_truth,
        n_users, n_items
    """
    data_path = download_movielens(data_dir)
    df = load_ratings(data_path)
    df = normalize_ratings(df)

    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    print(f"Dataset: {n_users} users, {n_items} items, {len(df)} interactions")

    train_df, test_df = train_test_split(df, test_ratio=test_ratio, seed=seed)
    R_train = build_interaction_matrix(train_df, n_users, n_items)
    ground_truth = build_ground_truth(test_df)

    return train_df, test_df, R_train, ground_truth, n_users, n_items


if __name__ == "__main__":
    train_df, test_df, R_train, gt, n_users, n_items = get_dataset()
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"Ground truth users with likes: {len(gt)}")
    print(f"R_train sparsity: {(R_train == 0).mean():.3f}")
