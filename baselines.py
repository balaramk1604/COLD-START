"""
baselines.py
------------
Baseline recommender models for comparison against UCB-OCO:
  1. SGD Matrix Factorization (standard batch training)
  2. Random recommender
  3. Popularity-based recommender
"""

import numpy as np
import pandas as pd
from typing import Optional


# ======================================================================
# 1. SGD Matrix Factorization
# ======================================================================

class SGDMatrixFactorization:
    """
    Standard SGD-based Matrix Factorization.

    Trains for a fixed number of epochs over the entire training set.
    Used as the primary comparison baseline for UCB-OCO.

    Parameters
    ----------
    n_users, n_items : int
    n_factors : int       Latent dimension (match UCB-OCO for fair comparison)
    lr : float            Learning rate
    reg : float           L2 regularization
    n_epochs : int        Number of full passes over training data
    seed : int
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 20,
        lr: float = 0.01,
        reg: float = 0.02,
        n_epochs: int = 30,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs

        self.W = rng.normal(0, 0.01, (n_users, n_factors)).astype(np.float32)
        self.H = rng.normal(0, 0.01, (n_items, n_factors)).astype(np.float32)

        self.train_losses: list[float] = []    # MSE per epoch
        self.precision_at_k_history: dict[int,
                                          # tracked during fit
                                          list[float]] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        ground_truth: Optional[dict] = None,
        eval_ks: tuple = (5, 10),
        verbose: bool = True,
    ):
        """
        Train using stochastic gradient descent.
        Optionally evaluates Precision@K after each epoch.
        """
        records = train_df[["user_id", "item_id", "reward"]].values.copy()

        # Initialise precision history tracking
        for k in eval_ks:
            self.precision_at_k_history[k] = []

        for epoch in range(self.n_epochs):
            np.random.shuffle(records)
            total_loss = 0.0

            for user_id, item_id, reward in records:
                user_id, item_id = int(user_id), int(item_id)
                pred = float(np.dot(self.W[user_id], self.H[item_id]))
                error = pred - reward
                total_loss += error ** 2

                # SGD update
                self.W[user_id] -= self.lr * \
                    (error * self.H[item_id] + self.reg * self.W[user_id])
                self.H[item_id] -= self.lr * \
                    (error * self.W[user_id] + self.reg * self.H[item_id])

            mse = total_loss / len(records)
            self.train_losses.append(mse)

            # Evaluate P@K each epoch if ground truth provided
            if ground_truth is not None:
                from evaluate import precision_at_k
                for k in eval_ks:
                    pk = precision_at_k(self, ground_truth, k=k)
                    self.precision_at_k_history[k].append(pk)

            if verbose:
                pk_str = ""
                if ground_truth is not None:
                    pk_str = "  " + "  ".join(
                        f"P@{k}={self.precision_at_k_history[k][-1]:.4f}"
                        for k in eval_ks
                    )
                print(
                    f"  SGD-MF  epoch {epoch+1:3d}/{self.n_epochs}  MSE={mse:.4f}{pk_str}")

        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[set] = None,
    ) -> np.ndarray:
        """Return top-k item indices ranked by predicted rating."""
        scores = self.W[user_id] @ self.H.T
        if exclude_items:
            for i in exclude_items:
                if 0 <= i < self.n_items:
                    scores[i] = -np.inf
        top_k = np.argpartition(scores, -k)[-k:]
        return top_k[np.argsort(scores[top_k])[::-1]]

    def predict(self, user_id: int, item_id: int) -> float:
        return float(np.dot(self.W[user_id], self.H[item_id]))


# ======================================================================
# 2. Random Recommender
# ======================================================================

class RandomRecommender:
    """
    Recommends k random items (lower-bound baseline).
    """

    def __init__(self, n_items: int, seed: int = 42):
        self.n_items = n_items
        self.rng = np.random.default_rng(seed)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[set] = None,
    ) -> np.ndarray:
        candidates = np.arange(self.n_items)
        if exclude_items:
            mask = np.ones(self.n_items, dtype=bool)
            for i in exclude_items:
                if 0 <= i < self.n_items:
                    mask[i] = False
            candidates = candidates[mask]
        if len(candidates) <= k:
            return candidates
        return self.rng.choice(candidates, size=k, replace=False)


# ======================================================================
# 3. Popularity Recommender
# ======================================================================

class PopularityRecommender:
    """
    Recommends globally most-interacted items (simple strong baseline).
    """

    def __init__(self, n_items: int):
        self.n_items = n_items
        self.item_scores = np.zeros(n_items, dtype=np.float64)

    def fit(self, train_df: pd.DataFrame):
        """Count interactions per item as popularity score."""
        counts = train_df["item_id"].value_counts()
        for item_id, cnt in counts.items():
            if 0 <= item_id < self.n_items:
                self.item_scores[item_id] = cnt
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[set] = None,
    ) -> np.ndarray:
        scores = self.item_scores.copy()
        if exclude_items:
            for i in exclude_items:
                if 0 <= i < self.n_items:
                    scores[i] = -np.inf
        top_k = np.argpartition(scores, -k)[-k:]
        return top_k[np.argsort(scores[top_k])[::-1]]


if __name__ == "__main__":
    # Quick smoke test
    from data_loader import get_dataset

    train_df, test_df, R_train, ground_truth, n_users, n_items = get_dataset()

    print("\n--- SGD-MF ---")
    sgd = SGDMatrixFactorization(n_users, n_items, n_epochs=3, verbose=True)
    sgd.fit(train_df)
    print("SGD recs for user 0:", sgd.recommend(0, k=5))

    print("\n--- Random ---")
    rand = RandomRecommender(n_items)
    print("Random recs for user 0:", rand.recommend(0, k=5))

    print("\n--- Popularity ---")
    pop = PopularityRecommender(n_items)
    pop.fit(train_df)
    print("Popular recs for user 0:", pop.recommend(0, k=5))
