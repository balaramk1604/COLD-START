"""
evaluate.py
-----------
Evaluation metrics for the UCB-OCO recommender system:
  - Precision@K
  - NDCG@K
  - Cumulative regret
  - Convergence speed (epochs to reach X% of peak P@K)
  - Bandit simulation runner
"""

import numpy as np
import pandas as pd
from typing import Optional


# ======================================================================
# Precision@K
# ======================================================================

def precision_at_k(
    model,
    ground_truth: dict,
    k: int = 10,
    train_df: Optional[pd.DataFrame] = None,
) -> float:
    if not ground_truth:
        return 0.0

    train_items: dict[int, set] = {}
    if train_df is not None:
        for row in train_df.itertuples(index=False):
            train_items.setdefault(row.user_id, set()).add(row.item_id)

    precisions = []
    for user_id, liked_items in ground_truth.items():
        if not liked_items:
            continue
        exclude = train_items.get(user_id, set())
        recs = model.recommend(user_id=user_id, k=k, exclude_items=exclude)
        hits = len(set(recs[:k]) & liked_items)
        precisions.append(hits / k)

    return float(np.mean(precisions)) if precisions else 0.0


# ======================================================================
# NDCG@K
# ======================================================================

def ndcg_at_k(
    model,
    ground_truth: dict,
    k: int = 10,
    train_df: Optional[pd.DataFrame] = None,
) -> float:
    if not ground_truth:
        return 0.0

    train_items: dict[int, set] = {}
    if train_df is not None:
        for row in train_df.itertuples(index=False):
            train_items.setdefault(row.user_id, set()).add(row.item_id)

    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(k))

    ndcgs = []
    for user_id, liked_items in ground_truth.items():
        if not liked_items:
            continue
        exclude = train_items.get(user_id, set())
        recs = model.recommend(user_id=user_id, k=k, exclude_items=exclude)

        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, item_id in enumerate(recs[:k])
            if item_id in liked_items
        )
        idcg = min(len(liked_items), k) * ideal_dcg / k
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


# ======================================================================
# Convergence Speed
# ======================================================================

def convergence_epoch(pk_history: list, target_pct: float = 0.8) -> int:
    if not pk_history:
        return -1
    peak = max(pk_history)
    threshold = target_pct * peak
    for epoch, val in enumerate(pk_history):
        if val >= threshold:
            return epoch + 1
    return -1


# ======================================================================
# Bandit Simulation Runner  (FIXED — regret recorded every round)
# ======================================================================

def run_bandit_simulation(
    model,
    train_df: pd.DataFrame,
    ground_truth: dict,
    n_rounds: int = 5000,
    k: int = 10,
    eval_every: int = 100,
    seed: int = 42,
) -> dict:
    """
    Simulate the online bandit recommendation loop.

    FIX: regret is now recorded at EVERY round (not just eval rounds),
    so cumulative_regret array is always populated for plotting.
    """
    rng = np.random.default_rng(seed)

    # Build reward lookup from training data
    reward_lookup: dict[tuple, float] = {}
    for row in train_df.itertuples(index=False):
        reward_lookup[(int(row.user_id), int(row.item_id))] = float(row.reward)

    # Per-user best possible reward (for regret calculation)
    user_best_reward: dict[int, float] = {}
    for (uid, iid), r in reward_lookup.items():
        if uid not in user_best_reward or r > user_best_reward[uid]:
            user_best_reward[uid] = r

    # Per-user training item sets (to exclude from recommendations)
    train_items: dict[int, set] = {}
    for row in train_df.itertuples(index=False):
        train_items.setdefault(int(row.user_id), set()).add(int(row.item_id))

    user_ids = list(set(ground_truth.keys()))

    # Metrics storage
    precision_history: dict[int, list] = {k: []}
    regret_at_eval: list[float] = []
    eval_rounds: list[int] = []

    print(
        f"  Starting bandit simulation: {n_rounds} rounds, eval every {eval_every}")

    for t in range(1, n_rounds + 1):
        # Sample a random user
        user_id = int(rng.choice(user_ids))
        exclude = train_items.get(user_id, set())

        # Get UCB recommendation
        recs = model.recommend(user_id=user_id, k=k, exclude_items=exclude)
        if len(recs) == 0:
            continue
        chosen_item = int(recs[0])

        # Reward = known rating if available, else 0
        received_reward = reward_lookup.get((user_id, chosen_item), 0.0)

        # Optimal reward = best this user has in training data
        optimal_reward = user_best_reward.get(user_id, 1.0)

        # ---- RECORD REGRET EVERY ROUND (this was the bug) ----
        model.record_regret(optimal_reward, received_reward)

        # OCO update
        model.oco_update(user_id=user_id, item_id=chosen_item,
                         reward=received_reward)

        # Periodic evaluation
        if t % eval_every == 0:
            cum_reg = float(model.cumulative_regret()[-1])
            pk = precision_at_k(model, ground_truth, k=k, train_df=train_df)
            precision_history[k].append(pk)
            regret_at_eval.append(cum_reg)
            eval_rounds.append(t)
            print(
                f"  [Round {t:5d}/{n_rounds}]  Cum.regret={cum_reg:.2f}  P@{k}={pk:.4f}")

    return {
        "eval_rounds":              eval_rounds,
        "precision_history":        precision_history,
        "cumulative_regret":        model.cumulative_regret(),   # full array, every round
        "regret_at_eval":           regret_at_eval,
        "exploration_bonus_history": model.exploration_bonus_history,
    }


# ======================================================================
# Summary Table
# ======================================================================

def summarize_results(results: dict, model_name: str = "UCB-OCO", k: int = 10) -> pd.DataFrame:
    pk_hist = results["precision_history"].get(k, [])
    rows = []
    for i, (rnd, pk) in enumerate(zip(results["eval_rounds"], pk_hist)):
        rows.append({
            "Model": model_name,
            "Round": rnd,
            f"P@{k}": round(pk, 4),
            "Cum. Regret": round(results["regret_at_eval"][i], 2),
        })
    return pd.DataFrame(rows)
