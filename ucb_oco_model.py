"""
ucb_oco_model.py
----------------
UCB optimizer mapped to an Online Convex Optimization (OCO) framework
for collaborative filtering.

KEY ADDITION: Cold-start handling for brand new users.
When a new user arrives with ZERO interaction history, the model cannot
use personalised latent factors yet. Instead it uses a 3-phase strategy:

  Phase 1 (0 interactions)   → Pure UCB on global item statistics
                               Recommend most-explored high-reward items
  Phase 2 (1-4 interactions) → Hybrid: UCB global + partial CF signal
                               Weight shifts from global → personal as
                               interactions accumulate
  Phase 3 (5+ interactions)  → Full personalised UCB-OCO with CF signal

This mirrors real recommender systems: Netflix shows popular titles
first, then personalises as you rate more movies.
"""

import numpy as np
from typing import Optional


class UCBOCORecommender:
    """
    UCB-OCO Hybrid Recommender System with Cold-Start Support.

    Parameters
    ----------
    n_users         : int   — number of known users (from training data)
    n_items         : int   — total number of items
    n_factors       : int   — latent dimension
    c_base          : float — UCB exploration constant
    lr              : float — OCO learning rate
    reg             : float — L2 regularisation
    cold_start_k    : int   — interactions needed before full personalisation
    seed            : int
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 20,
        c_base: float = 1.41,
        lr: float = 0.01,
        reg: float = 0.02,
        cold_start_k: int = 5,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.c_base = c_base
        self.lr = lr
        self.reg = reg
        self.cold_start_k = cold_start_k

        # ---- Latent factor matrices (OCO variables) ----
        self.W = rng.normal(0, 0.01, (n_users, n_factors)).astype(np.float32)
        self.H = rng.normal(0, 0.01, (n_items, n_factors)).astype(np.float32)

        # ---- Global bandit statistics (shared across ALL users) ----
        # These are the key for cold-start: a new user benefits from
        # what the system has learned about items from all other users.
        self.global_counts = np.ones(n_items, dtype=np.float64)   # n_i
        self.global_rewards = np.zeros(
            n_items, dtype=np.float64)  # sum rewards

        # ---- Per-user bandit statistics ----
        # Only populated once a user starts interacting
        self.user_counts:  dict[int, np.ndarray] = {}
        self.user_rewards: dict[int, np.ndarray] = {}

        # ---- New user registry ----
        # Tracks users not seen in training (truly cold-start)
        self.new_user_interactions: dict[int, list] = {}
        self.new_user_factors: dict[int, np.ndarray] = {}

        # ---- Per-user subgradient norms ----
        self._user_grad_norms: dict[int, float] = {}

        # ---- Tracking ----
        self.t = 1
        self.regret_history: list[float] = []
        self.exploration_bonus_history: list[float] = []

    # ------------------------------------------------------------------
    # Cold-start phase detection
    # ------------------------------------------------------------------

    def _interaction_count(self, user_id: int) -> int:
        """How many interactions has this user had so far?"""
        if user_id < self.n_users:
            # Known user — count from per-user stats
            if user_id in self.user_counts:
                return int(self.user_counts[user_id].sum() - self.n_items)
            return 0
        else:
            # New unseen user
            return len(self.new_user_interactions.get(user_id, []))

    def _cold_start_phase(self, user_id: int) -> int:
        """
        Returns the cold-start phase for a user:
          0 = brand new  (0 interactions)      → pure global UCB
          1 = warming up (1 to cold_start_k-1) → hybrid UCB
          2 = warm       (cold_start_k+)        → full personalised UCB-OCO
        """
        n = self._interaction_count(user_id)
        if n == 0:
            return 0
        elif n < self.cold_start_k:
            return 1
        else:
            return 2

    # ------------------------------------------------------------------
    # Dynamic exploration constant
    # ------------------------------------------------------------------

    def _dynamic_c(self, user_id: int) -> float:
        """
        Adjust exploration constant from subgradient norm.
        New users get maximum exploration (no gradient history yet).
        """
        grad_norm = self._user_grad_norms.get(user_id, 0.0)
        return self.c_base * (1.0 + 1.0 / (1.0 + grad_norm))

    # ------------------------------------------------------------------
    # UCB Score — handles all 3 cold-start phases
    # ------------------------------------------------------------------

    def ucb_scores(
        self,
        user_id: int,
        candidate_items: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute UCB score for candidate items for a given user.

        Phase 0 (new user, 0 interactions):
            score = global_mu_hat_i + c * sqrt(2 ln(t) / global_n_i)
            Pure exploration guided by global statistics — recommends items
            that are popular AND under-explored globally.

        Phase 1 (warming up, 1–4 interactions):
            score = (1-α) * global_score + α * personal_score
            α = interactions / cold_start_k  (linearly increases)
            Blend shifts from global → personal as user gives more feedback.

        Phase 2 (warm, 5+ interactions):
            score = personal_mu_hat + c_dyn * bonus + 0.1 * CF_score
            Full personalised UCB-OCO.
        """
        if candidate_items is None:
            candidate_items = np.arange(self.n_items)

        phase = self._cold_start_phase(user_id)
        c_dyn = self._dynamic_c(user_id)

        # ---- Global UCB score (always computed — used in phase 0 and 1) ----
        global_mu = self.global_rewards[candidate_items] / \
            self.global_counts[candidate_items]
        global_bonus = c_dyn * \
            np.sqrt(2.0 * np.log(self.t + 1) /
                    self.global_counts[candidate_items])
        global_score = global_mu + global_bonus

        if phase == 0:
            # Brand new user — purely global, no personal signal at all
            return global_score

        # ---- Personal UCB score (phase 1 and 2) ----
        if user_id < self.n_users:
            # Known user with latent factors from pretraining
            w = self.W[user_id]
        else:
            # New user — use their accumulated personal factor vector
            w = self.new_user_factors.get(
                user_id,
                np.zeros(self.n_factors, dtype=np.float32)
            )

        # Personal bandit stats (if available)
        if user_id in self.user_counts:
            personal_mu = (
                self.user_rewards[user_id][candidate_items]
                / self.user_counts[user_id][candidate_items]
            )
            personal_bonus = c_dyn * np.sqrt(
                2.0 * np.log(self.t + 1) /
                self.user_counts[user_id][candidate_items]
            )
        else:
            personal_mu = global_mu
            personal_bonus = global_bonus

        # CF collaborative score
        cf_score = w @ self.H[candidate_items].T
        cf_min, cf_max = cf_score.min(), cf_score.max()
        if cf_max > cf_min:
            cf_score = (cf_score - cf_min) / (cf_max - cf_min)

        personal_score = personal_mu + personal_bonus + 0.1 * cf_score

        if phase == 1:
            # Hybrid blend — linearly shift from global to personal
            n_interactions = self._interaction_count(user_id)
            alpha = n_interactions / self.cold_start_k   # 0.0 → 1.0
            return (1.0 - alpha) * global_score + alpha * personal_score

        # Phase 2 — full personal score
        return personal_score

    # ------------------------------------------------------------------
    # Recommend top-k items
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[set] = None,
    ) -> np.ndarray:
        """
        Return top-k items for user_id.
        Works for both known users AND brand new unseen users.
        """
        candidates = np.arange(self.n_items)
        if exclude_items:
            mask = np.ones(self.n_items, dtype=bool)
            for i in exclude_items:
                if 0 <= i < self.n_items:
                    mask[i] = False
            candidates = candidates[mask]

        scores = self.ucb_scores(user_id, candidates)
        k = min(k, len(candidates))
        top_k_local = np.argpartition(scores, -k)[-k:]
        top_k_local = top_k_local[np.argsort(scores[top_k_local])[::-1]]
        return candidates[top_k_local]

    # ------------------------------------------------------------------
    # OCO Update — handles new users too
    # ------------------------------------------------------------------

    def oco_update(self, user_id: int, item_id: int, reward: float):
        """
        Update model after observing reward for (user, item).

        For known users:  updates W[user_id] and H[item_id] directly.
        For new users:    initialises a personal factor vector and updates it.
        Both:             updates global + personal bandit statistics.
        """
        item_id = int(item_id)

        # ---- Get or initialise user factor vector ----
        if user_id < self.n_users:
            w = self.W[user_id].copy()
        else:
            if user_id not in self.new_user_factors:
                # Initialise new user as mean of all known user factors
                # (better than random — leverages collective knowledge)
                self.new_user_factors[user_id] = self.W.mean(axis=0).copy()
                self.new_user_interactions[user_id] = []
            w = self.new_user_factors[user_id]
            self.new_user_interactions[user_id].append((item_id, reward))

        h = self.H[item_id]
        pred = float(np.dot(w, h))
        error = pred - reward

        # ---- OCO gradient step ----
        grad_w = error * h + self.reg * w
        grad_h = error * w + self.reg * h

        self._user_grad_norms[user_id] = float(np.linalg.norm(grad_w))

        if user_id < self.n_users:
            self.W[user_id] = w - self.lr * grad_w
        else:
            self.new_user_factors[user_id] = w - self.lr * grad_w

        self.H[item_id] = h - self.lr * grad_h

        # ---- Update global bandit statistics ----
        self.global_counts[item_id] += 1
        self.global_rewards[item_id] += reward

        # ---- Update per-user bandit statistics ----
        if user_id not in self.user_counts:
            self.user_counts[user_id] = np.ones(self.n_items, dtype=np.float64)
            self.user_rewards[user_id] = np.zeros(
                self.n_items, dtype=np.float64)
        self.user_counts[user_id][item_id] += 1
        self.user_rewards[user_id][item_id] += reward

        # ---- Track exploration bonus ----
        c_dyn = self._dynamic_c(user_id)
        bonus = c_dyn * np.sqrt(2.0 * np.log(self.t + 1) /
                                self.global_counts[item_id])
        self.exploration_bonus_history.append(bonus)
        self.t += 1

    # ------------------------------------------------------------------
    # Warm-start pretraining on known users
    # ------------------------------------------------------------------

    def pretrain(self, train_df, n_epochs: int = 5, verbose: bool = True):
        """Warm-start latent factors from training data before bandit loop."""
        records = train_df[["user_id", "item_id", "reward"]].values
        for epoch in range(n_epochs):
            np.random.shuffle(records)
            total_loss = 0.0
            for user_id, item_id, reward in records:
                user_id, item_id = int(user_id), int(item_id)
                pred = float(np.dot(self.W[user_id], self.H[item_id]))
                error = pred - reward
                total_loss += error ** 2
                self.W[user_id] -= self.lr * \
                    (error * self.H[item_id] + self.reg * self.W[user_id])
                self.H[item_id] -= self.lr * \
                    (error * self.W[user_id] + self.reg * self.H[item_id])
                # Also seed global statistics from training
                self.global_counts[item_id] += 1
                self.global_rewards[item_id] += reward
            if verbose:
                print(
                    f"  Pretrain epoch {epoch+1}/{n_epochs}  MSE={total_loss/len(records):.4f}")

    # ------------------------------------------------------------------
    # Regret tracking
    # ------------------------------------------------------------------

    def record_regret(self, optimal_reward: float, received_reward: float):
        self.regret_history.append(max(0.0, optimal_reward - received_reward))

    def cumulative_regret(self) -> np.ndarray:
        return np.cumsum(self.regret_history)

    # ------------------------------------------------------------------
    # Cold-start demo — show recommendations evolving for a new user
    # ------------------------------------------------------------------

    def cold_start_demo(self, new_user_id: int, k: int = 5) -> dict:
        """
        Simulate a new user arriving and interacting step by step.
        Returns recommendations at each phase so you can see how they evolve.
        Shows:
          - Phase 0: first recommendations (purely global)
          - Phase 1: after 1st, 2nd, 3rd rating (blending in)
          - Phase 2: after cold_start_k ratings (fully personalised)
        """
        results = {}

        # Phase 0 — brand new, no interactions
        recs_phase0 = self.recommend(new_user_id, k=k)
        results["phase_0_new_user"] = {
            "interactions": 0,
            "strategy": "Pure global UCB — popularity + exploration bonus",
            "recommendations": recs_phase0.tolist(),
        }

        # Simulate the user rating the top item from each recommendation
        rng = np.random.default_rng(42)
        for i in range(self.cold_start_k + 1):
            recs = self.recommend(new_user_id, k=k)
            simulated_reward = float(rng.uniform(
                0.3, 1.0))   # simulate a rating
            self.oco_update(new_user_id, int(recs[0]), simulated_reward)

            phase = self._cold_start_phase(new_user_id)
            n = self._interaction_count(new_user_id)
            strategy = {
                0: "Pure global UCB",
                1: f"Hybrid blend (α={n/self.cold_start_k:.1f})",
                2: "Full personalised UCB-OCO",
            }[phase]

            results[f"after_{n}_interactions"] = {
                "interactions": n,
                "phase": phase,
                "strategy": strategy,
                "recommendations": self.recommend(new_user_id, k=k).tolist(),
            }

        return results
