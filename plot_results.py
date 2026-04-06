"""
plot_results.py
---------------
Generates all 4 required result plots:
  1. Cumulative Regret vs. Time (log scale)  — proves O(log T)
  2. Precision@K vs. Epochs — UCB-OCO vs SGD-MF vs baselines
  3. Convergence Speed comparison bar chart
  4. Exploration Bonus decay over time
"""

import os
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.use("Agg")

PLOT_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

COLORS = {
    "UCB-OCO":    "#3266AD",
    "SGD-MF":     "#E8593C",
    "Random":     "#888780",
    "Popularity": "#5DCAA5",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})


# ======================================================================
# Plot 1: Cumulative Regret (FIXED)
# ======================================================================

def plot_regret(
    ucb_regret: np.ndarray,
    title: str = "Cumulative Regret vs. Time",
    save: bool = True,
) -> str:

    fig, ax = plt.subplots(figsize=(8, 5))
    ucb_regret = np.array(ucb_regret, dtype=np.float64)

    # Guard: if empty or all zero, abort with clear message
    if len(ucb_regret) == 0 or ucb_regret[-1] < 1e-9:
        print("  WARNING: regret array is empty or all-zero. Check that record_regret() is being called.")
        plt.close(fig)
        return ""

    T = len(ucb_regret)
    t = np.arange(1, T + 1, dtype=np.float64)

    # Remove leading zeros so log scale doesn't break
    first_nonzero = np.argmax(ucb_regret > 0)
    t_plot = t[first_nonzero:]
    r_plot = ucb_regret[first_nonzero:]

    ax.plot(t_plot, r_plot,
            color=COLORS["UCB-OCO"], lw=2.5, label="UCB-OCO", zorder=3)

    # Reference lines — anchored at first non-zero point
    anchor = r_plot[0]
    log_ref = anchor * np.log(t_plot + 1) / max(np.log(t_plot[0] + 2), 1e-9)
    linear_ref = np.linspace(anchor, r_plot[-1] * 1.8, len(t_plot))

    ax.plot(t_plot, log_ref,    color="#BA7517", lw=1.8,
            ls="--", label="O(log T) reference", zorder=2)
    ax.plot(t_plot, linear_ref, color="#A32D2D", lw=1.4,
            ls=":",  label="O(T) linear reference", zorder=1)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Round t (log scale)")
    ax.set_ylabel("Cumulative Regret R(T)")
    ax.set_title(title)
    ax.legend(frameon=False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "1_cumulative_regret.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Plot 2: Precision@K over epochs/rounds
# ======================================================================

def plot_precision_at_k(
    histories: dict,
    k: int = 10,
    eval_rounds: list = None,
    title: str = None,
    save: bool = True,
) -> str:
    fig, ax = plt.subplots(figsize=(9, 5))

    for model_name, pk_hist in histories.items():
        if not pk_hist:
            continue
        xs = (
            eval_rounds
            if eval_rounds and len(eval_rounds) == len(pk_hist)
            else list(range(1, len(pk_hist) + 1))
        )
        color = COLORS.get(model_name, "#333")
        lw = 2.5 if model_name == "UCB-OCO" else 1.8
        ax.plot(xs, pk_hist, color=color, lw=lw, label=model_name)

    ax.set_xlabel("Epoch / Round")
    ax.set_ylabel(f"Precision@{k}")
    ax.set_title(title or f"Precision@{k} Over Training")
    ax.legend(frameon=False)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, f"2_precision_at_{k}.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Plot 3: Convergence Speed bar chart
# ======================================================================

def plot_convergence_speed(
    convergence_epochs: dict,
    target_pct: float = 0.8,
    save: bool = True,
) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))

    names = list(convergence_epochs.keys())
    values = [max(v, 1) for v in convergence_epochs.values()]
    colors = [COLORS.get(n, "#888") for n in names]

    bars = ax.bar(names, values, color=colors, width=0.5,
                  edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(val), ha="center", va="bottom", fontsize=10
        )

    ax.set_ylabel(f"Rounds/Epochs to reach {int(target_pct*100)}% of peak P@K")
    ax.set_title("Convergence Speed Comparison")
    ax.set_ylim(0, max(values) * 1.3)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "3_convergence_speed.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Plot 4: Exploration Bonus Decay
# ======================================================================

def plot_exploration_bonus(
    bonus_history: list,
    window: int = 50,
    save: bool = True,
) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    bonuses = np.array(bonus_history, dtype=np.float64)

    if len(bonuses) == 0:
        print("  WARNING: bonus history empty — skipping bonus plot.")
        plt.close(fig)
        return ""

    t = np.arange(1, len(bonuses) + 1, dtype=np.float64)

    if len(bonuses) > window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(bonuses, kernel, mode="valid")
        t_smooth = t[window - 1:]
    else:
        smoothed = bonuses
        t_smooth = t

    ax.plot(t_smooth, smoothed,
            color=COLORS["UCB-OCO"], lw=2, label="Exploration bonus (rolling avg)")

    if len(smoothed) > 1 and smoothed[0] > 0:
        ref = smoothed[0] * np.sqrt(np.log(t_smooth + 1) /
                                    max(np.log(t_smooth[0] + 2), 1e-9))
        ax.plot(t_smooth, ref, color="#BA7517", lw=1.5,
                ls="--", label="√(log t) reference")

    ax.set_xlabel("Round t")
    ax.set_ylabel("Exploration Bonus")
    ax.set_title("Exploration Bonus Decay Over Time")
    ax.legend(frameon=False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "4_exploration_bonus.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Combined summary figure (all 4 in one grid)
# ======================================================================

def plot_summary_grid(
    ucb_regret,
    pk_histories,
    convergence_epochs,
    bonus_history,
    k: int = 10,
    eval_rounds: list = None,
    save: bool = True,
) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("UCB-OCO vs Baselines — MovieLens 100K", fontsize=13, y=1.01)

    ucb_regret = np.array(ucb_regret, dtype=np.float64)

    # --- Plot 1: Regret ---
    ax = axes[0, 0]
    if len(ucb_regret) > 0 and ucb_regret[-1] > 1e-9:
        t = np.arange(1, len(ucb_regret) + 1, dtype=np.float64)
        first_nz = np.argmax(ucb_regret > 0)
        t_p = t[first_nz:]
        r_p = ucb_regret[first_nz:]
        ax.plot(t_p, r_p, color=COLORS["UCB-OCO"], lw=2, label="UCB-OCO")
        anchor = r_p[0]
        log_ref = anchor * np.log(t_p + 1) / max(np.log(t_p[0] + 2), 1e-9)
        ax.plot(t_p, log_ref, color="#BA7517",
                lw=1.5, ls="--", label="O(log T)")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Cumulative Regret")
    ax.set_title("Cumulative Regret (log-log)")
    ax.legend(frameon=False, fontsize=9)

    # --- Plot 2: P@K ---
    ax = axes[0, 1]
    for model_name, pk_hist in pk_histories.items():
        if not pk_hist:
            continue
        xs = (
            eval_rounds
            if eval_rounds and len(eval_rounds) == len(pk_hist)
            else list(range(1, len(pk_hist) + 1))
        )
        lw = 2.5 if model_name == "UCB-OCO" else 1.8
        ax.plot(xs, pk_hist, color=COLORS.get(
            model_name, "#333"), lw=lw, label=model_name)
    ax.set_xlabel("Round")
    ax.set_ylabel(f"P@{k}")
    ax.set_title(f"Precision@{k} Comparison")
    ax.legend(frameon=False, fontsize=9)

    # --- Plot 3: Convergence ---
    ax = axes[1, 0]
    names = list(convergence_epochs.keys())
    values = [max(v, 1) for v in convergence_epochs.values()]
    bars = ax.bar(names, values, color=[COLORS.get(n, "#888") for n in names],
                  width=0.5, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Rounds to 80% peak P@K")
    ax.set_title("Convergence Speed")
    ax.set_ylim(0, max(values) * 1.3)

    # --- Plot 4: Exploration Bonus ---
    ax = axes[1, 1]
    bonuses = np.array(bonus_history, dtype=np.float64)
    if len(bonuses) > 0:
        t_b = np.arange(1, len(bonuses) + 1, dtype=np.float64)
        window = 50
        if len(bonuses) > window:
            smoothed = np.convolve(bonuses, np.ones(
                window) / window, mode="valid")
            t_smooth = t_b[window - 1:]
        else:
            smoothed, t_smooth = bonuses, t_b
        ax.plot(t_smooth, smoothed,
                color=COLORS["UCB-OCO"], lw=2, label="Bonus (smoothed)")
        if smoothed[0] > 0:
            ref = smoothed[0] * np.sqrt(np.log(t_smooth + 1) /
                                        max(np.log(t_smooth[0] + 2), 1e-9))
            ax.plot(t_smooth, ref, color="#BA7517",
                    lw=1.5, ls="--", label="√(log t) ref")
        ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("Round")
    ax.set_ylabel("Exploration Bonus")
    ax.set_title("Bonus Decay")

    for a in axes.flat:
        a.grid(True, alpha=0.3, linestyle="--")
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "0_summary_grid.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Plot 5: Cold-start evolution — NEW
# ======================================================================

def plot_cold_start_evolution(
    demo_results: dict,
    save: bool = True,
) -> str:
    """
    Bar chart showing how the recommendation strategy shifts
    from global UCB → hybrid → personalised as a new user interacts.
    X-axis = number of interactions, Y-axis = strategy blend (%).
    """
    fig, ax = plt.subplots(figsize=(9, 4))

    interactions = []
    global_pct = []
    personal_pct = []

    for key, info in demo_results.items():
        n = info["interactions"]
        phase = info.get("phase", 0)
        interactions.append(n)
        if phase == 0:
            global_pct.append(100)
            personal_pct.append(0)
        elif phase == 1:
            alpha = n / max([v.get("interactions", 1)
                             for v in demo_results.values()
                             if v.get("phase", 0) == 2][:1] or [5])
            alpha = min(alpha, 1.0)
            global_pct.append(round((1 - alpha) * 100))
            personal_pct.append(round(alpha * 100))
        else:
            global_pct.append(0)
            personal_pct.append(100)

    x = np.arange(len(interactions))
    width = 0.6

    bars1 = ax.bar(x, global_pct,   width, label="Global UCB (population)",
                   color=COLORS["Popularity"], alpha=0.85)
    bars2 = ax.bar(x, personal_pct, width, bottom=global_pct,
                   label="Personal UCB-OCO", color=COLORS["UCB-OCO"], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} interaction{'s' if n != 1 else ''}" for n in interactions],
                       fontsize=9)
    ax.set_ylabel("Strategy blend (%)")
    ax.set_title("Cold-start: how recommendations evolve for a new user")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=9)

    # Phase labels
    phase_labels = {0: "Phase 0\nPure global",
                    1: "Phase 1\nHybrid", 2: "Phase 2\nPersonal"}
    for i, (n, info) in enumerate(zip(interactions, demo_results.values())):
        phase = info.get("phase", 0)
        label = phase_labels.get(phase, "")
        ax.text(i, 105, label, ha="center", va="bottom", fontsize=7,
                color="#888780")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "5_cold_start_evolution.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ======================================================================
# Plot 5: Cold-Start Lifecycle (NEW)
# ======================================================================

def plot_cold_start_lifecycle(
    cold_start_results: dict,
    save: bool = True,
) -> str:
    """
    Plot reward progression for new users across cold-start stages.
    Shows how recommendations improve as the user provides more feedback.
    Stage 1 = Cold (global UCB), Stage 2 = Warming, Stage 3 = Full UCB-OCO
    """
    import pandas as pd

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Cold-Start: New User Recommendation Lifecycle", fontsize=13)

    stage_colors = {
        "Cold (global UCB)":   "#888780",
        "Warming (hybrid)":    "#EF9F27",
        "Full UCB-OCO":        "#3266AD",
    }

    # --- Left: reward per round for each new user ---
    ax = axes[0]
    for uid, df in cold_start_results.items():
        ax.plot(df["round"], df["reward"], lw=1.8, alpha=0.8, label=uid)

    # Shade stage regions using first user's data as reference
    first_df = list(cold_start_results.values())[0]
    stage_boundaries = first_df.groupby(
        "stage_name")["round"].agg(["min", "max"])
    shade_colors = {"Cold (global UCB)": "#F1EFE8",
                    "Warming (hybrid)": "#FAEEDA", "Full UCB-OCO": "#E6F1FB"}
    for stage_name, row in stage_boundaries.iterrows():
        color = shade_colors.get(stage_name, "#F1EFE8")
        ax.axvspan(row["min"] - 0.5, row["max"] + 0.5,
                   alpha=0.25, color=color, zorder=0)
        ax.text(
            (row["min"] + row["max"]) / 2, 0.02,
            stage_name.split("(")[0].strip(),
            ha="center", va="bottom", fontsize=8,
            color={"Cold (global UCB)": "#5F5E5A", "Warming (hybrid)": "#854F0B",
                   "Full UCB-OCO": "#185FA5"}.get(stage_name, "#333"),
        )

    ax.set_xlabel("Interaction round")
    ax.set_ylabel("Reward received")
    ax.set_title("Reward per round — 3 new users")
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, 1.05)

    # --- Right: average reward per stage (bar chart) ---
    ax = axes[1]
    all_df = pd.concat(cold_start_results.values(), ignore_index=True)

    stage_order = ["Cold (global UCB)", "Warming (hybrid)", "Full UCB-OCO"]
    stage_means = []
    stage_stds = []
    labels_present = []

    for s in stage_order:
        subset = all_df[all_df["stage_name"] == s]["reward"]
        if len(subset) > 0:
            stage_means.append(subset.mean())
            stage_stds.append(subset.std())
            labels_present.append(s)

    x = np.arange(len(labels_present))
    bars = ax.bar(
        x, stage_means,
        yerr=stage_stds,
        color=[{"Cold (global UCB)": "#888780", "Warming (hybrid)": "#EF9F27",
                "Full UCB-OCO": "#3266AD"}.get(s, "#888") for s in labels_present],
        width=0.5, capsize=4, edgecolor="white",
    )

    for bar, val in zip(bars, stage_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s.split("(")[0].strip()
                       for s in labels_present], fontsize=10)
    ax.set_ylabel("Average reward")
    ax.set_title("Avg reward by stage (all new users)")
    ax.set_ylim(0, 1.1)

    for a in axes:
        a.grid(True, alpha=0.3, linestyle="--")
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "5_cold_start_lifecycle.png")
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path
