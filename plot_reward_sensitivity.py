"""
Reward-sensitivity chart: rule-based vs PPO (crash penalty -1) vs PPO (crash penalty -5),
for car and truck.

Reads results/eval_<vehicle>_episodes.csv and results/eval_<vehicle>_c5_episodes.csv
Writes results/reward_sensitivity.png and results/reward_sensitivity_table.csv
    python plot_reward_sensitivity.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

VEHICLES = ["car", "truck"]
GROUPS = [("rule", "Gap-acceptance rule", "#8a8a8a"),
          ("ppo_c1", "PPO, crash penalty -1", "#7fa7d9"),
          ("ppo_c5", "PPO, crash penalty -5", "#1f5fa8")]
METRICS = [("crashed", "Collision rate", 1), ("mean_speed", "Mean speed [m/s]", 1),
           ("min_gap", "Closest gap to another vehicle [m]", 1)]


def load(vehicle):
    parts = []
    f1 = f"results/eval_{vehicle}_episodes.csv"
    f5 = f"results/eval_{vehicle}_c5_episodes.csv"
    if os.path.exists(f1):
        d = pd.read_csv(f1)
        d["group"] = d.policy.map({"gap_acceptance": "rule", "ppo": "ppo_c1"})
        parts.append(d)
    if os.path.exists(f5):
        d = pd.read_csv(f5)
        d = d[d.policy == "ppo"].copy()
        d["group"] = "ppo_c5"
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts)
    d["vehicle"] = vehicle
    return d


def main():
    data = [d for d in (load(v) for v in VEHICLES) if d is not None]
    if not data:
        raise SystemExit("No results found. Run evaluate.py first.")
    df = pd.concat(data)
    per_seed = df.groupby(["vehicle", "group", "train_seed"]).mean(numeric_only=True).reset_index()

    table = per_seed.groupby(["vehicle", "group"]).agg(
        collision_rate=("crashed", "mean"), collision_std=("crashed", "std"),
        speed=("mean_speed", "mean"), speed_std=("mean_speed", "std"),
        min_gap=("min_gap", "mean"), min_gap_std=("min_gap", "std"),
        n_seeds=("train_seed", "count")).reset_index()
    table.to_csv("results/reward_sensitivity_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(table.to_string(index=False))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(5 * len(METRICS), 4))
    width = 0.26
    for ax, (col, label, _) in zip(axes, METRICS):
        for i, (g, glabel, color) in enumerate(GROUPS):
            means, stds = [], []
            for v in VEHICLES:
                vals = per_seed[(per_seed.vehicle == v) & (per_seed.group == g)][col]
                means.append(vals.mean() if len(vals) else 0)
                stds.append(vals.std() if len(vals) > 1 else 0)
            xs = [x + (i - 1) * width for x in range(len(VEHICLES))]
            ax.bar(xs, means, width, yerr=stds, capsize=3, color=color, label=glabel)
        ax.set_xticks(range(len(VEHICLES)))
        ax.set_xticklabels(VEHICLES)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Reward sensitivity: does a stronger crash penalty make the learned driver safer?", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("results/reward_sensitivity.png", dpi=150)
    print("Saved results/reward_sensitivity.png")


if __name__ == "__main__":
    main()
