"""
Plot PPO vs gap-acceptance across vehicle types (car / rigid / truck).

Reads results/eval_*_episodes.csv and writes results/comparison.png
    python plot_results.py
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRICS = [("crashed", "Collision rate"), ("mean_speed", "Mean speed [m/s]"),
           ("min_gap", "Closest gap [m]"), ("return_", "Episode return")]
COLORS = {"gap_acceptance": "#8a8a8a", "ppo": "#1f5fa8"}
ORDER = ["car", "rigid", "truck"]


def main():
    # only the main experiment (crash penalty -1); reward-sensitivity files contain "_c"
    files = [f for f in glob.glob("results/eval_*_episodes.csv") if "_c" not in os.path.basename(f)]
    if not files:
        raise SystemExit("No results found. Run evaluate.py first.")
    df = pd.concat([pd.read_csv(f).assign(vehicle=os.path.basename(f).split("_")[1]) for f in files])
    per_seed = df.groupby(["vehicle", "policy", "train_seed"]).mean(numeric_only=True).reset_index()
    vehicles = [v for v in ORDER if v in per_seed.vehicle.unique()]
    policies = ["gap_acceptance", "ppo"]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.6))
    width = 0.38
    for ax, (col, label) in zip(axes, METRICS):
        for i, pol in enumerate(policies):
            means, stds = [], []
            for v in vehicles:
                vals = per_seed[(per_seed.vehicle == v) & (per_seed.policy == pol)][col]
                means.append(vals.mean() if len(vals) else 0)
                stds.append(vals.std() if len(vals) > 1 else 0)
            xs = [x + (i - 0.5) * width for x in range(len(vehicles))]
            ax.bar(xs, means, width, yerr=stds, capsize=3, color=COLORS[pol],
                   label="PPO (mean ± std over seeds)" if pol == "ppo" else "Gap-acceptance rule")
        ax.set_xticks(range(len(vehicles)))
        ax.set_xticklabels(vehicles)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Roundabout behaviour: learned (PPO) vs rule-based, by vehicle length", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("results/comparison.png", dpi=150)
    print("Saved results/comparison.png")


if __name__ == "__main__":
    main()
