"""
Combine all V4 results into summary tables and figures (run after everything has finished).

Inputs : results_v4/episodes_*.csv, runs/*/*monitor.csv
Outputs: results_v4/summary_v4.csv
         results_v4/fig_penalty_sweep.png   (collision / exit / speed / frozen vs crash penalty)
         results_v4/fig_training_curves.png (episode return vs timesteps, mean +- std over seeds)

    python analyse_v4.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import v4_common as C

OUT = "results_v4"
METRICS = ["crashed", "exited", "frozen", "timeout", "mean_speed", "stopped_frac", "min_gap"]


def load_episodes():
    files = glob.glob(os.path.join(OUT, "episodes_*.csv"))
    if not files:
        raise SystemExit("No results_v4/episodes_*.csv files found.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise(df):
    out = []
    for (veh, pol, pen), g in df.groupby(["vehicle", "policy", "penalty"]):
        if pol.startswith("rule"):
            pen = np.nan  # baselines do not depend on the PPO penalty
        per_seed = g.groupby("train_seed")[METRICS].mean()
        row = dict(vehicle=veh, policy=pol, penalty=pen, n_seeds=len(per_seed), n_episodes=len(g))
        for m in METRICS:
            row[f"{m}_mean"] = per_seed[m].mean()
            row[f"{m}_std"] = per_seed[m].std(ddof=1) if len(per_seed) > 1 else 0.0
        for m in ["crashed", "exited", "frozen"]:
            lo, hi = C.wilson(int(g[m].sum()), len(g))
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
        out.append(row)
    s = pd.DataFrame(out).drop_duplicates(subset=["vehicle", "policy", "penalty"])
    return s.sort_values(["vehicle", "policy", "penalty"])


def fig_penalty_sweep(s):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    panels = [("crashed", "Collision rate (%)", 100), ("exited", "Successful exit rate (%)", 100),
              ("mean_speed", "Mean speed (m/s)", 1), ("frozen", "Frozen episodes (%)", 100)]
    for r, veh in enumerate(["car", "truck"]):
        ppo = s[(s.vehicle == veh) & (s.policy == "ppo")].sort_values("penalty", ascending=False)
        for c, (m, lab, k) in enumerate(panels):
            ax = axes[r, c]
            if len(ppo):
                x = ppo.penalty.values
                ax.errorbar(x, ppo[f"{m}_mean"] * k, yerr=ppo[f"{m}_std"] * k, marker="o", capsize=3,
                            color="#1f5fa8", label="PPO (mean ± std over seeds)")
            for pol, col, ls in [("rule_original", "#8a8a8a", "--"), ("rule_tuned", "#d0632b", ":")]:
                b = s[(s.vehicle == veh) & (s.policy == pol)]
                if len(b):
                    ax.axhline(b[f"{m}_mean"].iloc[0] * k, color=col, ls=ls, lw=1.6,
                               label="Gap-acceptance (original)" if pol == "rule_original" else "Gap-acceptance (tuned)")
            ax.set_title(f"{veh.capitalize()}: {lab}", fontsize=10)
            ax.grid(alpha=.3)
            if r == 1:
                ax.set_xlabel("PPO collision penalty")
    axes[0, 0].invert_xaxis()  # shared x: -1 on the left, -5 on the right
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_penalty_sweep.png"), dpi=200)


def read_monitor(run_dir):
    parts = []
    for f in glob.glob(os.path.join(run_dir, "*monitor.csv")):
        d = pd.read_csv(f, skiprows=1)
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts).sort_values("t")
    d["timesteps"] = d["l"].cumsum()
    return d


def fig_training_curves():
    pat = re.compile(r"^(car|truck)(?:_c(\d+))?_seed(\d+)$")
    curves = {}
    for run_dir in sorted(glob.glob("runs/*_seed*")):
        m = pat.match(os.path.basename(run_dir))
        if not m:
            continue
        veh, pen, seed = m.group(1), -float(m.group(2) or 1), int(m.group(3))
        d = read_monitor(run_dir)
        if d is None:
            continue
        curves.setdefault((veh, pen), []).append(d)
    if not curves:
        print("No monitor files found in runs/ - skipping training curves.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    cmap = plt.get_cmap("viridis")
    for ax, veh in zip(axes, ["car", "truck"]):
        keys = sorted([k for k in curves if k[0] == veh], key=lambda k: -k[1])
        for i, k in enumerate(keys):
            grid = np.linspace(0, min(d.timesteps.max() for d in curves[k]), 100)
            ys = [np.interp(grid, d.timesteps, d.r.rolling(50, min_periods=1).mean()) for d in curves[k]]
            ys = np.array(ys)
            col = cmap(i / max(1, len(keys) - 1))
            ax.plot(grid, ys.mean(0), color=col, label=f"penalty {k[1]:g} (n={len(ys)})")
            ax.fill_between(grid, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=col, alpha=.15)
        ax.set_title(f"{veh.capitalize()}: training episode return", fontsize=11)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Episode return (rolling mean of 50)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_curves.png"), dpi=200)


def main():
    df = load_episodes()
    s = summarise(df)
    s.to_csv(os.path.join(OUT, "summary_v4.csv"), index=False)
    cols = ["vehicle", "policy", "penalty", "n_seeds", "n_episodes", "crashed_mean", "crashed_std",
            "exited_mean", "frozen_mean", "mean_speed_mean", "mean_speed_std", "min_gap_mean"]
    with pd.option_context("display.width", 220, "display.precision", 3):
        print(s[cols].to_string(index=False))
    fig_penalty_sweep(s)
    fig_training_curves()
    print("Saved results_v4/summary_v4.csv, fig_penalty_sweep.png, fig_training_curves.png")


if __name__ == "__main__":
    main()
