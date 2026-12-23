"""
Tune the gap-acceptance baseline on SEPARATE tuning episodes (seeds 20000+), so the
comparison with PPO on the evaluation episodes (seeds 10000+) is fair.

Grid: base_gap x time_gap. Objective: exit rate - 2 * collision rate (ties -> higher speed).
Output: results_v4/tuned_baseline_<vehicle>.json and results_v4/tuning_<vehicle>.csv

    python tune_baseline.py --vehicle truck --duration 20 --episodes 50
"""

import argparse
import itertools
import json
import os

import pandas as pd

from truck_env import make_env
from baseline_gap_acceptance import GapAcceptancePolicy
import v4_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", choices=["car", "truck"], default="truck")
    ap.add_argument("--duration", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--base_gaps", type=float, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--time_gaps", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5])
    args = ap.parse_args()
    os.makedirs("results_v4", exist_ok=True)

    env = make_env(args.vehicle, duration=args.duration)
    rows = []
    for bg, tg in itertools.product(args.base_gaps, args.time_gaps):
        pol = GapAcceptancePolicy(env, base_gap=bg, time_gap=tg)
        eps = [C.run_episode(env, pol.act, C.TUNE_SEED_OFFSET + e) for e in range(args.episodes)]
        df = pd.DataFrame(eps)
        row = dict(base_gap=bg, time_gap=tg, collision_rate=df.crashed.mean(), exit_rate=df.exited.mean(),
                   frozen_rate=df.frozen.mean(), speed=df.mean_speed.mean())
        row["objective"] = row["exit_rate"] - 2 * row["collision_rate"]
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
    env.close()

    t = pd.DataFrame(rows).sort_values(["objective", "speed"], ascending=False)
    t.to_csv(f"results_v4/tuning_{args.vehicle}.csv", index=False)
    best = t.iloc[0]
    out = dict(vehicle=args.vehicle, base_gap=float(best.base_gap), time_gap=float(best.time_gap),
               duration=args.duration, tuning_episodes=args.episodes,
               objective="exit_rate - 2*collision_rate", tuning_seed_offset=C.TUNE_SEED_OFFSET)
    with open(f"results_v4/tuned_baseline_{args.vehicle}.json", "w") as f:
        json.dump(out, f, indent=2)
    print("BEST:", out)


if __name__ == "__main__":
    main()
