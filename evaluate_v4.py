"""
V4 evaluation: PPO models (any crash penalty, any number of seeds) on 300 unseen episodes,
plus (optionally) the original and the tuned gap-acceptance baselines on the SAME episodes.

All policies are scored in the same environment (default crash penalty -1), so results are comparable.

    # baselines only need evaluating once per vehicle:
    python evaluate_v4.py --vehicle truck --penalty -1 --seeds 0 1 2 3 4 --episodes 300 --duration 20 --with_baselines
    python evaluate_v4.py --vehicle truck --penalty -3 --seeds 0 1 2 3 4 --episodes 300 --duration 20

Output: results_v4/episodes_<vehicle>_p<penalty>.csv  (one row per episode)
"""

import argparse
import json
import os

import pandas as pd

from truck_env import make_env
from baseline_gap_acceptance import GapAcceptancePolicy
import v4_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", choices=["car", "truck"], default="truck")
    ap.add_argument("--penalty", type=float, default=-1.0, help="crash penalty the PPO models were trained with")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--duration", type=int, default=20)
    ap.add_argument("--with_baselines", action="store_true")
    args = ap.parse_args()
    os.makedirs("results_v4", exist_ok=True)
    seeds = [C.EVAL_SEED_OFFSET + e for e in range(args.episodes)]
    rows = []

    def evaluate(name, policy_fn, train_seed):
        env = make_env(args.vehicle, duration=args.duration)
        fn = policy_fn(env)
        for i, s in enumerate(seeds):
            rows.append(dict(vehicle=args.vehicle, penalty=args.penalty, policy=name, train_seed=train_seed,
                             episode=i, **C.run_episode(env, fn, s)))
        env.close()
        print(f"done {name} seed {train_seed}", flush=True)

    if args.with_baselines:
        evaluate("rule_original", lambda env: GapAcceptancePolicy(env).act, -1)
        tf = f"results_v4/tuned_baseline_{args.vehicle}.json"
        if os.path.exists(tf):
            p = json.load(open(tf))
            evaluate("rule_tuned", lambda env: GapAcceptancePolicy(env, p["base_gap"], p["time_gap"]).act, -1)
        else:
            print("No tuned baseline found - run tune_baseline.py first. Skipping rule_tuned.")

    from stable_baselines3 import PPO
    for s in args.seeds:
        path = os.path.join("runs", f"{args.vehicle}{C.tag(args.penalty)}_seed{s}", "model.zip")
        if not os.path.exists(path):
            print("Skipping missing model:", path)
            continue
        model = PPO.load(path)
        evaluate("ppo", lambda env: (lambda o: int(model.predict(o, deterministic=True)[0])), s)

    out = f"results_v4/episodes_{args.vehicle}_p{abs(args.penalty):g}{'_baselines' if args.with_baselines else ''}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()
