"""
Run this ONCE before the long V4 runs (takes about a minute).

It checks two things with the rule-based driver:
  1. that the ring centre/radius in v4_common.py are right (the ego should reach distance ~R from the centre), and
  2. that the episode is long enough for the truck to get through the roundabout and out.

If the truck's exit rate is low mainly because of timeouts, increase --duration
(e.g. 30) and use the SAME --duration for training, tuning and evaluation.

    python check_geometry.py --vehicle truck --duration 20 --episodes 20
"""

import argparse

import numpy as np

from truck_env import make_env
from baseline_gap_acceptance import GapAcceptancePolicy
import v4_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", choices=["car", "truck"], default="truck")
    ap.add_argument("--duration", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    env = make_env(args.vehicle, duration=args.duration)
    pol = GapAcceptancePolicy(env)
    rows = [C.run_episode(env, pol.act, C.TUNE_SEED_OFFSET + 5000 + ep) for ep in range(args.episodes)]
    min_d = [r["min_dist"] for r in rows]
    env.close()

    k = lambda key: sum(r[key] for r in rows)
    n = len(rows)
    print(f"vehicle={args.vehicle} duration={args.duration}s episodes={n}")
    print(f"start distance from centre: {np.mean([r['start_dist'] for r in rows]):.1f} m (mean)")
    print(f"closest approach to centre: {np.mean(min_d):.1f} m (mean)  <- should be close to RING_RADIUS={C.RING_RADIUS}")
    print(f"entered ring: {k('entered')}/{n}   exited: {k('exited')}/{n}   crashed: {k('crashed')}/{n}   timeout: {k('timeout')}/{n}")
    if k("timeout") > 0.3 * n:
        print("WARNING: many timeouts -> try a longer --duration for ALL V4 steps.")
    if np.mean(min_d) > C.RING_RADIUS + C.ENTER_MARGIN:
        print("WARNING: ego never got near the ring -> check RING_CENTRE / RING_RADIUS in v4_common.py.")


if __name__ == "__main__":
    main()
