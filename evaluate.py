"""
Evaluate PPO vs the gap-acceptance baseline on unseen episodes.

Examples:
    python evaluate.py --vehicle truck --seeds 0 1 2 --episodes 100
    python evaluate.py --vehicle truck --seeds 0 1 2 --episodes 100 --collision_reward -5   # models trained with -5
    python evaluate.py --vehicle truck --seeds 0 --episodes 3 --video                        # save mp4s

All policies are scored in the SAME environment (default crash penalty -1), so
returns, collision rates and speeds are directly comparable across experiments.

Metrics per episode:
    return_, crashed, steps, mean_speed,
    min_gap = closest edge-to-edge distance [m] between the ego body and any other vehicle body
              (0 means the bodies touched)

Outputs:
    results/eval_<vehicle>[_c5]_episodes.csv
    results/eval_<vehicle>[_c5]_summary.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from truck_env import make_env
from baseline_gap_acceptance import GapAcceptancePolicy

EVAL_SEED_OFFSET = 10_000   # evaluation episodes never reuse training seeds


# ---------------------------------------------------------------------------
# Correct body-to-body gap: distance between two rotated rectangles
# ---------------------------------------------------------------------------
def corners(v):
    """4 corners of a vehicle's rectangle (works for any heading)."""
    c, s = np.cos(v.heading), np.sin(v.heading)
    fwd, side = np.array([c, s]), np.array([-s, c])
    hl, hw = v.LENGTH / 2.0, v.WIDTH / 2.0
    p = np.asarray(v.position, dtype=float)
    return np.array([p + hl * fwd + hw * side, p + hl * fwd - hw * side,
                     p - hl * fwd - hw * side, p - hl * fwd + hw * side])


def _inside(pt, poly):
    signs = []
    for i in range(4):
        a, b = poly[i], poly[(i + 1) % 4]
        signs.append((b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]))
    signs = np.array(signs)
    return bool(np.all(signs >= 0) or np.all(signs <= 0))


def _pt_seg(pt, a, b):
    ab = b - a
    t = np.clip(np.dot(pt - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(pt - (a + t * ab)))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segs_cross(a, b, c, d):
    return (_cross(a, b, c) * _cross(a, b, d) <= 0) and (_cross(c, d, a) * _cross(c, d, b) <= 0)


def rect_distance(p, q):
    if any(_inside(x, q) for x in p) or any(_inside(x, p) for x in q):
        return 0.0
    if any(_segs_cross(p[i], p[(i + 1) % 4], q[j], q[(j + 1) % 4]) for i in range(4) for j in range(4)):
        return 0.0
    d = min(_pt_seg(x, q[i], q[(i + 1) % 4]) for x in p for i in range(4))
    return min(d, min(_pt_seg(x, p[i], p[(i + 1) % 4]) for x in q for i in range(4)))


def min_gap(env):
    u = env.unwrapped
    ego = u.vehicle
    pe = corners(ego)
    best = np.inf
    for o in u.road.vehicles:
        if o is ego:
            continue
        # quick skip for far-away vehicles
        if np.linalg.norm(np.asarray(o.position) - np.asarray(ego.position)) > 40:
            continue
        best = min(best, rect_distance(pe, corners(o)))
    return float(best) if np.isfinite(best) else 40.0


# ---------------------------------------------------------------------------
def run_episode(env, policy_fn, seed):
    obs, info = env.reset(seed=seed)
    total, steps, speeds, gaps = 0.0, 0, [], []
    done, crashed = False, False
    while not done:
        action = policy_fn(obs)
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        steps += 1
        speeds.append(env.unwrapped.vehicle.speed)
        gaps.append(min_gap(env))
        crashed = crashed or bool(info.get("crashed", False))
        done = terminated or truncated
    return dict(return_=total, crashed=int(crashed), steps=steps,
                mean_speed=float(np.mean(speeds)), min_gap=float(np.min(gaps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", choices=["car", "rigid", "truck"], default="truck")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2], help="training seeds of PPO models")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--collision_reward", type=float, default=-1.0,
                    help="which trained models to load (the crash penalty they were trained with)")
    ap.add_argument("--video", action="store_true", help="record a few episodes to videos/")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    tag = "" if args.collision_reward == -1.0 else f"_c{abs(args.collision_reward):g}"
    render_mode = "rgb_array" if args.video else None
    rows = []

    def new_env(video_name):
        env = make_env(args.vehicle, render_mode=render_mode)   # default reward for fair scoring
        if args.video:
            from gymnasium.wrappers import RecordVideo
            env = RecordVideo(env, f"videos/{video_name}", episode_trigger=lambda e: True)
        return env

    # --- baseline ---
    env = new_env(f"{args.vehicle}_baseline")
    base = GapAcceptancePolicy(env)
    for ep in range(args.episodes):
        res = run_episode(env, lambda o: base.act(o), EVAL_SEED_OFFSET + ep)
        rows.append(dict(policy="gap_acceptance", train_seed=-1, episode=ep, **res))
    env.close()

    # --- PPO models ---
    from stable_baselines3 import PPO
    for s in args.seeds:
        path = os.path.join("runs", f"{args.vehicle}{tag}_seed{s}", "model.zip")
        if not os.path.exists(path):
            print("Skipping missing model:", path)
            continue
        model = PPO.load(path)
        env = new_env(f"{args.vehicle}{tag}_ppo_seed{s}")
        for ep in range(args.episodes):
            res = run_episode(env, lambda o: int(model.predict(o, deterministic=True)[0]),
                              EVAL_SEED_OFFSET + ep)
            rows.append(dict(policy="ppo", train_seed=s, episode=ep, **res))
        env.close()

    df = pd.DataFrame(rows)
    df.insert(0, "crash_penalty", args.collision_reward)
    df.to_csv(f"results/eval_{args.vehicle}{tag}_episodes.csv", index=False)

    per_seed = df.groupby(["policy", "train_seed"]).mean(numeric_only=True).reset_index()
    summary = per_seed.groupby("policy").agg(
        collision_rate_mean=("crashed", "mean"), collision_rate_std=("crashed", "std"),
        return_mean=("return_", "mean"), return_std=("return_", "std"),
        speed_mean=("mean_speed", "mean"), speed_std=("mean_speed", "std"),
        min_gap_mean=("min_gap", "mean"), min_gap_std=("min_gap", "std"),
        n_seeds=("train_seed", "count"),
    ).reset_index()
    summary.insert(0, "crash_penalty", args.collision_reward)
    summary.insert(0, "vehicle", args.vehicle)
    summary.to_csv(f"results/eval_{args.vehicle}{tag}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
