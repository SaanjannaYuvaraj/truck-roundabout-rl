"""
Shared helpers for the V4 experiments.

Episode metrics added in V4:
    exited        1 if the ego entered the roundabout and then left it through an exit (task completed)
    timeout       1 if the episode ended without a crash and without exiting
    stopped_frac  fraction of decision steps with speed < STOP_SPEED
    frozen        1 if the ego did not crash, did not exit and was stopped for >= FROZEN_FRAC of the episode

"Exited" is measured geometrically, so it does not depend on highway-env internals:
the ego must come within ENTER_MARGIN of the ring (distance to centre < R + ENTER_MARGIN)
and afterwards be more than EXIT_MARGIN beyond it (distance > R + EXIT_MARGIN).
Run check_geometry.py once to confirm the ring centre/radius and the episode duration.
"""

import numpy as np

from evaluate import min_gap  # correct rotated-rectangle body-to-body gap from V3

RING_CENTRE = np.array([0.0, 0.0])   # highway-env roundabout-v0 default
RING_RADIUS = 20.0                   # highway-env roundabout-v0 default [m]
ENTER_MARGIN = 6.0                   # [m] counts as "on the ring"
EXIT_MARGIN = 25.0                   # [m] counts as "left the ring"
STOP_SPEED = 0.5                     # [m/s]
FROZEN_FRAC = 0.5

EVAL_SEED_OFFSET = 10_000            # evaluation episodes (same seeds for every policy -> paired comparison)
TUNE_SEED_OFFSET = 20_000            # baseline-tuning episodes (never used for evaluation)

PENALTIES = [-1.0, -2.0, -3.0, -4.0, -5.0]


def tag(penalty):
    """Folder tag used by train_ppo.py: '' for -1, '_c2', '_c3', ... otherwise."""
    return "" if float(penalty) == -1.0 else f"_c{abs(float(penalty)):g}"


def run_episode(env, policy_fn, seed):
    obs, info = env.reset(seed=seed)
    total, steps, speeds, gaps = 0.0, 0, [], []
    done, crashed = False, False
    entered, exited = False, False
    start_dist = None
    min_dist = np.inf
    while not done:
        obs, r, terminated, truncated, info = env.step(policy_fn(obs))
        ego = env.unwrapped.vehicle
        d = float(np.linalg.norm(np.asarray(ego.position) - RING_CENTRE))
        if start_dist is None:
            start_dist = d
        min_dist = min(min_dist, d)
        if d < RING_RADIUS + ENTER_MARGIN:
            entered = True
        if entered and d > RING_RADIUS + EXIT_MARGIN:
            exited = True
        total += r
        steps += 1
        speeds.append(float(ego.speed))
        gaps.append(min_gap(env))
        crashed = crashed or bool(info.get("crashed", False))
        done = terminated or truncated
    speeds = np.array(speeds)
    stopped_frac = float(np.mean(speeds < STOP_SPEED))
    exited = int(exited and not crashed)
    frozen = int((not crashed) and (not exited) and stopped_frac >= FROZEN_FRAC)
    return dict(return_=total, crashed=int(crashed), exited=exited,
                timeout=int((not crashed) and (not exited)), frozen=frozen,
                steps=steps, mean_speed=float(speeds.mean()), stopped_frac=stopped_frac,
                min_gap=float(np.min(gaps)), entered=int(entered), start_dist=float(start_dist or 0.0),
                min_dist=float(min_dist))


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))
