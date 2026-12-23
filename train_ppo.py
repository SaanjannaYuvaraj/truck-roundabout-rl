"""
Train PPO on the truck roundabout environment (Stable-Baselines3).

Examples:
    python train_ppo.py --vehicle truck --seed 0 --timesteps 60000
    python train_ppo.py --vehicle car   --seed 0 --timesteps 60000

Outputs:
    runs/<vehicle>_seed<seed>/model.zip
    runs/<vehicle>_seed<seed>/monitor*.csv   (episode returns during training)
    runs/tb/                                 (TensorBoard logs)
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from truck_env import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", choices=["car", "rigid", "truck"], default="truck")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--n_envs", type=int, default=4)
    ap.add_argument("--collision_reward", type=float, default=-1.0,
                    help="crash penalty; e.g. -5 for the reward-sensitivity experiment")
    ap.add_argument("--duration", type=int, default=20,
                    help="episode length in seconds; must match evaluation (see check_geometry.py)")
    args = ap.parse_args()

    tag = "" if args.collision_reward == -1.0 else f"_c{abs(args.collision_reward):g}"
    name = f"{args.vehicle}{tag}_seed{args.seed}"
    run_dir = os.path.join("runs", name)
    os.makedirs(run_dir, exist_ok=True)

    vec_env = make_vec_env(
        lambda: make_env(args.vehicle, collision_reward=args.collision_reward, duration=args.duration),
        n_envs=args.n_envs,
        seed=args.seed,
        monitor_dir=run_dir,
        vec_env_cls=SubprocVecEnv,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs=dict(net_arch=[256, 256]),
        n_steps=256,            # per env -> 1024 samples per update with 4 envs
        batch_size=64,
        n_epochs=10,
        learning_rate=5e-4,
        gamma=0.8,              # short horizon, as in highway-env examples
        clip_range=0.2,
        verbose=1,
        seed=args.seed,
        tensorboard_log=os.path.join("runs", "tb"),
    )
    model.learn(total_timesteps=args.timesteps, tb_log_name=name)
    model.save(os.path.join(run_dir, "model"))
    print("Saved", os.path.join(run_dir, "model.zip"))


if __name__ == "__main__":
    main()
