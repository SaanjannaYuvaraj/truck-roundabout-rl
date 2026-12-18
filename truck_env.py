"""
Roundabout environment with a long, slow "truck" as the ego vehicle.

Built on highway-env's `roundabout-v0`. The ego vehicle is made longer, wider
and slower so that it behaves more like a heavy goods vehicle. This is a RIGID
long-vehicle proxy: the articulation (trailer) itself is modelled separately in
trailer_kinematics.py. Say this honestly in your README / interview.

Use:
    from truck_env import make_env
    env = make_env(length=16.5, seed=0)
"""

import gymnasium as gym
import numpy as np

import highway_env  # noqa: F401  (registers the environments)
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
gym.logger.min_level = 40

try:  # gymnasium >= 1.0 prefers explicit registration
    gym.register_envs(highway_env)
except AttributeError:
    pass


# Vehicle presets: length [m], width [m], target speeds the agent can choose [m/s]
PRESETS = {
    "car":   dict(length=5.0,  width=2.0, speeds=[0.0, 8.0, 16.0]),
    "rigid": dict(length=10.0, width=2.5, speeds=[0.0, 5.0, 10.0]),
    "truck": dict(length=16.5, width=2.55, speeds=[0.0, 4.0, 8.0]),
}


def env_config(duration=20, collision_reward=-1.0):
    """highway-env config. Duration is longer than the default because trucks are slower."""
    return {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 15,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "absolute": False,
        },
        "action": {"type": "DiscreteMetaAction"},  # LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER
        "duration": duration,           # seconds (policy_frequency = 1 Hz by default)
        "collision_reward": collision_reward,
        "high_speed_reward": 0.2,
        "lane_change_reward": -0.05,
        "normalize_reward": True,
    }


class TruckEgoWrapper(gym.Wrapper):
    """After every reset, resize the ego vehicle and restrict its speed set."""

    def __init__(self, env, length=16.5, width=2.55, speeds=(0.0, 4.0, 8.0)):
        super().__init__(env)
        self.length = float(length)
        self.width = float(width)
        self.speeds = np.array(speeds, dtype=float)

    def _make_truck(self):
        v = self.env.unwrapped.vehicle
        v.LENGTH = self.length
        v.WIDTH = self.width
        v.diagonal = float(np.sqrt(self.length ** 2 + self.width ** 2))  # used by collision checks
        if hasattr(v, "target_speeds"):
            v.target_speeds = self.speeds
            v.speed = min(v.speed, float(self.speeds[-1]))
            v.speed_index = v.speed_to_index(v.speed)
            v.target_speed = v.index_to_speed(v.speed_index)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._make_truck()
        # recompute the observation so it reflects the resized ego
        obs = self.env.unwrapped.observation_type.observe()
        return obs, info


def make_env(vehicle="truck", seed=None, duration=20, render_mode=None, collision_reward=-1.0):
    """collision_reward: crash penalty. More negative = safety weighted more heavily vs speed."""
    p = PRESETS[vehicle]
    env = gym.make("roundabout-v0", config=env_config(duration, collision_reward), render_mode=render_mode)
    env = TruckEgoWrapper(env, p["length"], p["width"], p["speeds"])
    if seed is not None:
        env.reset(seed=seed)
    return env


if __name__ == "__main__":
    # quick smoke test: random actions for one episode
    env = make_env("truck", seed=0)
    obs, info = env.reset(seed=0)
    ego = env.unwrapped.vehicle
    print(f"Ego length={ego.LENGTH} m, width={ego.WIDTH} m, speeds={getattr(ego, 'target_speeds', None)}")
    print("Observation shape:", obs.shape)
    total, done, steps = 0.0, False, 0
    while not done:
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        total += r
        steps += 1
        done = terminated or truncated
    print(f"Random policy: steps={steps}, return={total:.2f}, crashed={info.get('crashed')}")
