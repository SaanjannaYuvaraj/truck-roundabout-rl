"""
Rule-based baseline: a simple gap-acceptance driver.

This is the "heuristic" you compare PPO against (like the heuristic baselines
in your PhD). Rule of thumb used by real drivers: slow down / wait if a vehicle
is close ahead or about to cut across you; otherwise speed up to the target.
Longer vehicles need bigger gaps, so the safe gap scales with ego length.
"""

import numpy as np


class GapAcceptancePolicy:
    def __init__(self, env, base_gap=12.0, time_gap=2.0):
        self.env = env
        self.base_gap = base_gap   # metres of clear space always required
        self.time_gap = time_gap   # extra seconds of headway at current speed
        idx = env.unwrapped.action_type.actions_indexes
        self.FASTER, self.SLOWER, self.IDLE = idx["FASTER"], idx["SLOWER"], idx["IDLE"]

    def act(self, obs=None):
        u = self.env.unwrapped
        ego = u.vehicle
        heading = np.array([np.cos(ego.heading), np.sin(ego.heading)])
        required = self.base_gap + ego.LENGTH + self.time_gap * ego.speed

        decision = self.FASTER
        for other in u.road.vehicles:
            if other is ego:
                continue
            rel = other.position - ego.position
            dist = float(np.linalg.norm(rel))
            if dist > 60:
                continue
            ahead = float(np.dot(rel, heading)) > -ego.LENGTH / 2   # in front of / beside the cab
            closing = float(np.dot(rel, other.velocity - ego.velocity)) < 0
            if ahead and dist < required:
                return self.SLOWER
            if closing and dist < 1.5 * required:
                decision = self.IDLE
        return decision
