"""Non-learning schedules used for comparison.

All baselines use the same crew capacity and the same regulatory masking.
"""
import numpy as np
from .scheduler import make_schedule
from .env import DAYS_PER_WEEK, COST_PER_KG_CH4, COST_PER_CREW_HOUR


class FixedSchedule:
    """Calendar-based program: required sites first, then spare capacity goes
    to whichever sites have waited longest, relative to their required interval
    (a round-robin calendar). It ignores what inspections find."""
    name = "Fixed schedule"

    def act(self, obs, env):
        return make_schedule(env.age / env.field.interval, env)


class RandomSchedule:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return make_schedule(self.rng.random(env.cfg.n_sites), env)


class GreedyRisk:
    """Rank sites by the estimated dollar value of methane leaking there now,
    minus the cost of driving there (similar in spirit to the risk-based
    prioritization of Wang et al., 2020). One-step, no learning."""
    name = "Greedy risk"

    def act(self, obs, env):
        rate, size = env.est_rate(), env.est_size()
        expected_kg_per_day = rate * size * env.age * DAYS_PER_WEEK / 2
        value = expected_kg_per_day * DAYS_PER_WEEK * COST_PER_KG_CH4
        travel = env.field.travel_hours * COST_PER_CREW_HOUR
        return make_schedule(value - travel, env)


class NoInspection:
    """Counterfactual with no LDAR program at all (ignores the regulation).
    Used only to measure how much methane each real program mitigates, for
    the cost-per-tonne-mitigated metric. Never a valid schedule."""
    name = "No inspections"

    def act(self, obs, env):
        return np.zeros(env.cfg.n_sites, bool)
