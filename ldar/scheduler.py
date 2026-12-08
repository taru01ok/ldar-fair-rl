"""Turn per-site scores into a valid weekly schedule.

Every policy in this project, learned or not, goes through the same rule:
  1. Sites due this week under the regulation are always scheduled first
     (action masking, so learned agents can never skip a required inspection).
  2. Remaining crew capacity goes to the highest-scoring other sites.
"""
import numpy as np


def make_schedule(scores, env, rng=None, epsilon=0.0, min_score=None):
    n, k = env.cfg.n_sites, env.cfg.capacity
    action = np.zeros(n, bool)
    due = env.required_mask()
    due_idx = np.where(due)[0]
    if len(due_idx) > k:  # infeasible week: most overdue first (counted as violations)
        due_idx = due_idx[np.argsort(-env.age[due_idx], kind="stable")][:k]
    action[due_idx] = True

    # Earliest-deadline-first lookahead: if more sites come due in the next
    # few weeks than the crew can handle, pull the most urgent ones forward
    # now so no future week is overloaded.
    for h in range(1, 5):
        free = k - action.sum()
        if free <= 0:
            break
        pending = np.where(~action & (env.age + 1 + h >= env.field.interval))[0]
        excess = len(pending) - k * h
        if excess > 0:
            slack = env.field.interval[pending] - env.age[pending]
            action[pending[np.argsort(slack, kind="stable")][:min(excess, free)]] = True

    free = k - action.sum()
    cand = np.where(~action)[0]
    if free <= 0 or len(cand) == 0:
        return action
    s = np.asarray(scores, float)[cand]
    if min_score is not None:          # optional: leave capacity unused if nothing is worth it
        keep = s > min_score
        cand, s = cand[keep], s[keep]
    if rng is not None and epsilon > 0 and rng.random() < epsilon:
        pick = rng.choice(cand, size=min(free, len(cand)), replace=False)
    else:
        pick = cand[np.argsort(-s, kind="stable")][:free]
    action[pick] = True
    return action
