"""Reinforcement learning agents for weekly inspection scheduling.

The full problem (choose k of N sites every week) has a combinatorial action
space, so both agents use the standard *per-site decomposition* used for
restless bandits (Whittle, 1988; Avrachenkov and Borkar, 2022):

  * Every site is treated as its own small MDP with actions
    a = 0 (wait) or a = 1 (inspect this week), and a per-site reward
        r_i = -(cost of methane leaking at site i this week + travel cost if inspected)
              - lambda_cap * a                         (price of using crew capacity)
              - lambda_g * kappa * leak_days_i          (fairness agent only)
  * One Q-function is shared by all sites (they differ through their features).
  * Each week, the "index" Q(s,1) - Q(s,0) says how much inspecting now is
    worth compared with waiting. Required sites are scheduled first; the
    rest of the capacity goes to the sites with the highest index.
  * lambda_cap is a Lagrange multiplier for the capacity constraint,
    updated by dual ascent so that about as many sites "want" inspection as
    the crew can actually visit.
  * The fair agents add Lagrange multipliers lambda_g on a constraint between
    the two community groups (a constrained MDP, Altman 1999), also updated by
    dual ascent:
      - fairness="mean": mean leak duration(group g) - mean(other group) <= epsilon,
        penalising every leak-day in the group that is behind;
      - fairness="tail": 90th-percentile leak duration(group g) - (other group) <= epsilon,
        penalising only leak-days of leaks already open more than 30 days,
        i.e. the longest-running leaks in the worst-off group.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from .scheduler import make_schedule

GAMMA = 0.9
KAPPA = 0.01   # $k of fairness penalty per leak-day, per unit of lambda_g


# --------------------------------------------------------------------------
# Shared training loop
# --------------------------------------------------------------------------
class _IndexAgent:
    name = "agent"

    def __init__(self, fair=False, eps_days=3.0, seed=0, fairness="mean"):
        self.fair = fair
        self.fairness = fairness
        self.eps_days = eps_days
        self.lam_cap = 0.0
        self.lam_g = np.zeros(2)
        self.rng = np.random.default_rng(seed)
        self.history = []

    # subclasses implement: index(obs, env), observe(...), end_episode()
    def act(self, obs, env, epsilon=0.0):
        return make_schedule(self.index(obs, env), env, rng=self.rng, epsilon=epsilon)

    def penalised_days(self, info):
        return info["site_old_leak_days"] if self.fairness == "tail" else info["site_leak_days"]

    def site_reward(self, cost, a, leak_days, group):
        r = -cost - self.lam_cap * a
        if self.fair:
            r = r - self.lam_g[group] * KAPPA * leak_days
        return r

    def dual_update(self, env, summary, positive_index_rate):
        # capacity price: aim for the number of sites with a positive index
        # to match the spare capacity left after required inspections
        spare = env.cfg.capacity - (1.0 / env.field.interval).sum()
        self.lam_cap = max(0.0, self.lam_cap + 0.02 * (positive_index_rate - spare))
        if self.fair:
            key = "p90" if self.fairness == "tail" else "dur"
            d0, d1 = summary[f"{key}_g0"], summary[f"{key}_g1"]
            self.lam_g[1] = max(0.0, self.lam_g[1] + 0.05 * (d1 - d0 - self.eps_days))
            self.lam_g[0] = max(0.0, self.lam_g[0] + 0.05 * (d0 - d1 - self.eps_days))

    def train(self, env, episodes, eps_start=1.0, eps_end=0.05, seed_offset=0, log_every=50,
              _ep0=0, _total=None):
        total = _total or episodes
        for k in range(episodes):
            ep = _ep0 + k
            eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.6 * total))
            obs, _ = env.reset(seed=ep if _total else seed_offset + ep)
            done, pos_count, weeks = False, 0, 0
            while not done:
                idx = self.index(obs, env)
                action = make_schedule(idx, env, rng=self.rng, epsilon=eps)
                pos_count += (idx[~env.required_mask()] > 0).sum()
                weeks += 1
                nxt, _, done, _, info = env.step(action)
                self.observe(obs, action, info, nxt, done, env)
                obs = nxt
            s = env.summary()
            self.dual_update(env, s, pos_count / weeks)
            self.end_episode()
            self.history.append({"episode": ep, "epsilon": eps, "lam_cap": self.lam_cap,
                                 "lam_g1": self.lam_g[1], "lam_g0": self.lam_g[0], **s})
            if log_every and (ep + 1) % log_every == 0 and len(self.history) >= log_every:
                h = self.history[-log_every:]
                print(f"  [{self.name}] ep {ep+1:4d}  emissions {np.mean([x['emissions_t'] for x in h]):6.1f} t"
                      f"  leak days g0/g1 {np.mean([x['dur_g0'] for x in h]):5.1f}/{np.mean([x['dur_g1'] for x in h]):5.1f}"
                      f"  lam_cap {self.lam_cap:.2f}  lam_g1 {self.lam_g[1]:.2f}  eps {eps:.2f}")
        return self.history


# --------------------------------------------------------------------------
# Tabular Q-learning on an aggregated per-site state
# --------------------------------------------------------------------------
class TabularQAgent(_IndexAgent):
    """State per site = (weeks since inspection, estimated risk tercile,
    weeks until regulatory deadline, community group): 14 x 3 x 4 x 2 = 336 states."""
    name = "Q-learning"

    def __init__(self, alpha=0.05, **kw):
        super().__init__(**kw)
        self.alpha = alpha
        self.Q = np.zeros((14, 3, 4, 2, 2))
        self.risk_edges = None

    def calibrate(self, env, seed=0):
        """Set the risk-tercile edges from one year of the fixed calendar schedule."""
        from .baselines import FixedSchedule
        pol = FixedSchedule()
        obs, _ = env.reset(seed=seed)
        done, vals = False, []
        while not done:
            obs, _, done, _, _ = env.step(pol.act(obs, env))
            vals.append(env.est_rate() * env.est_size())
        self.risk_edges = np.quantile(np.concatenate(vals), [1 / 3, 2 / 3])

    def train(self, env, episodes, **kw):
        if self.risk_edges is None:
            self.calibrate(env)
        return super().train(env, episodes, **kw)

    def _states(self, env):
        rs = env.est_rate() * env.est_size()
        age = np.minimum(env.age, 13)
        risk = np.digitize(rs, self.risk_edges)
        due = np.clip(env.field.interval - env.age - 1, 0, 3)
        return age, risk, due, env.field.group

    def index(self, obs, env):
        s = self._states(env)
        q = self.Q[s]
        return q[:, 1] - q[:, 0]

    def observe(self, obs, action, info, nxt, done, env):
        # `env` is already at the next state; rebuild the previous one from obs
        age_prev = np.minimum(np.rint(obs[:, 0] * 13).astype(int), 13)
        due_prev = np.clip(np.rint(obs[:, 1] * 13).astype(int) - 1, 0, 3)
        rs_prev = (obs[:, 2] / 100) * np.expm1(obs[:, 3] * 4)
        risk_prev = np.digitize(rs_prev, self.risk_edges)
        g = env.field.group
        a = action.astype(int)
        r = self.site_reward(info["site_cost"], a, self.penalised_days(info), g)
        s2 = self._states(env)
        target = r + (0 if done else GAMMA * self.Q[s2].max(axis=1))
        idx = (age_prev, risk_prev, due_prev, g, a)
        np.add.at(self.Q, idx, self.alpha * (target - self.Q[idx]))

    def end_episode(self):
        pass

    def save(self, path):
        np.savez(path, Q=self.Q, risk_edges=self.risk_edges, lam_cap=self.lam_cap, lam_g=self.lam_g)

    def load(self, path):
        d = np.load(path)
        self.Q, self.risk_edges = d["Q"], d["risk_edges"]
        self.lam_cap, self.lam_g = float(d["lam_cap"]), d["lam_g"]
        return self


# --------------------------------------------------------------------------
# Deep Q-network shared across sites
# --------------------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


class DQNAgent(_IndexAgent):
    """Double DQN with experience replay and a target network. The network
    reads all 9 continuous site features, so it can use information the
    tabular agent has to bucket away (travel time, estimated leak size,
    proximity to homes)."""
    name = "DQN"

    def __init__(self, n_features=9, lr=1e-3, batch=512, buffer=200_000,
                 target_every=200, updates_per_week=2, reward_clip=None, **kw):
        super().__init__(**kw)
        torch.manual_seed(kw.get("seed", 0))
        self.q = QNet(n_features)
        self.tgt = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.batch, self.cap, self.target_every = batch, buffer, target_every
        self.updates_per_week = updates_per_week
        self.reward_clip = reward_clip  # cap on a single site-week's cost ($k), as in Mnih et al. (2015)
        nf = n_features
        self.buf = {"x": np.zeros((buffer, nf), np.float32), "x2": np.zeros((buffer, nf), np.float32),
                    "a": np.zeros(buffer, np.int64), "cost": np.zeros(buffer, np.float32),
                    "ld": np.zeros(buffer, np.float32), "g": np.zeros(buffer, np.int64),
                    "done": np.zeros(buffer, np.float32)}
        self.n, self.ptr, self.steps = 0, 0, 0

    def validate(self, env, seeds=range(900, 920)):
        """Score the current greedy policy on validation scenarios (never the test seeds)."""
        rows = []
        for s in seeds:
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                obs, _, done, _, _ = env.step(self.act(obs, env))
            rows.append(env.summary())
        cost = float(np.mean([r["cost_k"] for r in rows]))
        key = "p90_gap" if self.fairness == "tail" else "dur_gap"
        gap = float(np.mean([r[key] for r in rows]))
        return cost, gap

    def train(self, env, episodes, check_every=25, **kw):
        """Standard training, plus checkpoint selection on validation scenarios:
        DQN is unstable under heavy-tailed rewards, so the best checkpoint from
        the second half of training is kept. For fair agents, a checkpoint must
        satisfy the fairness constraint (gap <= epsilon + 2 days) on validation
        to be eligible; if none does, the one with the smallest gap is kept."""
        best, self.val_log = None, []
        start = int(episodes * 0.4)
        for chunk in range(0, episodes, check_every):
            n = min(check_every, episodes - chunk)
            # keep the exploration schedule and seeds of one continuous run
            super().train(env, n, seed_offset=chunk, _ep0=chunk, _total=episodes, **kw)
            if chunk + n > start:
                cost, gap = self.validate(env)
                ok = (not self.fair) or gap <= self.eps_days + 2
                score = (0 if ok else 1, cost if ok else gap)
                self.val_log.append({"episode": chunk + n, "val_cost_k": cost, "val_gap": gap})
                if best is None or score < best[0]:
                    best = (score, copy.deepcopy(self.q.state_dict()), self.lam_cap, self.lam_g.copy(), chunk + n)
        _, state, self.lam_cap, self.lam_g, self.best_episode = best
        self.q.load_state_dict(state)
        return self.history

    @torch.no_grad()
    def index(self, obs, env):
        q = self.q(torch.as_tensor(obs))
        return (q[:, 1] - q[:, 0]).numpy()

    def observe(self, obs, action, info, nxt, done, env):
        m = len(obs)
        i = (self.ptr + np.arange(m)) % self.cap
        b = self.buf
        b["x"][i], b["x2"][i], b["a"][i] = obs, nxt, action.astype(int)
        b["cost"][i], b["ld"][i] = info["site_cost"], self.penalised_days(info)
        b["g"][i], b["done"][i] = env.field.group, float(done)
        self.ptr = (self.ptr + m) % self.cap
        self.n = min(self.n + m, self.cap)
        if self.n >= 5 * self.batch:
            for _ in range(self.updates_per_week):
                self._update()

    def _update(self):
        j = np.random.randint(0, self.n, self.batch)
        b = {k: torch.as_tensor(v[j]) for k, v in self.buf.items()}
        # rewards are rebuilt with the *current* multipliers (they change during training)
        cost = b["cost"] if self.reward_clip is None else b["cost"].clamp(max=self.reward_clip)
        r = -cost - self.lam_cap * b["a"].float()
        if self.fair:
            r = r - torch.as_tensor(self.lam_g, dtype=torch.float32)[b["g"]] * KAPPA * b["ld"]
        with torch.no_grad():
            a2 = self.q(b["x2"]).argmax(1, keepdim=True)            # Double DQN
            q2 = self.tgt(b["x2"]).gather(1, a2).squeeze(1)
            y = r + GAMMA * (1 - b["done"]) * q2
        q = self.q(b["x"]).gather(1, b["a"].unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_every == 0:
            self.tgt.load_state_dict(self.q.state_dict())

    def end_episode(self):
        pass

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "lam_cap": self.lam_cap, "lam_g": self.lam_g.tolist(),
                    "fair": self.fair, "eps_days": self.eps_days, "fairness": self.fairness}, path)

    def load(self, path):
        d = torch.load(path, weights_only=False)
        self.q.load_state_dict(d["q"])
        self.lam_cap, self.lam_g = d["lam_cap"], np.array(d["lam_g"])
        self.fair, self.fairness = d.get("fair", self.fair), d.get("fairness", "mean")
        return self
