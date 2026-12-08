"""
LDAR inspection-scheduling environment.

A weekly leak detection and repair (LDAR) simulator built on the leak model
of LDAR-Sim (Fox et al., 2021) and FEAST (Kemp et al., 2016), with its main
parameters taken from LDAR-Sim's own defaults and example case
(github.com/LDAR-Sim/LDAR_Sim, v4):

  * Leak arrival: each site produces new leaks at a hidden daily rate around
    LDAR-Sim's example emissions production rate of 0.0065 leaks/site/day.
  * Leak size: lognormal with mu = -1.79, sigma = 2.17 in kg CH4/hour, the
    distribution in LDAR-Sim's example emissions file, scaled per site.
  * Detection: optical gas imaging (OGI) finds a leak with probability
    p = 0.24 * (rate in scfh) ** 0.39 (Zimmerle et al., 2020, as coded in
    LDAR-Sim's OGI_camera_zim sensor), so small leaks are often missed.
  * Repair: a found leak keeps emitting for LDAR-Sim's default 14-day repair
    delay, costs LDAR-Sim's default $200 to fix, and any leak stops on its
    own after 365 days (LDAR-Sim's default natural duration).
  * Survey: 2 hours on site per OGI survey (LDAR-Sim example case), plus the
    drive from the crew base.

Project-specific parts:

  * Each week one crew can inspect at most `capacity` sites.
  * Colorado-style rules (Regulation 7, simplified): sites with higher
    emission potential that are within 1,000 ft of an occupied area must be
    inspected at least every 4 weeks; every other site at least every 13
    weeks (quarterly). These are hard constraints handled by `required_mask`.
  * Each site belongs to a community group. Group 1 ("higher-burden") is a
    remote cluster of smaller facilities, mostly close to homes.
  * Facility locations are synthetic.

The agent only sees what an operator could know: time since each site was
last inspected, what past inspections found, travel time, the regulatory
deadline and the group label. True leak rates are never observed.
"""
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces

DAYS_PER_WEEK = 7
MONTHLY, QUARTERLY = 4, 13

# --- Parameters taken from LDAR-Sim (defaults or example case) ---
LDARSIM_LEAK_RATE = 0.0065        # new leaks per site per day (example case)
LDARSIM_SIZE_MU, LDARSIM_SIZE_SIGMA = -1.79, 2.17  # lognormal, kg/hour
LDARSIM_REPAIR_DELAY = 14         # days from detection to repair (default)
LDARSIM_REPAIR_COST = 200.0       # $ per repair (default)
LDARSIM_NATURAL_DURATION = 365    # days until a leak stops on its own (default)
LDARSIM_SURVEY_HOURS = 2.0        # OGI survey time per site (example case: 120 min)
OGI_A, OGI_B, GS_TO_SCFH = 0.24, 0.39, 187.0  # Zimmerle (2020) detection curve
MAX_LEAK_KG_PER_HOUR = 100.0      # cap on a single leak (modelling choice)

# --- Economic assumptions (modelling parameters, not measured values) ---
COST_PER_KG_CH4 = 1.5             # $ per kg of methane emitted
COST_PER_CREW_HOUR = 150.0        # $ per crew-hour (survey + driving)

OLD_LEAK_DAYS = 30                # a leak open longer than this counts as "long-running"


def ogi_detect_prob(kg_per_day):
    grams_per_s = np.asarray(kg_per_day) * 1000.0 / 86400.0
    return np.minimum(1.0, OGI_A * (GS_TO_SCFH * grams_per_s) ** OGI_B)


@dataclass
class FieldConfig:
    n_sites: int = 40
    n_group1: int = 14          # remote, higher-burden community sites
    capacity: int = 8           # sites the crew can inspect per week
    horizon_weeks: int = 52
    n_super_emitters: int = 4
    layout_seed: int = 0        # fixes the facility layout


@dataclass
class Field:
    """Static facts about the facilities. Leak rate and size are hidden."""
    pos: np.ndarray            # (N, 2) km from the crew base
    group: np.ndarray          # (N,) 0 or 1
    near_occupied: np.ndarray  # (N,) bool, within 1,000 ft of homes/schools
    travel_hours: np.ndarray   # (N,) survey + round-trip drive, hours
    interval: np.ndarray       # (N,) required inspection interval in weeks
    leak_prob: np.ndarray      # (N,) hidden daily leak-arrival probability
    size_mult: np.ndarray      # (N,) hidden multiplier on the LDAR-Sim leak-size distribution
    super_emitter: np.ndarray  # (N,) bool (hidden)


def make_field(cfg: FieldConfig) -> Field:
    rng = np.random.default_rng(cfg.layout_seed)
    n, n1 = cfg.n_sites, cfg.n_group1
    group = np.r_[np.zeros(n - n1, int), np.ones(n1, int)]

    # Group 0: larger facilities clustered within ~15 km of the crew base.
    # Group 1: smaller facilities in a remote cluster ~45 km away.
    pos = np.zeros((n, 2))
    pos[group == 0] = rng.normal(0, 7, size=((group == 0).sum(), 2))
    pos[group == 1] = rng.normal([40, 20], 5, size=(n1, 2))
    dist = np.linalg.norm(pos, axis=1)
    travel_hours = LDARSIM_SURVEY_HOURS + 2 * dist / 60.0  # survey + drive at 60 km/h

    near_occupied = np.where(group == 1, rng.random(n) < 0.7, rng.random(n) < 0.3)

    leak_prob = rng.lognormal(np.log(LDARSIM_LEAK_RATE), 0.4, n)
    size_mult = np.where(group == 0, rng.lognormal(np.log(1.3), 0.2, n),
                         rng.lognormal(np.log(0.6), 0.2, n))
    super_emitter = np.zeros(n, bool)
    super_emitter[rng.choice(np.where(group == 0)[0], cfg.n_super_emitters, replace=False)] = True
    leak_prob[super_emitter] *= 3.0
    size_mult[super_emitter] *= 3.0

    potential = leak_prob * size_mult
    high_tier = potential >= np.median(potential)
    interval = np.where(high_tier & near_occupied, MONTHLY, QUARTERLY)
    return Field(pos, group, near_occupied, travel_hours, interval,
                 leak_prob, size_mult, super_emitter)


class LDAREnv(gym.Env):
    """One episode = one simulated year of weekly crew schedules.

    action: a length-N 0/1 vector of sites to inspect at the start of the
            week (at most `capacity` ones). Use `ldar.scheduler.make_schedule`
            to build a valid action from per-site scores.
    observation: (N, F) array of per-site features (see FEATURES).
    reward: -(cost of methane emitted + crew time + repairs) for the week, in $1,000s.
    """
    FEATURES = ["age", "weeks_to_due", "est_rate", "est_size", "risk",
                "travel", "group", "near_occupied", "monthly"]
    metadata = {"render_modes": []}

    def __init__(self, cfg: FieldConfig | None = None, seed: int | None = None):
        self.cfg = cfg or FieldConfig()
        self.field = make_field(self.cfg)
        n = self.cfg.n_sites
        self.observation_space = spaces.Box(-np.inf, np.inf, (n, len(self.FEATURES)), np.float32)
        self.action_space = spaces.MultiBinary(n)
        self._seed = seed

    # ---------- episode control ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        f, n = self.field, self.cfg.n_sites
        # Common random numbers: leaks come from their own random stream, seeded
        # by the scenario, so every policy faces exactly the same leaks in a given
        # scenario and only OGI detection outcomes depend on what the policy does.
        s = seed if seed is not None else self._seed
        self.leak_rng = (np.random.default_rng([int(s), 7]) if s is not None
                         else np.random.default_rng(self.np_random.integers(2**32)))
        self.week = 0
        # weeks since last inspection: spread evenly within each interval class
        # (random order) so the starting schedule is feasible for the crew
        self.age = np.zeros(n, int)
        for interval in np.unique(f.interval):
            idx = self.np_random.permutation(np.where(f.interval == interval)[0])
            self.age[idx] = (np.arange(len(idx)) * interval) // len(idx)
        # Leaks: site, start day, size (kg/day), repair day (inf until found)
        self.leaks_site = np.empty(0, int)
        self.leaks_start = np.empty(0, float)
        self.leaks_size = np.empty(0, float)
        self.leaks_repair = np.empty(0, float)
        # Warm-up: leaks that started since each site's last inspection
        for i in range(n):
            days = self.age[i] * DAYS_PER_WEEK
            k = self.leak_rng.binomial(days, f.leak_prob[i]) if days > 0 else 0
            if k:
                self._add_leaks(i, -self.leak_rng.uniform(0, days, k), k)
        # What the operator has learned from inspections (a weak prior)
        self.found_count = np.zeros(n)
        self.found_size_sum = np.zeros(n)
        self.exposure_days = np.full(n, 30.0)
        self.prior_count = np.full(n, 0.3)          # ~1 leak / 100 days prior
        self.prior_size = np.full(n, 20.0)          # kg/day
        # Logs for evaluation
        self.durations = []          # (site, days a leak emitted) for leaks that ended
        self.violations = 0
        self.inspections = np.zeros(n, int)
        self.repairs = 0
        self.site_emissions = np.zeros(n)
        self.total_travel = 0.0
        return self._obs(), {}

    def _add_leaks(self, site, starts, k):
        kg_per_hour = np.minimum(self.leak_rng.lognormal(LDARSIM_SIZE_MU, LDARSIM_SIZE_SIGMA, k),
                                 MAX_LEAK_KG_PER_HOUR)
        sizes = 24.0 * kg_per_hour * self.field.size_mult[site]
        self.leaks_site = np.r_[self.leaks_site, np.full(k, site)]
        self.leaks_start = np.r_[self.leaks_start, starts]
        self.leaks_size = np.r_[self.leaks_size, sizes]
        self.leaks_repair = np.r_[self.leaks_repair, np.full(k, np.inf)]

    def required_mask(self):
        """Sites whose regulatory deadline falls this week (must be inspected)."""
        return self.age + 1 >= self.field.interval

    def _leak_end(self):
        return np.minimum(self.leaks_repair, self.leaks_start + LDARSIM_NATURAL_DURATION)

    # ---------- dynamics ----------
    def step(self, action):
        f, cfg, n = self.field, self.cfg, self.cfg.n_sites
        a = np.asarray(action).astype(bool)
        assert a.sum() <= cfg.capacity, "more sites scheduled than crew capacity"
        t0 = self.week * DAYS_PER_WEEK
        t1 = t0 + DAYS_PER_WEEK

        missed = self.required_mask() & ~a
        self.violations += int(missed.sum())

        # 1) OGI surveys at the start of the week: detect leaks not yet found.
        site_found = np.zeros(n)
        if len(self.leaks_site):
            unfound = np.isinf(self.leaks_repair)
            surveyed = a[self.leaks_site] & unfound
            p = ogi_detect_prob(self.leaks_size)
            detected = surveyed & (self.np_random.random(len(self.leaks_site)) < p)
            self.leaks_repair[detected] = t0 + LDARSIM_REPAIR_DELAY
            np.add.at(site_found, self.leaks_site[detected], 1)
            np.add.at(self.found_size_sum, self.leaks_site[detected], self.leaks_size[detected])
        self.found_count += site_found
        self.repairs += int(site_found.sum())
        self.exposure_days[a] += self.age[a] * DAYS_PER_WEEK + DAYS_PER_WEEK
        self.inspections += a

        # 2) New leaks arrive during the week.
        new = self.leak_rng.binomial(DAYS_PER_WEEK, f.leak_prob)
        for i in np.where(new > 0)[0]:
            self._add_leaks(i, t0 + self.leak_rng.uniform(0, DAYS_PER_WEEK, new[i]), new[i])

        # 3) Emissions and leak-days accrued this week, per site.
        end = self._leak_end()
        lo = np.maximum(self.leaks_start, t0)
        days_open = np.clip(np.minimum(end, t1) - lo, 0, DAYS_PER_WEEK)
        old_lo = np.maximum(lo, self.leaks_start + OLD_LEAK_DAYS)
        old_days = np.clip(np.minimum(end, t1) - old_lo, 0, DAYS_PER_WEEK)
        site_emis, site_leak_days, site_old_days = np.zeros(n), np.zeros(n), np.zeros(n)
        np.add.at(site_emis, self.leaks_site, self.leaks_size * days_open)
        np.add.at(site_leak_days, self.leaks_site, days_open)
        np.add.at(site_old_days, self.leaks_site, old_days)
        site_hours = a * f.travel_hours

        self.site_emissions += site_emis
        self.total_travel += site_hours.sum()

        # Leaks that have stopped emitting are logged and dropped.
        done_mask = end <= t1
        self.durations += list(zip(self.leaks_site[done_mask], (end - self.leaks_start)[done_mask]))
        keep = ~done_mask
        self.leaks_site, self.leaks_start = self.leaks_site[keep], self.leaks_start[keep]
        self.leaks_size, self.leaks_repair = self.leaks_size[keep], self.leaks_repair[keep]

        self.age = np.where(a, 0, self.age) + 1
        self.week += 1
        cost = (site_emis * COST_PER_KG_CH4 + site_hours * COST_PER_CREW_HOUR
                + site_found * LDARSIM_REPAIR_COST)
        reward = -cost.sum() / 1000.0
        terminated = self.week >= cfg.horizon_weeks
        info = {"site_emissions": site_emis, "site_leak_days": site_leak_days,
                "site_old_leak_days": site_old_days, "site_hours": site_hours,
                "site_cost": cost / 1000.0, "site_found": site_found,
                "violations": int(missed.sum())}
        return self._obs(), reward, terminated, False, info

    # ---------- observation ----------
    def est_rate(self):
        return (self.found_count + self.prior_count) / self.exposure_days  # leaks/day

    def est_size(self):
        return (self.found_size_sum + self.prior_size * self.prior_count) / (self.found_count + self.prior_count)

    def _obs(self):
        f = self.field
        rate, size = self.est_rate(), self.est_size()
        risk = rate * size * (self.age * DAYS_PER_WEEK) / 2  # rough kg/day currently leaking
        obs = np.stack([
            self.age / QUARTERLY,
            (f.interval - self.age) / QUARTERLY,
            rate * 100,
            np.log1p(size) / 4,
            np.log1p(risk) / 4,
            f.travel_hours / 3,
            f.group,
            f.near_occupied.astype(float),
            (f.interval == MONTHLY).astype(float),
        ], axis=1)
        return obs.astype(np.float32)

    # ---------- end-of-episode metrics ----------
    def all_durations(self):
        """(site, days emitted) for every leak, open ones censored at the end."""
        t_end = self.week * DAYS_PER_WEEK
        sites = [s for s, _ in self.durations] + list(self.leaks_site)
        days = [d for _, d in self.durations] + list(t_end - self.leaks_start)
        return np.asarray(sites, int), np.asarray(days, float)

    def summary(self):
        f = self.field
        sites, days = self.all_durations()

        def stats(mask):
            d = days[mask]
            if len(d) == 0:
                return 0.0, 0.0, 0.0
            return float(d.mean()), float(np.percentile(d, 90)), float(d.max())

        g = f.group[sites] if len(sites) else np.empty(0, int)
        near = f.near_occupied[sites] if len(sites) else np.empty(0, bool)
        m0, p0, x0 = stats(g == 0)
        m1, p1, x1 = stats(g == 1)
        mn, pn, xn = stats(near)
        mf, pf, xf = stats(~near)
        emis = self.site_emissions.sum()
        crew_cost = self.total_travel * COST_PER_CREW_HOUR
        repair_cost = self.repairs * LDARSIM_REPAIR_COST
        return {
            "emissions_t": emis / 1000.0,
            "crew_hours": self.total_travel,
            "program_cost_k": (crew_cost + repair_cost) / 1000.0,
            "cost_k": (emis * COST_PER_KG_CH4 + crew_cost + repair_cost) / 1000.0,
            "repairs": self.repairs,
            "violations": self.violations,
            "dur_g0": m0, "dur_g1": m1, "dur_gap": m1 - m0,
            "p90_g0": p0, "p90_g1": p1, "p90_gap": p1 - p0,
            "max_g0": x0, "max_g1": x1,
            "dur_near": mn, "dur_far": mf, "dur_gap_near": mn - mf,
            "p90_near": pn, "p90_far": pf,
            "emis_per_site_g0": self.site_emissions[f.group == 0].mean() / 1000.0,
            "emis_per_site_g1": self.site_emissions[f.group == 1].mean() / 1000.0,
            "insp_per_site_g0": self.inspections[f.group == 0].mean(),
            "insp_per_site_g1": self.inspections[f.group == 1].mean(),
        }
