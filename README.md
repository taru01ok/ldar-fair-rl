# Fair and Adaptive Methane Leak Inspection Scheduling with Reinforcement Learning

Taruni Sabhavat, University of Colorado Denver. Final project for AI with Reinforcement Learning (Dr. B).

Oil and gas operators find methane leaks by sending crews with infrared (OGI) cameras to each site, but there
are more sites than crews and most programs follow a fixed calendar. This project trains reinforcement
learning agents to decide **which sites the crew inspects each week**, so that more methane is caught with
the same crew, without ever skipping an inspection required by regulation, and **without leaving any
community waiting much longer than others** for its leaks to be found.

## Quick start

Needs Python 3.10 or newer (tested on Python 3.13) and a laptop CPU; no GPU needed.

```bash
git clone <this repo>
cd ldar-fair-rl
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo.py              # one simulated year: weekly schedules, scorecard, map (a few seconds)
python evaluate.py          # full evaluation with the trained models in models/ (about 5 minutes)
python evaluate.py --quick  # same, without the crew-capacity sensitivity analysis
```

To retrain everything from scratch (about 10 to 15 minutes on a laptop CPU):

```bash
python train.py --sweep     # drop --sweep to skip the fairness trade-off agents
python evaluate.py
```

All randomness is seeded. Three separate sets of leak scenarios are used:

| Use | Seeds |
|---|---|
| Training | 0 to 1499 (Q-learning), 0 to 299 (DQN agents) |
| Validation (DQN checkpoint selection only) | 900 to 909 |
| Test (every number reported below) | 1000 to 1029 |

## Repository layout

| Path | What it does |
|---|---|
| `ldar/env.py` | Gymnasium environment: the gas field, leak dynamics, OGI detection, repairs, regulation, metrics |
| `ldar/scheduler.py` | Turns per-site scores into a weekly schedule: required sites first, then the top scores |
| `ldar/baselines.py` | Fixed calendar schedule, random schedule, greedy risk ranking, and the no-LDAR counterfactual |
| `ldar/agents.py` | Tabular Q-learning, Double DQN, and the two fairness-constrained (Lagrangian) DQNs |
| `train.py` | Trains the agents, saves `models/` and `results/training_log.csv` |
| `evaluate.py` | Runs every policy on the 30 test scenarios, writes `results/` and `figures/` |
| `demo.py` | Walks through one simulated year and saves `figures/field_map.png` |

## The environment

A weekly leak detection and repair (LDAR) simulator built on the leak model of LDAR-Sim (Fox et al., 2021)
and FEAST (Kemp et al., 2016). Its main parameters come from LDAR-Sim's own defaults and example case
([LDAR-Sim on GitHub](https://github.com/LDAR-Sim/LDAR_Sim), version 4):

| Parameter | Value | Source |
|---|---|---|
| New leaks per site per day | about 0.0065, varying by site | LDAR-Sim example case (`emissions_production_rate`) |
| Leak size | lognormal, mu = -1.79, sigma = 2.17, kg CH4/hour | LDAR-Sim example emissions file |
| OGI detection probability | 0.24 x (leak rate in scfh)^0.39, capped at 1 | Zimmerle et al. (2020), as coded in LDAR-Sim's `OGI_camera_zim` sensor |
| Repair delay after detection | 14 days | LDAR-Sim default |
| Repair cost | $200 per leak | LDAR-Sim default |
| Natural leak duration | 365 days | LDAR-Sim default |
| Survey time per site | 2 hours | LDAR-Sim example case (120 minutes) |
| Inspection deadlines | every 4 weeks for higher-emitting sites within 1,000 ft of homes, every 13 weeks otherwise | Simplified from Colorado Regulation 7, Part D, Section II.E |
| Single-leak cap | 100 kg/hour | Modelling choice, to keep one extreme draw from dominating a year |
| Cost of methane, crew time | $1.50/kg, $150/hour | Assumed |

* **40 sites** with synthetic locations: 26 in group A (larger facilities near the crew base) and 14 in
  group B (a remote cluster of smaller facilities, most within 1,000 ft of homes, standing in for a
  higher-burden community). Four group A sites are hidden super-emitters.
* **Crew capacity:** 8 site surveys per week. With 2 hours on site plus driving, that is about 20 to 30
  crew-hours a week; at $150/hour a survey costs about $450, close to the $500 per site in LDAR-Sim's
  example OGI method.
* Because group B's leaks are smaller, OGI misses them more often, so even a fair calendar leaves them
  open longer. The disparity is built into the physics, not only the scheduling.
* **What the agent sees per site:** weeks since the last inspection, weeks until the regulatory deadline,
  leak rate and size estimated from past inspections, an estimate of methane currently leaking, travel
  time, group, proximity to homes, and inspection tier. True leak rates are never visible.

## The agents

Picking 8 of 40 sites gives about 76 million possible actions per week, so the RL agents use the standard
per-site decomposition from restless bandits (Whittle, 1988): each site is a small MDP with actions
*wait* or *inspect*, all sites share one Q-function, and each week the sites with the largest advantage
Q(s, inspect) - Q(s, wait) fill the capacity left after required inspections.

* **Q-learning (tabular).** State per site = (weeks since inspection, estimated-risk tercile, weeks to
  deadline, group): 336 states x 2 actions. Learning rate 0.05, discount 0.9, epsilon-greedy exploration
  decaying from 1 to 0.05. Risk terciles are set from one year of the fixed schedule.
* **DQN.** Double DQN with experience replay (200k transitions) and a target network, MLP 9-64-64-2,
  reading all nine continuous site features. Leak sizes are heavy-tailed, so one site-week's cost is
  clipped at $2,000 inside the learning target (reward clipping, as in Mnih et al., 2015). DQN is unstable
  under these noisy rewards, so every 25 episodes in the second half of training the policy is scored on
  10 validation scenarios and the best checkpoint is kept. Test scenarios are never used for this.
* **Fair DQN (mean).** The same DQN plus a constrained MDP (Altman, 1999): mean leak duration in either
  group may exceed the other group's by at most 3 days. A Lagrange multiplier for this constraint is
  learned by dual ascent and adds a penalty per leak-day in the group that is falling behind.
* **Fair DQN (tail).** Targets the longest-running leaks: the 90th-percentile leak duration in either group
  may exceed the other group's by at most 10 days, and the penalty applies only to leak-days of leaks
  already open more than 30 days.
* **Capacity price.** Every learned agent also learns a Lagrange multiplier that prices crew time, so the
  Q-values account for the fact that the crew cannot visit every site every week.
* **Safety.** Every policy, learned or not, goes through `make_schedule`, which always schedules
  regulation-required sites first (action masking) and pulls deadlines forward if a future week would be
  overloaded. Compliance violations are measured and are zero for every policy.

## Results

All numbers are on the 30 test scenarios (seeds 1000 to 1029), mean ± 95% confidence interval. Every
policy faces exactly the same leaks in a given scenario (common random numbers), so differences between
policies are paired. Full tables, including emissions per site and the capacity sensitivity, are in
`results/summary.md`.

**Main results** (cost per tonne = crew time plus repairs, divided by methane avoided compared with no LDAR
program at all, pooled over scenarios with a bootstrap CI):

| policy          | Methane (t/yr)   | $ per t mitigated   | Violations   | Leak days A   | Leak days B   | Gap B-A    |
|:----------------|:-----------------|:--------------------|:-------------|:--------------|:--------------|:-----------|
| Fixed schedule  | 304.7 ± 45.7     | 139 ± 19            | 0.0 ± 0.0    | 54.1 ± 1.9    | 84.7 ± 5.3    | 30.5 ± 5.4 |
| Random          | 375.0 ± 105.5    | 148 ± 21            | 0.0 ± 0.0    | 57.0 ± 1.9    | 85.3 ± 3.9    | 28.2 ± 3.8 |
| Greedy risk     | 291.8 ± 45.1     | 129 ± 18            | 0.0 ± 0.0    | 56.6 ± 1.8    | 105.5 ± 5.4   | 48.9 ± 5.5 |
| Q-learning      | 325.1 ± 69.4     | 136 ± 19            | 0.0 ± 0.0    | 52.5 ± 1.7    | 102.6 ± 5.0   | 50.1 ± 4.7 |
| DQN             | 275.3 ± 38.7     | 130 ± 18            | 0.0 ± 0.0    | 47.9 ± 1.6    | 99.0 ± 5.5    | 51.2 ± 5.7 |
| Fair DQN        | 326.8 ± 52.3     | 153 ± 21            | 0.0 ± 0.0    | 61.8 ± 1.8    | 65.7 ± 3.3    | 3.9 ± 3.5  |
| Fair DQN (tail) | 332.0 ± 45.8     | 154 ± 22            | 0.0 ± 0.0    | 62.8 ± 1.7    | 66.3 ± 3.3    | 3.5 ± 4.1  |

**Change in methane compared with the fixed schedule, same scenarios:**

| policy          |   mean_change_t |   ci_t |   median_change_pct |   scenarios_better |   scenarios |
|:----------------|----------------:|-------:|--------------------:|-------------------:|------------:|
| DQN             |           -29.4 |   17.3 |                -8.2 |                 22 |          30 |
| Fair DQN        |            22.1 |   20.1 |                 5.7 |                 12 |          30 |
| Fair DQN (tail) |            27.3 |   22.1 |                 9.5 |                  7 |          30 |
| Greedy risk     |           -12.9 |   18.5 |                -2.5 |                 21 |          30 |
| Q-learning      |            20.4 |   39.5 |                 6.3 |                 12 |          30 |
| Random          |            70.3 |   74.5 |                15   |                  9 |          30 |

**Findings**

* **DQN beats today's calendar.** It emits 29 ± 17 t less methane a year than the fixed schedule with the
  same crew (about 10%, better in 22 of 30 scenarios), at the lowest cost per tonne of the learned agents
  ($130 vs $139), with zero compliance violations. Greedy risk ranking does not reach significance
  (-13 ± 18 t), so learning to look ahead is what pays off.
* **But it is unfair.** DQN, greedy and Q-learning all learn to skip the remote group B sites: their leaks
  stay open about 50 days longer than group A's, versus 31 days longer under the fixed schedule.
* **Fair DQN closes the gap, at a real cost.** The mean-gap agent cuts the gap to 4 days and the tail agent
  cuts the 90th-percentile gap from 128 days (DQN) to 15. Both also serve sites near homes best (50 days
  on average, versus 62 for DQN). The price is methane: about 22 to 27 t a year more than the fixed
  schedule and about 50 t more than DQN, because inspections move from large group A leaks to small group B
  leaks. The proposal hoped fairness would cost "a little"; on realistic heavy-tailed leaks it costs more.
* **The trade-off is tunable.** Training fair agents with an allowed gap of 0, 3, 6, 10 and 20 days traces
  the curve from 365 t at no gap to 283 t at a 22-day gap (`figures/fairness_tradeoff.png`), so an
  operator or regulator can pick the point they want.
* **Tabular Q-learning** does not beat the fixed schedule in this run (+20 ± 40 t). Its 336-state
  aggregation throws away travel time and leak size, which is why the project moves to a DQN.
* **Even the fixed schedule is unequal.** Group B's leaks are smaller, so OGI misses them more often, and
  they stay open 31 days longer even on a neutral calendar. Disparity is built into the detection physics,
  not only the scheduling.

**Longest-running leaks by group (days):**

| policy          | 90th pct A   | 90th pct B   | 90th pct gap   | Max A    | Max B    |
|:----------------|:-------------|:-------------|:---------------|:---------|:---------|
| Fixed schedule  | 110.9 ± 7.9  | 193.9 ± 17.0 | 82.9 ± 19.4    | 312 ± 21 | 327 ± 14 |
| Random          | 113.7 ± 6.0  | 187.7 ± 13.9 | 73.9 ± 13.4    | 298 ± 20 | 325 ± 15 |
| Greedy risk     | 125.4 ± 8.0  | 230.9 ± 17.5 | 105.4 ± 17.1   | 320 ± 13 | 350 ± 8  |
| Q-learning      | 105.8 ± 5.7  | 225.4 ± 15.3 | 119.6 ± 16.6   | 300 ± 22 | 342 ± 12 |
| DQN             | 93.9 ± 4.8   | 221.4 ± 17.4 | 127.5 ± 18.1   | 278 ± 20 | 344 ± 15 |
| Fair DQN        | 128.4 ± 6.0  | 145.4 ± 13.4 | 17.0 ± 14.7    | 331 ± 14 | 293 ± 22 |
| Fair DQN (tail) | 132.0 ± 7.3  | 147.4 ± 12.2 | 15.4 ± 14.3    | 324 ± 16 | 300 ± 21 |

The maximum is close to 365 days for every policy because OGI keeps missing a few very small leaks until
they stop on their own, so the 90th percentile is the more informative tail measure.

**By proximity to homes and schools (days):**

| policy          | Mean, near homes   | Mean, other sites   | Gap near-other   | 90th pct near   | 90th pct other   |
|:----------------|:-------------------|:--------------------|:-----------------|:----------------|:-----------------|
| Fixed schedule  | 54.4 ± 3.2         | 68.5 ± 3.1          | -14.1 ± 4.7      | 121.5 ± 15.1    | 147.6 ± 12.4     |
| Random          | 56.7 ± 3.0         | 70.9 ± 2.3          | -14.2 ± 3.5      | 125.5 ± 12.5    | 149.7 ± 9.2      |
| Greedy risk     | 64.6 ± 3.8         | 74.2 ± 2.6          | -9.6 ± 4.7       | 153.3 ± 15.5    | 171.9 ± 10.2     |
| Q-learning      | 63.5 ± 3.6         | 68.6 ± 2.3          | -5.1 ± 3.8       | 148.0 ± 14.5    | 142.5 ± 8.7      |
| DQN             | 62.3 ± 3.9         | 61.9 ± 2.4          | 0.4 ± 4.3        | 137.4 ± 16.5    | 136.5 ± 9.5      |
| Fair DQN        | 50.2 ± 2.5         | 72.3 ± 2.4          | -22.2 ± 3.3      | 106.3 ± 11.8    | 154.4 ± 8.2      |
| Fair DQN (tail) | 50.0 ± 2.2         | 73.8 ± 1.9          | -23.7 ± 3.2      | 101.2 ± 8.4     | 158.5 ± 8.3      |

![Methane by policy](figures/emissions_by_policy.png)
![Cost per tonne mitigated](figures/cost_per_tonne.png)
![Leak duration by group](figures/leak_duration_by_group.png)
![Longest-running leaks by group](figures/long_leaks_by_group.png)
![Leak duration by proximity](figures/leak_duration_by_proximity.png)
![Fairness trade-off](figures/fairness_tradeoff.png)
![Crew capacity sensitivity](figures/capacity_sensitivity.png)
![Training curves](figures/training_curves.png)
![Field map](figures/field_map.png)

## Limitations and next steps

* **Fairness costs more than hoped.** Both fair agents emit more than the fixed schedule on average, and
  in some scenarios much more: in scenario 1017 Fair DQN emitted 553 t versus 339 t for DQN, because it kept
  inspecting small group B leaks while a large group A leak ran. Run `python demo.py --seed 1017` to see it.
  A next step is a second constraint that caps total emissions, so fairness can never cost more than a set
  amount.
* **Agents do not adapt to a different crew size.** They were trained at 8 inspections a week. At 10 or 12,
  the fixed schedule beats every learned agent (`figures/capacity_sensitivity.png`); the fix is to train
  with varying capacity as part of the state.
* **Training is sensitive.** Heavy-tailed leaks make rewards noisy. Reward clipping and validation-based
  checkpoint selection help, but results shift between training runs: in an earlier run on this simulator
  DQN saved 54 t rather than 29 t. Training several seeds per agent and reporting the spread would be the
  next step.
* **Simulator fidelity.** Leak rates, sizes, detection and repair follow LDAR-Sim's defaults and example
  case, and deadlines follow Colorado Regulation 7, but facility locations are synthetic, community groups
  are a stand-in for a real burden index such as Colorado EnviroScreen, and the costs per kg of methane and
  per crew-hour are assumptions. No operator data is used.
* **One field layout.** All agents were trained and tested on the same 40-site layout; generalizing to new
  layouts is future work.

## Proposal checklist

| Promised in the proposal | Where it is |
|---|---|
| Gymnasium environment, 30 to 50 sites, leak model based on LDAR-Sim | `ldar/env.py`, 40 sites |
| Parameters from LDAR-Sim defaults and public Colorado rules where possible | Environment table above; site locations are synthetic |
| Site attributes: leak rate, emissions tier, proximity to occupied areas, travel time, community group | `make_field` in `ldar/env.py` |
| Heavy-tailed leaks with super-emitters, weekly steps, fixed crew capacity | `ldar/env.py` |
| State: time since inspection, leak history, time to regulatory deadline | Agent features in `ldar/env.py` |
| Reward: methane prevented minus travel cost | Negative weekly cost of methane, crew time and repairs |
| Required inspections always scheduled first (action masking) | `ldar/scheduler.py`; zero violations in every test |
| Tabular Q-learning, then DQN scoring each site to fill remaining capacity | `ldar/agents.py` |
| Fairness penalty on the longest undetected leaks in the worst-off group, as a Lagrangian constraint | Fair DQN (tail); Fair DQN (mean) as a second variant |
| Baselines: fixed regulatory schedule, random, greedy risk ranking | `ldar/baselines.py` |
| Metrics: methane per year, cost per tonne mitigated, compliance violations, mean and max leak duration and emissions per group, disparity | `results/summary.md` |
| Fairness by proximity to occupied areas and by community group | Results tables above |
| 30 seeds with 95% confidence intervals | Test seeds 1000 to 1029 |
| Sensitivity to crew capacity and to the fairness weight | `figures/capacity_sensitivity.png`, `figures/fairness_tradeoff.png` |
| Simulator limits stated, no proprietary data | Limitations above; no operator data is used |

## References

1. C. E. Kemp, A. P. Ravikumar, A. R. Brandt. Comparing natural gas leakage detection technologies using an open-source virtual gas field simulator. Environ. Sci. Technol., 2016.
2. T. A. Fox, M. Gao, T. E. Barchyn, C. H. Hugenholtz. An agent-based model for estimating emissions reduction equivalence among leak detection and repair programs. J. Cleaner Production, 2021.
3. D. Zimmerle, T. Vaughn, C. Bell, K. Bennett, P. Deshmukh, E. Thoma. Detection limits of optical gas imaging for natural gas leak detection in realistic controlled conditions. Environ. Sci. Technol., 2020.
4. J. Wang, S. Nadarajah, J. Wang, A. P. Ravikumar. A machine learning approach to methane emissions mitigation in the oil and gas industry. NeurIPS Climate Change AI Workshop, 2020.
5. D. J. X. Gonzalez et al. Historic redlining and the siting of oil and gas wells in the United States. J. Expo. Sci. Environ. Epidemiol., 2022.
6. P. Whittle. Restless bandits: Activity allocation in a changing world. J. Applied Probability, 1988.
7. E. Altman. Constrained Markov Decision Processes. Chapman and Hall/CRC, 1999.
8. V. Mnih et al. Human-level control through deep reinforcement learning. Nature, 2015.
9. H. van Hasselt, A. Guez, D. Silver. Deep reinforcement learning with double Q-learning. AAAI, 2016.
10. Colorado Air Quality Control Commission. Regulation Number 7, Part D, Section II.E (Leak Detection and Repair).
