"""Evaluate every policy on 30 held-out leak scenarios and make the figures.

    python evaluate.py              # full evaluation, about 3 to 5 minutes on a laptop CPU
    python evaluate.py --quick      # skip the crew-capacity sensitivity analysis

Outputs:
  results/eval_per_seed.csv        one row per (policy, seed)
  results/summary.csv              mean and 95% confidence interval per policy, every metric
  results/summary.md               the main tables, readable
  results/paired_vs_fixed.csv      emissions change vs the fixed schedule on the same scenarios
  results/capacity_sensitivity.csv results at 6, 8, 10 and 12 inspections per week
  results/fairness_sweep.csv       the fairness trade-off curve
  figures/*.png                    charts used in the demo
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ldar.env import LDAREnv, FieldConfig
from ldar.baselines import FixedSchedule, RandomSchedule, GreedyRisk, NoInspection
from ldar.agents import TabularQAgent, DQNAgent

EVAL_SEEDS = range(1000, 1030)
CAPACITIES = [6, 8, 10, 12]
METRICS = ["emissions_t", "mitigated_t", "cost_per_t_mitigated", "program_cost_k", "cost_k", "crew_hours",
           "repairs", "violations", "dur_g0", "dur_g1", "dur_gap", "p90_g0", "p90_g1", "p90_gap",
           "max_g0", "max_g1", "dur_near", "dur_far", "dur_gap_near", "p90_near", "p90_far",
           "emis_per_site_g0", "emis_per_site_g1", "insp_per_site_g0", "insp_per_site_g1"]

# Validated categorical palette (dataviz reference palette), one fixed colour per entity
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Fixed schedule": MUTED, "Greedy risk": YELLOW, "Q-learning": AQUA, "DQN": BLUE,
          "Fair DQN": ORANGE, "Fair DQN (tail)": VIOLET}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def load_policies():
    pols = [FixedSchedule(), RandomSchedule(seed=0), GreedyRisk()]
    q = TabularQAgent().load("models/q_learning.npz"); q.name = "Q-learning"
    d = DQNAgent().load("models/dqn.pt"); d.name = "DQN"
    fd = DQNAgent(fair=True).load("models/fair_dqn.pt"); fd.name = "Fair DQN"
    ft = DQNAgent(fair=True).load("models/fair_dqn_tail.pt"); ft.name = "Fair DQN (tail)"
    return pols + [q, d, fd, ft]


def run_policy(policy, seeds, capacity=8):
    env = LDAREnv(FieldConfig(capacity=capacity))
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            obs, _, done, _, _ = env.step(policy.act(obs, env))
        rows.append({"policy": policy.name, "seed": s, "capacity": capacity, **env.summary()})
    return rows


def add_mitigation(df, counterfactual):
    """Tonnes avoided compared with no LDAR program, on the same leak scenario,
    and what the program (crew time + repairs) cost per tonne avoided."""
    base = counterfactual.set_index("seed")["emissions_t"]
    df["mitigated_t"] = df["seed"].map(base) - df["emissions_t"]
    df["cost_per_t_mitigated"] = df["program_cost_k"] * 1000 / df["mitigated_t"]
    return df


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def ratio_ci(cost, tonnes, n_boot=2000, seed=0):
    """Total program cost / total tonnes mitigated, with a 95% bootstrap CI over scenarios."""
    cost, tonnes = np.asarray(cost, float), np.asarray(tonnes, float)
    est = cost.sum() / tonnes.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cost), (n_boot, len(cost)))
    boots = cost[idx].sum(1) / tonnes[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, (hi - lo) / 2


def summarize(df):
    out = []
    for name, g in df.groupby("policy", sort=False):
        row = {"policy": name, "emissions_median": g["emissions_t"].median()}
        for m in METRICS:
            row[m] = g[m].mean()
            row[m + "_ci"] = ci95(g[m])
        # pooled ratio: robust to years where little is mitigated
        row["cost_per_t_mitigated"], row["cost_per_t_mitigated_ci"] = ratio_ci(
            g["program_cost_k"] * 1000, g["mitigated_t"])
        out.append(row)
    return pd.DataFrame(out)


def paired_vs_fixed(df):
    """Per-scenario difference from the fixed schedule (same leaks, same seed)."""
    piv = df.pivot(index="seed", columns="policy", values="emissions_t")
    rows = []
    for p in piv.columns:
        if p == "Fixed schedule":
            continue
        diff = piv[p] - piv["Fixed schedule"]
        pct = 100 * diff / piv["Fixed schedule"]
        rows.append({"policy": p, "mean_change_t": diff.mean(), "ci_t": ci95(diff),
                     "median_change_pct": pct.median(), "scenarios_better": int((diff < 0).sum()),
                     "scenarios": len(diff)})
    return pd.DataFrame(rows)


def fmt(summ, cols):
    show = summ[["policy"]].copy()
    for m, lab, d in cols:
        show[lab] = [f"{v:.{d}f} ± {c:.{d}f}" for v, c in zip(summ[m], summ[m + "_ci"])]
    return show.to_markdown(index=False)


def style(ax):
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def bar(ax, labels, vals, errs, color, fmt="{:.0f}"):
    x = np.arange(len(labels))
    ax.bar(x, vals, 0.62, yerr=errs, color=color, edgecolor="white", linewidth=2,
           error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + max(vals) * 0.015, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(x, labels)
    style(ax)


def grouped(ax, labels, summ, key_a, key_b, lab_a, lab_b, col_a=BLUE, col_b=ORANGE):
    x, w = np.arange(len(labels)), 0.36
    top = max(summ[key_b].max(), summ[key_a].max())
    for off, col, k, lab in [(-w / 2, col_a, key_a, lab_a), (w / 2, col_b, key_b, lab_b)]:
        ax.bar(x + off, summ[k], w, yerr=summ[k + "_ci"], color=col, label=lab, edgecolor="white",
               linewidth=2, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2})
        for xi, v, e in zip(x, summ[k], summ[k + "_ci"]):
            ax.text(xi + off, v + e + top * 0.015, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, top * 1.35)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    style(ax)


def short(name):
    return {"Fixed schedule": "Fixed", "Greedy risk": "Greedy", "Fair DQN (tail)": "Fair DQN\n(tail)"}.get(name, name)


def figures(summ, df, cap=None):
    os.makedirs("figures", exist_ok=True)
    labels = [short(p) for p in summ["policy"]]

    fig, ax = plt.subplots(figsize=(10, 4))
    bar(ax, labels, summ["emissions_t"], summ["emissions_t_ci"], BLUE)
    ax.set_ylabel("Methane emitted in one year (tonnes)")
    ax.set_title("Methane emitted with the same crew (mean of 30 held-out scenarios, 95% CI)", loc="left", color=INK)
    fig.savefig("figures/emissions_by_policy.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    bar(ax, labels, summ["cost_per_t_mitigated"], summ["cost_per_t_mitigated_ci"], BLUE, fmt="${:.0f}")
    ax.set_ylabel("Program cost per tonne mitigated ($)")
    ax.set_title("Program cost per tonne of methane avoided vs no LDAR program (lower is better)",
                 loc="left", color=INK)
    fig.savefig("figures/cost_per_tonne.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped(ax, labels, summ, "dur_g0", "dur_g1", "Group A (near crew base)", "Group B (remote, higher-burden)")
    ax.set_ylabel("Mean days a leak emits")
    ax.set_title("Average leak duration by community group", loc="left", color=INK)
    fig.savefig("figures/leak_duration_by_group.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped(ax, labels, summ, "p90_g0", "p90_g1", "Group A (near crew base)", "Group B (remote, higher-burden)")
    ax.set_ylabel("90th-percentile leak duration (days)")
    ax.set_title("The longest-running leaks by community group (90th percentile)", loc="left", color=INK)
    fig.savefig("figures/long_leaks_by_group.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped(ax, labels, summ, "dur_far", "dur_near", "Other sites", "Within 1,000 ft of homes or schools",
            col_a=BLUE, col_b=ORANGE)
    ax.set_ylabel("Mean days a leak emits")
    ax.set_title("Average leak duration by proximity to homes and schools", loc="left", color=INK)
    fig.savefig("figures/leak_duration_by_proximity.png"); plt.close(fig)

    # Training curves
    log = pd.read_csv("results/training_log.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, lab in [("q_learning", "Q-learning"), ("dqn", "DQN"), ("fair_dqn", "Fair DQN"),
                      ("fair_dqn_tail", "Fair DQN (tail)")]:
        g = log[log.agent == name]
        if g.empty:
            continue
        frac = g.episode / g.episode.max()
        axes[0].plot(frac, g.emissions_t.rolling(30, min_periods=1).median(), color=COLORS[lab], lw=2, label=lab)
        axes[1].plot(frac, (g.dur_g1 - g.dur_g0).rolling(30, min_periods=1).mean(), color=COLORS[lab], lw=2, label=lab)
    axes[0].set_ylabel("Tonnes per simulated year"); axes[0].set_title("Emissions during training (rolling median)", loc="left")
    axes[1].set_ylabel("Group B minus group A (days)"); axes[1].set_title("Leak-duration gap during training", loc="left")
    axes[1].axhline(0, color=MUTED, lw=1)
    for a in axes:
        a.set_xlabel("Share of training completed"); style(a)
    axes[0].legend(frameon=False)
    fig.savefig("figures/training_curves.png"); plt.close(fig)

    # Crew-capacity sensitivity
    if cap is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for p in ["Fixed schedule", "Greedy risk", "DQN", "Fair DQN", "Fair DQN (tail)"]:
            g = cap[cap.policy == p].groupby("capacity")
            em, gap = g.emissions_t.mean(), g.dur_gap.mean()
            axes[0].plot(em.index, em.values, "-o", color=COLORS[p], lw=2, ms=6)
            axes[1].plot(gap.index, gap.values, "-o", color=COLORS[p], lw=2, ms=6, label=p)
        axes[0].set_ylabel("Methane emitted (tonnes / year)")
        axes[0].set_title("Emissions vs crew capacity", loc="left")
        axes[1].set_ylabel("Group B minus group A (days)")
        axes[1].set_title("Leak-duration gap vs crew capacity", loc="left")
        axes[1].axhline(0, color=MUTED, lw=1)
        for a in axes:
            a.set_xlabel("Sites the crew can inspect per week"); a.set_xticks(CAPACITIES); style(a)
        h, l = axes[1].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
        fig.text(0.01, -0.16, "Agents were trained at 8 sites per week and evaluated unchanged at other capacities.",
                 fontsize=9, color=MUTED)
        fig.savefig("figures/capacity_sensitivity.png"); plt.close(fig)

    # Fairness trade-off
    cfg = json.load(open("models/config.json"))
    sweep_rows = []
    for e in sorted(set(cfg.get("sweep_eps_days", []) + [cfg["fair_eps_days"]])):
        path = "models/fair_dqn.pt" if e == cfg["fair_eps_days"] else f"models/fair_dqn_eps{int(e)}.pt"
        if os.path.exists(path):
            a = DQNAgent(fair=True).load(path); a.name = f"eps={e:g}"
            r = pd.DataFrame(run_policy(a, EVAL_SEEDS))
            sweep_rows.append({"eps_days": e, "emissions_t": r.emissions_t.mean(), "dur_gap": r.dur_gap.mean()})
    if sweep_rows:
        sw = pd.DataFrame(sweep_rows).sort_values("eps_days")
        sw.to_csv("results/fairness_sweep.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(sw.dur_gap, sw.emissions_t, "-o", color=ORANGE, lw=2, ms=8, label="Fair DQN, labelled with its allowed gap")
        for k, (_, r) in enumerate(sw.iterrows()):
            ax.annotate(f"{r.eps_days:g} d", (r.dur_gap, r.emissions_t), textcoords="offset points",
                        xytext=(-6, 10) if k % 2 == 0 else (-6, -16), fontsize=9, color=MUTED)
        for _, r in summ.iterrows():
            if r.policy in ("Fair DQN", "Random"):
                continue
            ax.plot(r.dur_gap, r.emissions_t, "o", color=COLORS.get(r.policy, MUTED), ms=8)
            off = (-8, 8) if r.policy == "Fair DQN (tail)" else (8, -12)
            ax.annotate(r.policy, (r.dur_gap, r.emissions_t), textcoords="offset points", xytext=off,
                        ha="right" if off[0] < 0 else "left", fontsize=9, color=INK)
        ax.set_xlabel("Leak-duration gap, group B minus group A (days)")
        ax.set_ylabel("Methane emitted (tonnes / year)")
        ax.set_title("What fairness costs in methane", loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, loc="best")
        fig.savefig("figures/fairness_tradeoff.png"); plt.close(fig)


def main(quick=False):
    os.makedirs("results", exist_ok=True)
    print("Simulating the no-LDAR counterfactual for each scenario")
    none = pd.DataFrame(run_policy(NoInspection(), EVAL_SEEDS))
    rows = []
    for p in load_policies():
        print(f"Evaluating {p.name} on {len(EVAL_SEEDS)} held-out scenarios")
        rows += run_policy(p, EVAL_SEEDS)
    df = add_mitigation(pd.DataFrame(rows), none)
    df.to_csv("results/eval_per_seed.csv", index=False)
    summ = summarize(df)
    summ.to_csv("results/summary.csv", index=False)
    paired = paired_vs_fixed(df)
    paired.to_csv("results/paired_vs_fixed.csv", index=False)

    cap = None
    if not quick:
        cap_rows = []
        pols = [p for p in load_policies() if p.name in ("Fixed schedule", "Greedy risk", "DQN", "Fair DQN", "Fair DQN (tail)")]
        for c in CAPACITIES:
            print(f"Capacity sensitivity: {c} sites per week")
            for p in pols:
                cap_rows += run_policy(p, EVAL_SEEDS, capacity=c)
        cap = pd.DataFrame(cap_rows)
        cap.to_csv("results/capacity_sensitivity.csv", index=False)

    md = ["## Main results (mean ± 95% CI over 30 held-out scenarios)\n",
          fmt(summ, [("emissions_t", "Methane (t/yr)", 1), ("cost_per_t_mitigated", "$ per t mitigated", 0),
                     ("violations", "Violations", 1), ("dur_g0", "Leak days A", 1),
                     ("dur_g1", "Leak days B", 1), ("dur_gap", "Gap B-A", 1)]),
          "\n\n## Change in methane vs the fixed schedule, same scenarios (paired)\n",
          paired.round(1).to_markdown(index=False),
          "\n\n## Longest-running leaks by group (days)\n",
          fmt(summ, [("p90_g0", "90th pct A", 1), ("p90_g1", "90th pct B", 1), ("p90_gap", "90th pct gap", 1),
                     ("max_g0", "Max A", 0), ("max_g1", "Max B", 0)]),
          "\n\n## By proximity to homes and schools (days)\n",
          fmt(summ, [("dur_near", "Mean, near homes", 1), ("dur_far", "Mean, other sites", 1),
                     ("dur_gap_near", "Gap near-other", 1), ("p90_near", "90th pct near", 1),
                     ("p90_far", "90th pct other", 1)]),
          "\n\n## Emissions per site by group (t/yr)\n",
          fmt(summ, [("emis_per_site_g0", "Per site, A", 2), ("emis_per_site_g1", "Per site, B", 2),
                     ("insp_per_site_g0", "Inspections per site, A", 1),
                     ("insp_per_site_g1", "Inspections per site, B", 1)])]
    if cap is not None:
        t = cap.groupby(["capacity", "policy"], sort=False)[["emissions_t", "dur_gap"]].mean().round(1)
        md += ["\n\n## Crew-capacity sensitivity (mean over 30 scenarios)\n",
               t.unstack("capacity").to_markdown()]
    text = "".join(md) + "\n"
    open("results/summary.md", "w").write(text)
    print("\n" + text)
    figures(summ, df, cap)
    print("Figures written to figures/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the crew-capacity sensitivity analysis")
    main(**vars(ap.parse_args()))
