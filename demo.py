"""Live demo: run one simulated year on a held-out scenario and compare policies.

    python demo.py                      # Fixed, greedy, DQN and Fair DQN on seed 1007
    python demo.py --seed 1007 --weeks 6

Prints the first few weekly schedules, a year-end scorecard, and saves a map
of the gas field (figures/field_map.png) showing how often each site was
inspected under each policy.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ldar.env import LDAREnv
from ldar.baselines import FixedSchedule, GreedyRisk
from ldar.agents import DQNAgent

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def site_label(env, i):
    f = env.field
    tag = "B" if f.group[i] else "A"
    return f"S{i:02d}{tag}"


def run(policy, seed, weeks_to_print):
    env = LDAREnv()
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action = policy.act(obs, env)
        if env.week < weeks_to_print:
            req = env.required_mask()
            chosen = np.where(action)[0]
            parts = [site_label(env, i) + ("*" if req[i] else "") for i in chosen]
            print(f"  week {env.week + 1:2d}: " + " ".join(parts))
        obs, _, done, _, info = env.step(action)
        if env.week <= weeks_to_print and info["site_found"].sum():
            found = np.where(info["site_found"] > 0)[0]
            print("           leaks found at " + ", ".join(f"{site_label(env, i)} ({int(info['site_found'][i])})" for i in found))
    return env


def main(seed=1007, weeks=4):
    fixed = FixedSchedule()
    greedy = GreedyRisk()
    dqn = DQNAgent().load("models/dqn.pt"); dqn.name = "DQN"
    fair = DQNAgent(fair=True).load("models/fair_dqn.pt"); fair.name = "Fair DQN"
    tail = DQNAgent(fair=True).load("models/fair_dqn_tail.pt"); tail.name = "Fair DQN (tail)"
    print(f"Scenario seed {seed} (never seen in training). Sites ending in A are near the crew base,")
    print("sites ending in B are in the remote higher-burden community. * = required by regulation.\n")

    envs = {}
    for p in (fixed, greedy, dqn, fair, tail):
        if p is tail:
            envs[p.name] = run(p, seed, 0)   # scorecard only
            continue
        print(f"{p.name}: first {weeks} weekly schedules")
        envs[p.name] = run(p, seed, weeks)
        print()

    print("Year-end scorecard")
    print(f"{'Policy':17s}{'Methane (t)':>12s}{'Violations':>11s}{'Leak days A':>13s}{'Leak days B':>13s}{'Longest A':>11s}{'Longest B':>11s}")
    for name, env in envs.items():
        s = env.summary()
        print(f"{name:17s}{s['emissions_t']:12.1f}{s['violations']:11d}{s['dur_g0']:13.1f}{s['dur_g1']:13.1f}"
              f"{s['max_g0']:11.0f}{s['max_g1']:11.0f}")

    # Map of the field: marker size = inspections that year
    os.makedirs("figures", exist_ok=True)
    names = ["Greedy risk", "DQN", "Fair DQN"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        env = envs[name]
        f = env.field
        for g, col, lab in [(0, BLUE, "Group A (near base)"), (1, ORANGE, "Group B (remote, higher-burden)")]:
            m = f.group == g
            ax.scatter(f.pos[m, 0], f.pos[m, 1], s=12 + 22 * env.inspections[m], color=col, alpha=0.75,
                       edgecolor="white", linewidth=1.5, label=lab)
        near = f.near_occupied
        ax.scatter(f.pos[near, 0], f.pos[near, 1], s=10, marker="x", color=INK, linewidth=1, label="Near homes or schools")
        ax.plot(0, 0, marker="s", color=INK, ms=8)
        ax.annotate("crew base", (0, 0), xytext=(-20, -26), textcoords="offset points", fontsize=9, color=MUTED)
        s = env.summary()
        ax.set_title(f"{name}\n{s['emissions_t']:.0f} t methane, leaks open {s['dur_g0']:.0f} d (A) vs {s['dur_g1']:.0f} d (B)",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("km east of base")
    axes[0].set_ylabel("km north of base")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08),
               markerscale=0.6)
    fig.suptitle("Bigger dot = inspected more often during the simulated year", x=0.01, y=1.06, ha="left",
                 color=MUTED, fontsize=10)
    fig.savefig("figures/field_map.png", dpi=150, bbox_inches="tight")
    print("\nSaved figures/field_map.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1007)
    p.add_argument("--weeks", type=int, default=4)
    main(**vars(p.parse_args()))
