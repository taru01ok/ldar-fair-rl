"""Train the three RL agents and save them to models/.

    python train.py            # main agents (about 2 to 3 minutes on a laptop CPU)
    python train.py --sweep    # also train fair DQNs for the fairness trade-off curve

Training uses leak-scenario seeds 0..(episodes-1). Evaluation (evaluate.py)
uses held-out seeds 1000..1029, so agents are never tested on scenarios they
trained on.
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from ldar.env import LDAREnv
from ldar.agents import TabularQAgent, DQNAgent

TAB_EPISODES = 1500
DQN_EPISODES = 300
REWARD_CLIP = 2.0                       # $k cap on one site-week's cost in DQN targets
FAIR_EPS_DAYS = 3.0                     # allowed gap in mean leak duration (days)
TAIL_EPS_DAYS = 10.0                    # allowed gap in 90th-percentile leak duration (days)
SWEEP_EPS_DAYS = [0.0, 6.0, 10.0, 20.0]  # extra points for the trade-off curve


def main(sweep=False):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    np.random.seed(0)
    torch.manual_seed(0)
    env = LDAREnv()
    logs = []

    jobs = [("q_learning", TabularQAgent(seed=0), TAB_EPISODES, "npz"),
            ("dqn", DQNAgent(seed=0, reward_clip=REWARD_CLIP), DQN_EPISODES, "pt"),
            ("fair_dqn", DQNAgent(seed=0, fair=True, eps_days=FAIR_EPS_DAYS, reward_clip=REWARD_CLIP), DQN_EPISODES, "pt"),
            ("fair_dqn_tail", DQNAgent(seed=0, fair=True, fairness="tail", eps_days=TAIL_EPS_DAYS, reward_clip=REWARD_CLIP),
             DQN_EPISODES, "pt")]
    if sweep:
        jobs += [(f"fair_dqn_eps{int(e)}", DQNAgent(seed=0, fair=True, eps_days=e, reward_clip=REWARD_CLIP), DQN_EPISODES, "pt")
                 for e in SWEEP_EPS_DAYS]

    for name, agent, episodes, ext in jobs:
        print(f"\nTraining {name} for {episodes} episodes")
        t = time.time()
        np.random.seed(0)
        hist = agent.train(env, episodes, log_every=max(episodes // 5, 1))
        agent.save(f"models/{name}.{ext}")
        extra = f", kept checkpoint from episode {agent.best_episode} (validation seeds 900-919)" if ext == "pt" else ""
        print(f"  done in {time.time() - t:.0f}s{extra}, saved models/{name}.{ext}")
        df = pd.DataFrame(hist)
        df["agent"] = name
        logs.append(df)

    pd.concat(logs).to_csv("results/training_log.csv", index=False)
    with open("models/config.json", "w") as f:
        json.dump({"tabular_episodes": TAB_EPISODES, "dqn_episodes": DQN_EPISODES,
                   "reward_clip": REWARD_CLIP, "fair_eps_days": FAIR_EPS_DAYS, "tail_eps_days": TAIL_EPS_DAYS, "sweep_eps_days": SWEEP_EPS_DAYS if sweep else []}, f, indent=2)
    print("\nSaved training log to results/training_log.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", action="store_true", help="also train the fairness trade-off agents")
    main(**vars(p.parse_args()))
