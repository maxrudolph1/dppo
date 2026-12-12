"""Plot dexterous DPPO training metrics against simulator transitions."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_total(values, window):
    prefix = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    right = np.arange(1, len(prefix))
    return prefix[right] - prefix[np.maximum(0, right - window)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.metrics.open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    steps = np.array([row["environment_steps"] for row in rows])
    if not len(steps):
        raise ValueError("No training metrics are available")
    rewards = np.array([row["mean_step_reward"] for row in rows])
    episodes = np.array([row["episodes"] for row in rows])
    returns = np.array([row["episode_return_sum"] for row in rows])
    lengths = np.array([row["episode_length_sum"] for row in rows])
    window = 20
    counts = rolling_total(episodes, window)
    denominator = np.where(counts > 0, counts, np.nan)
    fig, panels = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True)
    values = (
        (rewards, "Mean reward per step"),
        (rolling_total(returns, window) / denominator, "Mean episodic return"),
        (np.cumsum(returns), "Cumulative return across completed episodes"),
        (rolling_total(lengths, window) / denominator, "Mean episode length (steps)"),
    )
    for panel, (y, title) in zip(panels.flat, values):
        panel.plot(steps / 1e6, y, color="#125b8c", linewidth=1.3)
        panel.set_title(title, loc="left")
        panel.axhline(0, color="#888888", linewidth=0.5)
        panel.grid(alpha=0.22)
    for panel in panels[-1]:
        panel.set_xlabel("Environment transitions (millions)")
    fig.suptitle(
        f"DeXtreme DPPO · Joint-space baseline\n"
        f"{sum(episodes):,} completed episodes · "
        f"Episodic means use the last {window} rollouts",
        fontsize=14,
    )
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
