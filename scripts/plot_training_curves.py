"""
Plot training curves from metrics/training_metrics.json.

Produces a multi-panel PNG:
  - Episode reward over training
  - Resolution rate (rolling average)
  - Oracle consult rate (rolling average)
  - Steps per episode

Usage:
    python scripts/plot_training_curves.py [--metrics metrics/training_metrics.json] [--out metrics/training_curves.png]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rolling_mean(arr, window=50):
    """Simple rolling mean with same-length output (padded at start)."""
    if len(arr) < window:
        window = max(1, len(arr))
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    result = np.empty_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        w = min(i + 1, window)
        result[i] = (cumsum[i + 1] - cumsum[i + 1 - w]) / w
    return result


def main():
    parser = argparse.ArgumentParser(description="Plot RL-CAS training curves")
    parser.add_argument(
        "--metrics", type=str,
        default="metrics/training_metrics.json",
        help="Path to training_metrics.json",
    )
    parser.add_argument(
        "--out", type=str,
        default="metrics/training_curves.png",
        help="Output PNG path",
    )
    parser.add_argument("--window", type=int, default=50, help="Rolling average window")
    args = parser.parse_args()

    with open(args.metrics) as f:
        metrics = json.load(f)

    episodes = np.array([m["episode"] for m in metrics])
    rewards = np.array([m["episode_reward"] for m in metrics])
    steps = np.array([m["episode_steps"] for m in metrics])
    resolved = np.array([1.0 if m.get("resolution_status") == "resolved" else 0.0 for m in metrics])
    oracle_counts = np.array([m.get("oracle_consult_count", 0) for m in metrics], dtype=np.float64)
    # Oracle rate = consults / steps (avoid div-by-zero)
    oracle_rate = np.where(steps > 0, oracle_counts / steps, 0.0)

    # Rolling averages
    w = args.window
    reward_smooth = rolling_mean(rewards, w)
    resolution_smooth = rolling_mean(resolved, w)
    oracle_smooth = rolling_mean(oracle_rate, w)
    steps_smooth = rolling_mean(steps.astype(np.float64), w)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("RL-CAS Training Curves — SAC with LLM Oracle Action", fontsize=14)

    # Reward
    ax = axes[0, 0]
    ax.plot(episodes, rewards, alpha=0.15, color="steelblue", label="raw")
    ax.plot(episodes, reward_smooth, color="steelblue", linewidth=2, label=f"rolling {w}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Episode Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Resolution rate
    ax = axes[0, 1]
    ax.plot(episodes, resolution_smooth, color="forestgreen", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Resolution Rate")
    ax.set_title(f"Resolution Rate (rolling {w})")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Oracle consult rate
    ax = axes[1, 0]
    ax.plot(episodes, oracle_smooth, color="darkorange", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Oracle Consult Rate")
    ax.set_title(f"Oracle Consult Rate (rolling {w})")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Steps per episode
    ax = axes[1, 1]
    ax.plot(episodes, steps, alpha=0.15, color="mediumpurple", label="raw")
    ax.plot(episodes, steps_smooth, color="mediumpurple", linewidth=2, label=f"rolling {w}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.set_title("Steps per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.savefig(args.out, dpi=150)
    print(f"training curves saved to {args.out}")


if __name__ == "__main__":
    main()
