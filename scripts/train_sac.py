#!/usr/bin/env python3
"""
train_sac.py — Full SAC training pipeline with DAgger warm-start.

Steps:
  1. Harvest DAgger expert trajectories (if buffer doesn't exist or --force-harvest)
  2. Create SAC trainer with the updated 307-dim observation space
  3. Load DAgger buffer into the replay buffer (warm-start)
  4. Run SAC training for N episodes
  5. Save final checkpoint + metrics

Usage:
    python scripts/train_sac.py [--episodes 5000] [--dagger-episodes 2000]
    python scripts/train_sac.py --force-harvest  # re-harvest even if buffer exists
    python scripts/train_sac.py --skip-harvest    # skip DAgger, train from scratch
"""

import argparse
import os
import sys
import time

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="SAC training with DAgger warm-start")
    parser.add_argument("--episodes", type=int, default=5000, help="Total SAC training episodes")
    parser.add_argument("--dagger-episodes", type=int, default=2000, help="DAgger harvest episodes")
    parser.add_argument("--dagger-path", type=str, default="data/dagger_buffer.pkl", help="DAgger buffer path")
    parser.add_argument("--force-harvest", action="store_true", help="Re-harvest DAgger even if exists")
    parser.add_argument("--skip-harvest", action="store_true", help="Skip DAgger warm-start entirely")
    parser.add_argument("--eval-freq", type=int, default=100, help="Evaluate every N episodes")
    parser.add_argument("--checkpoint-freq", type=int, default=500, help="Checkpoint every N episodes")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for agent updates")
    parser.add_argument("--oracle-prob", type=float, default=0.1, help="Fraction of consult_llm using real LLM")
    args = parser.parse_args()

    print("=" * 70)
    print("RL-CAS SAC Training Pipeline")
    print("=" * 70)
    print(f"  SAC episodes:     {args.episodes}")
    print(f"  DAgger episodes:  {args.dagger_episodes}")
    print(f"  DAgger buffer:    {args.dagger_path}")
    print(f"  Eval frequency:   {args.eval_freq}")
    print(f"  Checkpoint freq:  {args.checkpoint_freq}")
    print(f"  Batch size:       {args.batch_size}")
    print(f"  Oracle LLM prob:  {args.oracle_prob}")
    print(f"  Skip harvest:     {args.skip_harvest}")
    print(f"  Force harvest:    {args.force_harvest}")
    print("=" * 70)

    # ── Step 1: DAgger Harvest ────────────────────────────────────────────────
    if not args.skip_harvest:
        need_harvest = args.force_harvest or not os.path.exists(args.dagger_path)
        if need_harvest:
            print("\n[Step 1/3] Harvesting DAgger expert trajectories...")
            from scripts.harvest_dagger import harvest
            harvest(args.dagger_episodes, args.dagger_path)
        else:
            print(f"\n[Step 1/3] DAgger buffer exists at {args.dagger_path}, skipping harvest.")
            print(f"  (use --force-harvest to re-harvest)")
    else:
        print("\n[Step 1/3] Skipping DAgger harvest (--skip-harvest).")

    # ── Step 2: Create Trainer ────────────────────────────────────────────────
    print("\n[Step 2/3] Creating SAC trainer...")
    from src.service.training import create_trainer

    trainer = create_trainer(llm_oracle_prob=args.oracle_prob)
    trainer.total_episodes = args.episodes
    trainer.batch_size = args.batch_size
    trainer.eval_freq = args.eval_freq
    trainer.checkpoint_freq = args.checkpoint_freq

    print(f"  Observation dim:  {trainer.buffer.observation_dim}")
    print(f"  Buffer capacity:  {trainer.buffer.capacity}")
    print(f"  Agent device:     {trainer.agent.device}")

    # ── Step 3: Warm-start + Train ────────────────────────────────────────────
    if not args.skip_harvest and os.path.exists(args.dagger_path):
        print(f"\n[Step 3/3] Loading DAgger warm-start from {args.dagger_path}...")
        n_loaded = trainer.load_warm_start(args.dagger_path)
        print(f"  Loaded {n_loaded} transitions into replay buffer")
        print(f"  Buffer size after warm-start: {trainer.buffer.size}")
    else:
        print("\n[Step 3/3] No warm-start — training from scratch.")

    print(f"\nStarting SAC training ({args.episodes} episodes)...\n")
    start_time = time.time()

    try:
        metrics = trainer.train()
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user. Saving current checkpoint...")
        trainer.agent.save("checkpoints/sac_interrupted.pt")
        trainer._save_metrics()
        metrics = trainer.get_metrics()

    elapsed = time.time() - start_time

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Total episodes:   {len(metrics)}")
    print(f"  Elapsed time:     {elapsed:.1f}s ({elapsed/60:.1f} min)")

    if metrics:
        # Last 100 episode stats
        recent = metrics[-100:]
        avg_reward = sum(m["episode_reward"] for m in recent) / len(recent)
        avg_steps = sum(m["episode_steps"] for m in recent) / len(recent)
        resolved = sum(1 for m in recent if m["resolution_status"] == "resolved")
        print(f"  Avg reward (last 100):  {avg_reward:.2f}")
        print(f"  Avg steps (last 100):   {avg_steps:.1f}")
        print(f"  Resolution rate (last 100): {resolved}/{len(recent)} ({resolved/len(recent)*100:.1f}%)")

        # Check if final eval exists
        if "eval" in metrics[-1]:
            ev = metrics[-1]["eval"]
            print(f"  Final eval reward:      {ev.get('avg_reward', 0):.2f}")
            print(f"  Final eval resolution:  {ev.get('resolution_rate', 0)*100:.1f}%")

    print(f"\n  Checkpoint: checkpoints/sac_final.pt")
    print(f"  Metrics:    metrics/training_metrics.json")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())

