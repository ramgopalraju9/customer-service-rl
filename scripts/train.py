"""
CLI entry point for SAC training.

Usage:
    python scripts/train.py --episodes 500 --eval-freq 50 --checkpoint-freq 100
"""

import argparse
import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger


def main():
    parser = argparse.ArgumentParser(description="SAC Training for RL-CAS")
    parser.add_argument("--episodes", type=int, default=None, help="Total training episodes")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for updates")
    parser.add_argument("--eval-freq", type=int, default=None, help="Evaluate every N episodes")
    parser.add_argument("--checkpoint-freq", type=int, default=None, help="Checkpoint every N episodes")
    parser.add_argument(
        "--warm-start",
        type=str,
        default=None,
        help=(
            "Path to a DAgger replay pickle produced by "
            "scripts/harvest_llm_trajectories.py. STRONGLY recommended — "
            "without it the cold-start policy cannot meaningfully learn "
            "the consult_llm meta-action."
        ),
    )
    parser.add_argument(
        "--gemini-oracle-prob",
        type=float,
        default=0.1,
        help=(
            "Fraction of training-time consult_llm calls routed to real "
            "Gemini (rest use the deterministic stub oracle). Default 0.1."
        ),
    )
    args = parser.parse_args()

    logger.info("=== SAC Training CLI ===")

    from src.service.training import create_trainer

    trainer = create_trainer(gemini_oracle_prob=args.gemini_oracle_prob)

    if args.episodes is not None:
        trainer.total_episodes = args.episodes
    if args.batch_size is not None:
        trainer.batch_size = args.batch_size
    if args.eval_freq is not None:
        trainer.eval_freq = args.eval_freq
    if args.checkpoint_freq is not None:
        trainer.checkpoint_freq = args.checkpoint_freq

    if args.warm_start:
        n = trainer.load_warm_start(args.warm_start)
        logger.info(f"warm-start: {n} transitions loaded into replay buffer")
    else:
        logger.warning(
            "no --warm-start provided; cold-start training on the new action "
            "space typically converges slowly"
        )

    logger.info(
        f"config: episodes={trainer.total_episodes}, batch={trainer.batch_size}, "
        f"eval_freq={trainer.eval_freq}, ckpt_freq={trainer.checkpoint_freq}, "
        f"warm_start={args.warm_start or 'none'}"
    )

    try:
        metrics = trainer.train()
        logger.info(f"training complete: {len(metrics)} episodes")
    except KeyboardInterrupt:
        logger.info("training interrupted by user")
        trainer.stop()
    except Exception as exc:
        logger.error(f"training failed: {exc}")
        raise


if __name__ == "__main__":
    main()
