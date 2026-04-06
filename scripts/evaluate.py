"""
CLI entry point for SAC evaluation.

Usage:
    python scripts/evaluate.py --episodes 20 --checkpoint checkpoints/sac_final.pt
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger


def main():
    parser = argparse.ArgumentParser(description="SAC Evaluation for RL-CAS")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to agent checkpoint")
    parser.add_argument("--deterministic", action="store_true", default=True, help="Use deterministic policy")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for results")
    args = parser.parse_args()

    logger.info("=== SAC Evaluation CLI ===")

    from src.service.training import create_trainer

    trainer = create_trainer()

    if args.checkpoint:
        trainer.agent.load(args.checkpoint)
        logger.info(f"loaded checkpoint: {args.checkpoint}")

    results = trainer.evaluate(
        num_episodes=args.episodes,
        deterministic=args.deterministic,
    )

    logger.info(
        f"evaluation results: avg_reward={results['avg_reward']:.2f}, "
        f"avg_steps={results['avg_steps']:.1f}, "
        f"resolution_rate={results['resolution_rate']:.2%}"
    )

    # Print category breakdown
    for cat, data in results.get("category_breakdown", {}).items():
        logger.info(f"  {cat}: count={data['count']}, resolution_rate={data['resolution_rate']:.2%}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"results written to {args.output}")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
