"""
One-shot data setup for rl-cas.

Generates the training + evaluation customer query datasets consumed by the
RL environment's EpisodeManager. The knowledge base is NOT generated here —
it is owned by the mock enterprise backend (`mock/utilities/mock_data_factory.py`).

Usage
-----
    python scripts/setup_environment.py
    python scripts/setup_environment.py --train 1000 --eval 100 --seed 42

Outputs
-------
    data/queries/training_queries.json
    data/queries/evaluation_queries.json
"""

import argparse
import os
import sys

# Ensure repository root is on sys.path when run as `python scripts/...`.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import logger  # noqa: E402
from src.core.constants import (  # noqa: E402
    data_training_queries_file,
    data_evaluation_queries_file,
    num_training_queries,
    num_evaluation_queries,
)
from src.service.data.query_generator import (  # noqa: E402
    generate_queries,
    write_queries_to_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate rl-cas query datasets.")
    parser.add_argument("--train", type=int, default=num_training_queries,
                        help=f"Number of training queries (default: {num_training_queries})")
    parser.add_argument("--eval", type=int, default=num_evaluation_queries,
                        help=f"Number of evaluation queries (default: {num_evaluation_queries})")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for reproducibility (default: 42)")
    args = parser.parse_args()

    logger.info(
        f"Generating {args.train} training and {args.eval} evaluation queries "
        f"(seed={args.seed})"
    )

    # Use disjoint seeds so train and eval don't collide.
    train_queries = generate_queries(total=args.train, seed=args.seed)
    eval_queries = generate_queries(total=args.eval, seed=args.seed + 10_000)

    write_queries_to_json(train_queries, data_training_queries_file)
    write_queries_to_json(eval_queries, data_evaluation_queries_file)

    logger.info("Data setup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())