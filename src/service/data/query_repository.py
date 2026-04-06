"""
QueryRepository — loads synthetic query datasets from disk and exposes
sampling primitives used by the RL environment's EpisodeManager.

Dataset files are produced by `scripts/setup_environment.py` which calls
`src.service.data.query_generator.generate_queries`.
"""

import json
import os
import random
from typing import List, Optional

from starlette import status

from src import logger
from src.core.constants import (
    data_training_queries_file,
    data_evaluation_queries_file,
)
from src.core.enums import ExceptionMessages
from src.expection.exception_handling import UncheckedException
from src.schemas.query import QueryData, QueryDataset


class QueryRepository:
    """
    In-memory repository backed by on-disk JSON files.

    Responsibilities:
      - Load training + evaluation query datasets on construction.
      - Provide random sampling (optionally seeded) for episode resets.
      - Expose the full training corpus for TF-IDF fitting by EpisodeManager.
    """

    def __init__(
        self,
        training_path: Optional[str] = None,
        evaluation_path: Optional[str] = None,
    ):
        self._training_path = training_path or data_training_queries_file
        self._evaluation_path = evaluation_path or data_evaluation_queries_file

        self._training: List[QueryData] = self._load(self._training_path)
        self._evaluation: List[QueryData] = self._load(self._evaluation_path)

        if not self._training:
            raise UncheckedException(
                class_name="QueryRepository",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=ExceptionMessages.QUERY_REPO_EMPTY,
            )

        logger.info(
            f"QueryRepository loaded {len(self._training)} training "
            f"and {len(self._evaluation)} evaluation queries"
        )

    # ── Loading ──────────────────────────────────────────────────────────

    def _load(self, path: str) -> List[QueryData]:
        if not os.path.exists(path):
            raise UncheckedException(
                class_name="QueryRepository",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=ExceptionMessages.DATA_FILE_NOT_FOUND,
                path=path,
            )
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            dataset = QueryDataset.model_validate(raw)
            return dataset.queries
        except UncheckedException:
            raise
        except Exception as e:
            raise UncheckedException(
                class_name="QueryRepository",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                exception_code=ExceptionMessages.DATA_LOAD_FAILED,
                path=path,
                error=str(e),
            )

    # ── Sampling ─────────────────────────────────────────────────────────

    def sample_random_query(self, seed: Optional[int] = None) -> QueryData:
        """
        Return one random training query.

        Args:
            seed: Optional RNG seed. When provided, the same seed always
                  returns the same query — used for reproducible episodes.
        """
        rng = random.Random(seed) if seed is not None else random
        return rng.choice(self._training)

    def get_training_queries(self) -> List[QueryData]:
        """Return the full training corpus (used for TF-IDF fitting)."""
        return list(self._training)

    def get_evaluation_queries(self) -> List[QueryData]:
        """Return the full evaluation set."""
        return list(self._evaluation)

    def __len__(self) -> int:
        return len(self._training)