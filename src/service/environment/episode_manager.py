"""
EpisodeManager — query sampling for the RL environment.

No embedding encoding is done here. The text-based observation is consumed
directly by the LLM agent without any numeric transformation.
"""

from typing import Optional

from src import logger
from src.schemas.query import QueryData
from src.service.data.query_repository import QueryRepository


class EpisodeManager:
    """Samples queries for episodes."""

    def __init__(self, query_repository: QueryRepository):
        self.query_repository = query_repository
        self._episode_count = 0
        logger.info("EpisodeManager initialised (text-based observations, no embedding)")

    def sample_query(self, seed: Optional[int] = None) -> QueryData:
        """Return one query for a new episode. Seeded calls are reproducible."""
        query = self.query_repository.sample_random_query(seed=seed)
        self._episode_count += 1
        return query

    def get_episode_count(self) -> int:
        return self._episode_count

