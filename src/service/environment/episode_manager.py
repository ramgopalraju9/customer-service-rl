"""
EpisodeManager — query sampling + TF-IDF encoding for the RL environment.

Wraps QueryRepository with a TfidfVectorizer fitted on the training corpus.
Produces a fixed-width dense embedding (obs_query_embedding_dim) used as
the leading block of the environment observation vector.
"""

from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import logger
from src.core.constants import obs_query_embedding_dim
from src.schemas.query import QueryData
from src.service.data.query_repository import QueryRepository


class EpisodeManager:
    """Samples queries for episodes and encodes query text to TF-IDF vectors."""

    def __init__(
        self,
        query_repository: QueryRepository,
        embedding_dim: int = obs_query_embedding_dim,
    ):
        self.query_repository = query_repository
        self.embedding_dim = embedding_dim

        # Fit TF-IDF on the training corpus.
        self._vectorizer = TfidfVectorizer(
            max_features=embedding_dim,
            stop_words="english",
            ngram_range=(1, 2),
        )
        corpus = [q.query_text for q in query_repository.get_training_queries()]
        self._vectorizer.fit(corpus)

        # Cache the effective vocabulary width. If the corpus is small enough
        # that TF-IDF produces fewer features than embedding_dim, we pad the
        # output to keep observation shape constant.
        self._fitted_dim = len(self._vectorizer.get_feature_names_out())

        logger.info(
            f"EpisodeManager fitted TF-IDF on {len(corpus)} queries "
            f"(features={self._fitted_dim}, target_dim={embedding_dim})"
        )

        self._episode_count = 0

    # ── Sampling ─────────────────────────────────────────────────────────

    def sample_query(self, seed: Optional[int] = None) -> QueryData:
        """Return one query for a new episode. Seeded calls are reproducible."""
        query = self.query_repository.sample_random_query(seed=seed)
        self._episode_count += 1
        return query

    # ── Encoding ─────────────────────────────────────────────────────────

    def encode_query(self, query_text: str) -> np.ndarray:
        """
        Encode query text as a fixed-width TF-IDF vector of shape
        (embedding_dim,), padded with zeros if TF-IDF fitted fewer features.
        """
        dense = self._vectorizer.transform([query_text]).toarray()[0].astype(
            np.float32
        )
        if self._fitted_dim < self.embedding_dim:
            pad = np.zeros(self.embedding_dim - self._fitted_dim, dtype=np.float32)
            dense = np.concatenate([dense, pad])
        return dense

    def get_episode_count(self) -> int:
        return self._episode_count
