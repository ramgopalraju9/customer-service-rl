"""
EpisodeManager — query sampling + embedding encoding for the RL environment.

Wraps QueryRepository with an OpenAI text-embedding-3-small encoder (primary) or
TF-IDF fallback. Produces a fixed-width dense embedding (obs_query_embedding_dim)
used as the leading block of the environment observation vector.
"""

from typing import Optional

import numpy as np

from src import logger
from src.core.constants import (
    openai_api_key,
    openai_base_url,
    openai_embedding_model,
    obs_query_embedding_dim,
)
from src.schemas.query import QueryData
from src.service.data.query_repository import QueryRepository


class OpenAIEmbeddingEncoder:
    """Dense semantic embeddings via OpenAI text-embedding-3-small.

    Always calls the OpenAI API for every encode request (no caching).

    The ``dimensions`` parameter lets us project down to ``output_dim``
    (default 256) so the SAC observation vector shape stays unchanged.
    """

    def __init__(
        self,
        api_key: str,
        model: str = openai_embedding_model,
        output_dim: int = obs_query_embedding_dim,
        base_url: Optional[str] = openai_base_url,
    ):
        from openai import OpenAI

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)
        self._model = model
        self._output_dim = output_dim

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text, returning (output_dim,) float32 vector."""
        response = self._client.embeddings.create(
            model=self._model,
            input=text,
            dimensions=self._output_dim,
        )
        return np.array(response.data[0].embedding, dtype=np.float32)

    def encode_batch(self, texts: list) -> list:
        """Encode multiple texts in batched API calls. Returns list of (output_dim,) vectors."""
        results = []
        chunk_size = 100
        for i in range(0, len(texts), chunk_size):
            chunk = texts[i:i + chunk_size]
            response = self._client.embeddings.create(
                model=self._model,
                input=chunk,
                dimensions=self._output_dim,
            )
            for emb in response.data:
                results.append(np.array(emb.embedding, dtype=np.float32))
        return results


class TfidfFallbackEncoder:
    """TF-IDF fallback for offline / no-API-key scenarios."""

    def __init__(self, corpus: list, embedding_dim: int = obs_query_embedding_dim):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._embedding_dim = embedding_dim
        self._vectorizer = TfidfVectorizer(
            max_features=embedding_dim,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._vectorizer.fit(corpus)
        self._fitted_dim = len(self._vectorizer.get_feature_names_out())

    def encode(self, text: str) -> np.ndarray:
        dense = self._vectorizer.transform([text]).toarray()[0].astype(np.float32)
        if self._fitted_dim < self._embedding_dim:
            pad = np.zeros(self._embedding_dim - self._fitted_dim, dtype=np.float32)
            dense = np.concatenate([dense, pad])
        return dense


class EpisodeManager:
    """Samples queries for episodes and encodes query text to dense vectors."""

    def __init__(
        self,
        query_repository: QueryRepository,
        embedding_dim: int = obs_query_embedding_dim,
        embedding_mode: str = "openai",
    ):
        self.query_repository = query_repository
        self.embedding_dim = embedding_dim
        self._episode_count = 0

        corpus = [q.query_text for q in query_repository.get_training_queries()]

        if embedding_mode == "openai" and openai_api_key:
            try:
                self._encoder = OpenAIEmbeddingEncoder(
                    api_key=openai_api_key,
                    output_dim=embedding_dim,
                )
                self._mode = "openai"
                logger.info(
                    f"EpisodeManager using OpenAI embeddings "
                    f"(model={openai_embedding_model}, dim={embedding_dim})"
                )
            except Exception as e:
                logger.warning(f"OpenAI embeddings failed ({e}), falling back to TF-IDF")
                self._encoder = TfidfFallbackEncoder(corpus, embedding_dim)
                self._mode = "tfidf"
        else:
            self._encoder = TfidfFallbackEncoder(corpus, embedding_dim)
            self._mode = "tfidf"
            logger.info(
                f"EpisodeManager using TF-IDF fallback (dim={embedding_dim})"
            )

    # -- Sampling --

    def sample_query(self, seed: Optional[int] = None) -> QueryData:
        """Return one query for a new episode. Seeded calls are reproducible."""
        query = self.query_repository.sample_random_query(seed=seed)
        self._episode_count += 1
        return query

    # -- Encoding --

    def encode_query(self, query_text: str) -> np.ndarray:
        """Encode query text as a fixed-width vector of shape (embedding_dim,)."""
        return self._encoder.encode(query_text)

    def get_episode_count(self) -> int:
        return self._episode_count

    @property
    def mode(self) -> str:
        """Return the active embedding mode ('openai' or 'tfidf')."""
        return self._mode
