"""
EpisodeManager — query sampling + embedding encoding for the RL environment.

Wraps QueryRepository with an OpenAI text-embedding-3-small encoder (primary) or
TF-IDF fallback. Produces a fixed-width dense embedding (obs_query_embedding_dim)
used as the leading block of the environment observation vector.
"""

import json
import os
from typing import Dict, Optional

import numpy as np

from src import logger
from src.core.constants import (
    openai_api_key,
    openai_base_url,
    openai_embedding_model,
    embedding_cache_file,
    obs_query_embedding_dim,
)
from src.schemas.query import QueryData
from src.service.data.query_repository import QueryRepository


class OpenAIEmbeddingEncoder:
    """Dense semantic embeddings via OpenAI text-embedding-3-small.

    Pre-computes and caches embeddings for the training corpus at init.
    At query time, cache hits are free (dict lookup); cache misses make
    a single API call and store the result for future use.

    The ``dimensions`` parameter lets us project down to ``output_dim``
    (default 256) so the SAC observation vector shape stays unchanged.
    """

    def __init__(
        self,
        api_key: str,
        model: str = openai_embedding_model,
        output_dim: int = obs_query_embedding_dim,
        base_url: Optional[str] = openai_base_url,
        cache_path: str = embedding_cache_file,
    ):
        from openai import OpenAI

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)
        self._model = model
        self._output_dim = output_dim
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_path = cache_path

        self._load_cache()

    def _load_cache(self) -> None:
        """Load cached embeddings from disk if available."""
        if os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, "r") as f:
                    raw = json.load(f)
                for text, vec in raw.items():
                    self._cache[text] = np.array(vec, dtype=np.float32)
                logger.info(f"Loaded {len(self._cache)} cached embeddings from {self._cache_path}")
            except Exception as e:
                logger.warning(f"Failed to load embedding cache: {e}")

    def _save_cache(self) -> None:
        """Persist embedding cache to disk."""
        try:
            os.makedirs(os.path.dirname(self._cache_path) or ".", exist_ok=True)
            raw = {text: vec.tolist() for text, vec in self._cache.items()}
            with open(self._cache_path, "w") as f:
                json.dump(raw, f)
            logger.debug(f"Saved {len(self._cache)} embeddings to {self._cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text, returning (output_dim,) float32 vector."""
        if text in self._cache:
            return self._cache[text]

        response = self._client.embeddings.create(
            model=self._model,
            input=text,
            dimensions=self._output_dim,
        )
        vec = np.array(response.data[0].embedding, dtype=np.float32)
        self._cache[text] = vec
        self._save_cache()
        return vec

    def encode_batch(self, texts: list) -> list:
        """Encode multiple texts in batched API calls. Returns list of (output_dim,) vectors.

        Texts already in cache are skipped from the API call.
        """
        uncached_texts = [t for t in texts if t not in self._cache]
        if uncached_texts:
            # OpenAI supports up to 2048 inputs per call; chunk to be safe.
            chunk_size = 100
            for i in range(0, len(uncached_texts), chunk_size):
                chunk = uncached_texts[i:i + chunk_size]
                response = self._client.embeddings.create(
                    model=self._model,
                    input=chunk,
                    dimensions=self._output_dim,
                )
                for text, emb in zip(chunk, response.data):
                    self._cache[text] = np.array(emb.embedding, dtype=np.float32)
            self._save_cache()

        return [self._cache[t] for t in texts]


class CacheOnlyEmbeddingEncoder:
    """Serve pre-cached OpenAI embeddings without an API key.

    Used in Docker / deployment when OPENAI_API_KEY may not be set but all
    evaluation queries are already cached in data/embeddings_cache.json.
    Falls back to a zero vector for cache misses (should not happen if the
    cache was built correctly during training).
    """

    def __init__(
        self,
        output_dim: int = obs_query_embedding_dim,
        cache_path: str = embedding_cache_file,
    ):
        self._output_dim = output_dim
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_path = cache_path
        self._load_cache()
        if not self._cache:
            raise RuntimeError(
                f"CacheOnlyEmbeddingEncoder: no cached embeddings found at {cache_path}"
            )

    def _load_cache(self) -> None:
        if os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, "r") as f:
                    raw = json.load(f)
                for text, vec in raw.items():
                    self._cache[text] = np.array(vec, dtype=np.float32)
                logger.info(
                    f"CacheOnlyEncoder loaded {len(self._cache)} embeddings from {self._cache_path}"
                )
            except Exception as e:
                logger.warning(f"Failed to load embedding cache: {e}")

    def encode(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        logger.warning(f"CacheOnlyEncoder: cache miss for '{text[:60]}...', returning zero vector")
        return np.zeros(self._output_dim, dtype=np.float32)

    def encode_batch(self, texts: list) -> list:
        return [self.encode(t) for t in texts]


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
                # Pre-cache all training + eval queries
                all_texts = list(corpus)
                eval_queries = query_repository.get_evaluation_queries()
                all_texts.extend(q.query_text for q in eval_queries)
                self._encoder.encode_batch(all_texts)
                self._mode = "openai"
                logger.info(
                    f"EpisodeManager using OpenAI embeddings "
                    f"(model={openai_embedding_model}, dim={embedding_dim}, "
                    f"cached={len(all_texts)} queries)"
                )
            except Exception as e:
                logger.warning(f"OpenAI embeddings failed ({e}), falling back to TF-IDF")
                self._encoder = TfidfFallbackEncoder(corpus, embedding_dim)
                self._mode = "tfidf"
        elif embedding_mode == "openai" and os.path.exists(embedding_cache_file):
            # No API key but cache exists — serve from cache only
            try:
                self._encoder = CacheOnlyEmbeddingEncoder(
                    output_dim=embedding_dim,
                )
                self._mode = "openai"
                logger.info(
                    f"EpisodeManager using cached OpenAI embeddings "
                    f"(no API key, cache-only mode, dim={embedding_dim})"
                )
            except Exception as e:
                logger.warning(f"Cache-only embeddings failed ({e}), falling back to TF-IDF")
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
