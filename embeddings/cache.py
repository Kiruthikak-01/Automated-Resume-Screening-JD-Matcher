"""Embedding Caching Module.

Provides disk and in-memory caching for precomputed text and resume chunk embeddings.
Prevents expensive redundant model inference when matching a single JD against many resumes
or comparing a resume pool against multiple candidate job descriptions.

Stage: Stage 3 - Embedding Caching Layer
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np


class EmbeddingCache:
    """Hash-based cache for precomputed chunk and document vector embeddings."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = "./data/.embedding_cache",
        enabled: bool = True
    ) -> None:
        """Initialize the embedding cache.

        Args:
            cache_dir: Directory path on disk where pickled vectors are stored.
            enabled: Boolean flag to enable or bypass caching.
        """
        self.enabled = enabled
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._memory_cache: Dict[str, np.ndarray] = {}

        if self.enabled and self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_hash(text: str, model_name: str) -> str:
        """Generate a deterministic SHA256 hex digest for a text chunk and model name."""
        content = f"{model_name}:{text}".encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    def get(self, text: str, model_name: str) -> Optional[np.ndarray]:
        """Retrieve precomputed embedding for a text chunk if it exists in cache.

        Stage: Stage 3 - Cache Lookup

        Args:
            text: Text chunk string.
            model_name: Model identifier used for vectorization.

        Returns:
            np.ndarray vector if found, else None.
        """
        if not self.enabled:
            return None

        key = self.compute_hash(text, model_name)

        # 1. Check memory cache
        if key in self._memory_cache:
            return self._memory_cache[key]

        # 2. Check disk cache
        if self.cache_dir:
            file_path = self.cache_dir / f"{key}.npy"
            if file_path.exists():
                try:
                    vector = np.load(str(file_path))
                    # Populate memory cache
                    self._memory_cache[key] = vector
                    return vector
                except Exception:
                    # Handle corrupted file
                    pass
                    
        return None

    def set(self, text: str, model_name: str, vector: np.ndarray) -> None:
        """Store an embedding vector in memory and on disk.

        Stage: Stage 3 - Cache Storage

        Args:
            text: Text chunk string.
            model_name: Model identifier.
            vector: Numpy embedding array to persist.
        """
        if not self.enabled:
            return

        key = self.compute_hash(text, model_name)

        # 1. Store in memory
        self._memory_cache[key] = vector

        # 2. Store on disk
        if self.cache_dir:
            file_path = self.cache_dir / f"{key}.npy"
            try:
                np.save(str(file_path), vector)
            except Exception:
                pass

    def clear(self) -> None:
        """Clear all cached embeddings from memory and disk."""
        self._memory_cache.clear()
        if self.cache_dir and self.cache_dir.exists():
            for f in self.cache_dir.glob("*.npy"):
                try:
                    f.unlink()
                except OSError:
                    pass
