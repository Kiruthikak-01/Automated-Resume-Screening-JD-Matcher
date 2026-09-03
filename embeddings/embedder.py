"""Sentence-Transformers Bi-Encoder Embedding Module.

Wraps Hugging Face sentence-transformers for encoding resume chunks and JD requirements into dense vectors.

Stage: Stage 3 - Embedding Generation
"""

from __future__ import annotations

from typing import List, Optional, Union
import numpy as np


class SentenceEmbedder:
    """Wrapper around SentenceTransformer models for dense semantic vector encoding."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True
    ) -> None:
        """Initialize the sentence embedder.

        Args:
            model_name: Hugging Face or sentence-transformers model identifier.
            device: Device target ('cpu', 'cuda', 'mps').
            batch_size: Batch size for encoding chunks.
            normalize_embeddings: Whether to L2-normalize vectors for cosine similarity dot product.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None

    def _get_model(self):
        """Lazy load SentenceTransformer model on first invocation."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except ImportError:
                raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
        return self._model

    def encode(
        self,
        texts: Union[str, List[str]],
        show_progress_bar: bool = False
    ) -> np.ndarray:
        """Encode a single text or list of text strings into dense vector representations.

        Stage: Stage 3 - Text Chunk Encoding

        Args:
            texts: Single text string or list of text chunk strings.
            show_progress_bar: Whether to display a tqdm progress bar during encoding.

        Returns:
            2D numpy array of shape (N, embedding_dim), where N is len(texts).
        """
        if not texts:
            return np.zeros((0, self.compute_embedding_dim()), dtype=np.float32)

        text_list = [texts] if isinstance(texts, str) else texts
        
        # Handle empty strings in the list
        clean_texts = [t if t.strip() else "empty" for t in text_list]

        model = self._get_model()
        embeddings = model.encode(
            sentences=clean_texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True
        )
        
        # In case the model returns a tensor, ensure it's a numpy array
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
            
        # Ensure 2D array if single text was passed
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
            
        return embeddings

    def compute_embedding_dim(self) -> int:
        """Get the dimensionality of the vector embeddings produced by the model."""
        return 384 if "MiniLM" in self.model_name else 768
