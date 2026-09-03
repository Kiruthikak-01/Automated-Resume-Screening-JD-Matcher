"""Cross-Encoder Re-Ranking Module.

Provides an optional fine-grained cross-encoder re-ranking step for top candidate matches.
Unlike bi-encoders which encode texts separately, cross-encoders process (JD requirement, resume chunk)
pairs jointly with full cross-attention for higher semantic precision.

Stage: Stage 3 - Cross-Encoder Re-ranking
"""

from __future__ import annotations

from typing import List, Tuple, Union
import numpy as np


class CrossEncoderReranker:
    """Cross-encoder wrapper for joint scoring and re-ranking of text pairs."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ) -> None:
        """Initialize the cross-encoder re-ranker.

        Args:
            model_name: Hugging Face cross-encoder model identifier.
            device: Device target ('cpu', 'cuda', 'mps').
            batch_size: Batch size for joint inference.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        """Lazy load CrossEncoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name, device=self.device)
            except ImportError:
                raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
        return self._model

    def predict_pair_scores(
        self,
        pairs: List[Tuple[str, str]],
        show_progress_bar: bool = False
    ) -> np.ndarray:
        """Score a list of (query, document) pairs using joint cross-attention.

        Stage: Stage 3 - Cross-Encoder Pair Scoring

        Args:
            pairs: List of tuples [(jd_req_text, resume_chunk_text), ...].
            show_progress_bar: Whether to display a progress bar.

        Returns:
            1D numpy array of float relevance scores for each pair.
        """
        if not pairs:
            return np.zeros(0, dtype=np.float32)

        model = self._get_model()
        scores = model.predict(
            sentences=pairs,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar
        )
        
        # Apply sigmoid if model outputs raw logits (many cross-encoders do)
        # Using a simple heuristic based on typical score ranges
        if scores.min() < 0 or scores.max() > 1.0:
            # Numerically stable sigmoid
            scores = np.where(scores >= 0, 
                            1 / (1 + np.exp(-scores)), 
                            np.exp(scores) / (1 + np.exp(scores)))
            
        return scores

    def rerank_top_k(
        self,
        query: str,
        candidates: List[str],
        top_k: int = 5
    ) -> List[Tuple[int, float, str]]:
        """Re-rank candidate text snippets against a single query requirement.

        Args:
            query: JD requirement sentence.
            candidates: List of candidate resume chunk texts.
            top_k: Number of highest scoring candidates to return.

        Returns:
            List of tuples: [(original_idx, score, candidate_text), ...] sorted by score descending.
        """
        if not candidates:
            return []

        pairs = [(query, cand) for cand in candidates]
        scores = self.predict_pair_scores(pairs)
        
        # Combine index, score, and text
        results = [(i, float(scores[i]), candidates[i]) for i in range(len(candidates))]
        
        # Sort by score descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
