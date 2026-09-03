"""Chunk-to-Chunk Similarity Computation Module.

Computes dense cosine similarity matrix between resume text chunks and JD requirement chunks.

Stage: Stage 4 - Similarity Matrix Computation
"""

from __future__ import annotations

from typing import List, Union
import numpy as np


def compute_cosine_similarity_matrix(
    jd_embeddings: np.ndarray,
    resume_embeddings: np.ndarray
) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between JD embeddings and resume chunk embeddings.

    Stage: Stage 4 - Cosine Similarity Matrix

    Args:
        jd_embeddings: 2D numpy array of shape (M, embedding_dim), where M is number of JD requirements.
        resume_embeddings: 2D numpy array of shape (N, embedding_dim), where N is number of resume chunks.

    Returns:
        2D numpy array S of shape (M, N), where S[i, j] is the cosine similarity
        between JD requirement i and resume chunk j, bounded in [-1.0, 1.0] (or [0.0, 1.0] for normalized embeddings).
    """
    # Handle empty inputs
    M = jd_embeddings.shape[0] if len(jd_embeddings.shape) > 0 else 0
    N = resume_embeddings.shape[0] if len(resume_embeddings.shape) > 0 else 0
    if M == 0 or N == 0:
        return np.zeros((M, N), dtype=np.float32)

    # Validate shapes
    if jd_embeddings.shape[1] != resume_embeddings.shape[1]:
        raise ValueError(f"Embedding dimension mismatch: JD({jd_embeddings.shape[1]}) vs Resume({resume_embeddings.shape[1]})")

    # Ensure L2 normalization
    # Small epsilon to avoid division by zero
    eps = 1e-8
    jd_norms = np.linalg.norm(jd_embeddings, axis=1, keepdims=True)
    jd_normed = jd_embeddings / np.maximum(jd_norms, eps)
    
    res_norms = np.linalg.norm(resume_embeddings, axis=1, keepdims=True)
    res_normed = resume_embeddings / np.maximum(res_norms, eps)

    # Compute cosine similarity via dot product
    similarity_matrix = np.dot(jd_normed, res_normed.T)
    
    # Clip to valid cosine range due to floating point inaccuracies
    return np.clip(similarity_matrix, -1.0, 1.0)
