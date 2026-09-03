"""Information Retrieval Evaluation Metrics Module.

Implements standard ranking and retrieval metrics:
- Precision@K
- Recall@K
- Normalized Discounted Cumulative Gain (NDCG@K)
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (MAP)

Stage: Stage 5 - Evaluation Metrics
"""

from __future__ import annotations

from typing import List, Union
import numpy as np


def precision_at_k(
    predicted_rankings: List[str],
    ground_truth_relevance: dict[str, int],
    k: int = 5,
    relevance_threshold: int = 1
) -> float:
    """Compute Precision at rank K (P@K).

    Stage: Stage 5 - Precision@K Metric
    """
    if not predicted_rankings or k <= 0:
        return 0.0

    top_k = predicted_rankings[:k]
    relevant_count = sum(
        1 for item in top_k 
        if ground_truth_relevance.get(item, 0) >= relevance_threshold
    )
    
    return relevant_count / min(k, len(predicted_rankings))


def recall_at_k(
    predicted_rankings: List[str],
    ground_truth_relevance: dict[str, int],
    k: int = 5,
    relevance_threshold: int = 1
) -> float:
    """Compute Recall at rank K (R@K)."""
    if not predicted_rankings or k <= 0:
        return 0.0

    # Count total relevant items in ground truth
    total_relevant = sum(
        1 for score in ground_truth_relevance.values() 
        if score >= relevance_threshold
    )
    
    if total_relevant == 0:
        return 1.0  # If nothing is relevant, recall is perfect

    top_k = predicted_rankings[:k]
    relevant_in_top_k = sum(
        1 for item in top_k 
        if ground_truth_relevance.get(item, 0) >= relevance_threshold
    )
    
    return relevant_in_top_k / total_relevant


def dcg_at_k(relevance_scores: List[float], k: int = 5) -> float:
    """Compute Discounted Cumulative Gain (DCG) at rank K."""
    if not relevance_scores or k <= 0:
        return 0.0
        
    scores = np.array(relevance_scores[:k])
    
    # Standard DCG formulation: sum((2^rel - 1) / log2(i + 1))
    # where i is 1-based rank position
    discounts = np.log2(np.arange(2, min(k, len(scores)) + 2))
    gains = (2 ** scores) - 1
    
    return float(np.sum(gains / discounts))


def ndcg_at_k(
    predicted_rankings: List[str],
    ground_truth_relevance: dict[str, int],
    k: int = 5
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K (NDCG@K).

    Stage: Stage 5 - NDCG@K Metric
    """
    if not predicted_rankings or not ground_truth_relevance or k <= 0:
        return 0.0

    # 1. Calculate DCG
    actual_relevance = [ground_truth_relevance.get(item, 0) for item in predicted_rankings[:k]]
    dcg = dcg_at_k(actual_relevance, k)
    
    # 2. Calculate IDCG
    ideal_relevance = sorted(ground_truth_relevance.values(), reverse=True)
    idcg = dcg_at_k(ideal_relevance, k)
    
    if idcg == 0.0:
        return 0.0
        
    return dcg / idcg


def mean_reciprocal_rank(
    predicted_rankings: List[str],
    ground_truth_relevance: dict[str, int],
    relevance_threshold: int = 1
) -> float:
    """Compute Reciprocal Rank (1/rank of the first relevant candidate)."""
    if not predicted_rankings:
        return 0.0
        
    for i, item in enumerate(predicted_rankings):
        if ground_truth_relevance.get(item, 0) >= relevance_threshold:
            return 1.0 / (i + 1)
            
    return 0.0
