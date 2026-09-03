"""Evaluation and Benchmarking Package.

Contains IR metrics (Precision@K, NDCG@K, MRR), evaluation runner, and ablation scripts.
"""

from .ablation import AblationExperimentRunner
from .eval_runner import EvaluationRunner
from .metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "mean_reciprocal_rank",
    "EvaluationRunner",
    "AblationExperimentRunner",
]
