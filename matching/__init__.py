"""Matching and Scoring Package.

Contains similarity computation, max-pooling, hard constraints, composite scorer, and pipeline orchestrator.
"""

from .hard_constraints import HardConstraintChecker
from .matcher_pipeline import MatcherPipeline
from .models import (
    CandidateMatchReport,
    HardConstraintResult,
    RequirementMatchResult,
    SubScoreBreakdown,
)
from .pooling import compute_semantic_aggregate_score, max_pool_requirements
from .scorer import CompositeScorer
from .similarity import compute_cosine_similarity_matrix

__all__ = [
    "compute_cosine_similarity_matrix",
    "max_pool_requirements",
    "compute_semantic_aggregate_score",
    "HardConstraintChecker",
    "CompositeScorer",
    "MatcherPipeline",
    "RequirementMatchResult",
    "HardConstraintResult",
    "SubScoreBreakdown",
    "CandidateMatchReport",
]
