"""Composite Score Aggregator Module.

Combines hard constraints, skills match, experience match, and semantic similarity
into an explainable, structured score breakdown rather than a single opaque similarity number.

Stage: Stage 4 - Composite Score Aggregation
"""

from __future__ import annotations

from typing import List, Optional
from config.config_loader import ScoringConfig
from extraction.education_extractor import EDUCATION_HIERARCHY
from .models import (
    HardConstraintResult,
    RequirementMatchResult,
    SubScoreBreakdown,
)


class CompositeScorer:
    """Aggregates sub-scores and weights into an explainable composite match breakdown."""

    def __init__(self, config: Optional[ScoringConfig] = None) -> None:
        self.config = config or ScoringConfig()

    def compute_sub_scores(
        self,
        semantic_score: float,
        skills_coverage_ratio: float,
        candidate_years_exp: float,
        required_years_exp: float,
        candidate_education_level: Optional[str],
        required_education_level: Optional[str],
        preferred_matched_count: int,
        total_preferred_count: int
    ) -> SubScoreBreakdown:
        """Compute individual normalized sub-score components [0.0 - 1.0].

        Stage: Stage 4 - Sub-Score Computation

        Args:
            semantic_score: Average semantic similarity score from max-pooled required chunks.
            skills_coverage_ratio: Ratio of matched JD skills found in resume (0.0 - 1.0).
            candidate_years_exp: Total years of experience candidate possesses.
            required_years_exp: Target years of experience required by JD.
            candidate_education_level: Highest degree held by candidate.
            required_education_level: Minimum degree requested by JD.
            preferred_matched_count: Number of preferred / nice-to-have requirements met.
            total_preferred_count: Total preferred requirements in JD.

        Returns:
            SubScoreBreakdown with each normalized component and preliminary composite score.
        """
        # 1. Semantic Score [0, 1]
        sem_score = max(0.0, min(1.0, semantic_score))
        
        # 2. Skills Score [0, 1]
        skills_score = max(0.0, min(1.0, skills_coverage_ratio))
        
        # 3. Experience Score [0, 1]
        if required_years_exp <= 0:
            exp_score = 1.0
        else:
            exp_score = min(1.0, candidate_years_exp / required_years_exp)
            
        # 4. Education Score [0, 1]
        edu_score = 1.0
        if required_education_level:
            req_rank = EDUCATION_HIERARCHY.get(required_education_level.lower(), 0)
            cand_level = candidate_education_level or "Unknown"
            cand_rank = EDUCATION_HIERARCHY.get(cand_level.lower(), 0)
            
            if cand_rank >= req_rank:
                edu_score = 1.0
            elif req_rank > 0:
                # Proportional score if they have some degree but lower than required
                edu_score = max(0.0, cand_rank / req_rank)
                
        # 5. Preferred Bonus
        bonus = 0.0
        if total_preferred_count > 0:
            bonus_ratio = preferred_matched_count / total_preferred_count
            bonus = bonus_ratio * self.config.preferred_qualification_bonus
            
        # 6. Composite Weighted Sum
        w = self.config.weights
        composite = (
            (w.semantic_similarity * sem_score) +
            (w.skills_match * skills_score) +
            (w.experience_match * exp_score) +
            (w.education_match * edu_score) +
            bonus
        )
        
        # Clamp composite to [0, 1]
        composite = max(0.0, min(1.0, composite))
        
        return SubScoreBreakdown(
            semantic_similarity_score=sem_score,
            skills_match_score=skills_score,
            experience_match_score=exp_score,
            education_match_score=edu_score,
            preferred_bonus_score=bonus,
            composite_score=composite
        )

    def finalize_composite_score(
        self,
        sub_scores: SubScoreBreakdown,
        hard_constraints: HardConstraintResult
    ) -> float:
        """Calculate final score, setting composite score to 0.0 if candidate fails non-negotiable hard constraints.

        Stage: Stage 4 - Score Finalization
        """
        if not hard_constraints.passed_all:
            return 0.0
        return sub_scores.composite_score

    def generate_explanation_summary(
        self,
        sub_scores: SubScoreBreakdown,
        hard_constraints: HardConstraintResult,
        matched_reqs: List[RequirementMatchResult],
        missing_reqs: List[RequirementMatchResult]
    ) -> str:
        """Generate human-readable explainable summary justifying candidate's match score."""
        if not hard_constraints.passed_all:
            reasons = ", ".join(hard_constraints.rejection_reasons)
            return f"Candidate did not meet hard constraints: {reasons}."
            
        total_reqs = len(matched_reqs) + len(missing_reqs)
        
        summary = (
            f"Candidate achieved an overall match score of {sub_scores.composite_score:.1%}. "
            f"Semantic fit: {sub_scores.semantic_similarity_score:.1%}, "
            f"Skills fit: {sub_scores.skills_match_score:.1%}. "
            f"Matched {len(matched_reqs)} out of {total_reqs} core requirements."
        )
        
        if missing_reqs:
            top_missing = missing_reqs[0].requirement_text
            # Truncate if too long
            if len(top_missing) > 60:
                top_missing = top_missing[:57] + "..."
            summary += f" Key gap: {top_missing}"
            
        return summary
