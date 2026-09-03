"""Data models and schemas for Match Results and Explainable Score Breakdowns.

Stage: Stage 4 - Matching & Explainable Scoring Models
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RequirementMatchResult:
    """Detailed matching result for a single JD requirement line item."""
    requirement_text: str
    is_required: bool = True # True = Required / Must-Have, False = Preferred / Nice-to-Have
    matched: bool = False
    similarity_score: float = 0.0
    best_matching_chunk: Optional[str] = None
    matching_section: Optional[str] = None
    confidence_tier: str = "low" # "high" (>=0.75), "medium" (0.55-0.75), "low" (<0.55)


@dataclass
class HardConstraintResult:
    """Evaluation of non-negotiable hard constraints (Pass / Fail)."""
    passed_all: bool = True
    experience_passed: bool = True
    experience_actual_years: float = 0.0
    experience_required_years: float = 0.0
    education_passed: bool = True
    education_actual: Optional[str] = None
    education_required: Optional[str] = None
    must_have_skills_passed: bool = True
    missing_mandatory_skills: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)


@dataclass
class SubScoreBreakdown:
    """Granular sub-score components contributing to the composite match score."""
    semantic_similarity_score: float = 0.0 # [0.0 - 1.0]
    skills_match_score: float = 0.0        # [0.0 - 1.0]
    experience_match_score: float = 0.0    # [0.0 - 1.0]
    education_match_score: float = 0.0     # [0.0 - 1.0]
    preferred_bonus_score: float = 0.0     # [0.0 - 0.15]
    composite_score: float = 0.0           # [0.0 - 1.0] (or 0.0 if hard constraints failed)


@dataclass
class CandidateMatchReport:
    """Comprehensive explainable screening report for a candidate against a Job Description."""
    candidate_id: str
    filename: Optional[str] = None
    rank: int = 0
    composite_score: float = 0.0
    passed_hard_constraints: bool = True
    hard_constraints: HardConstraintResult = field(default_factory=HardConstraintResult)
    sub_scores: SubScoreBreakdown = field(default_factory=SubScoreBreakdown)
    matched_requirements: List[RequirementMatchResult] = field(default_factory=list)
    missing_requirements: List[RequirementMatchResult] = field(default_factory=list)
    extracted_skills: List[str] = field(default_factory=list)
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    explanation_summary: str = ""
