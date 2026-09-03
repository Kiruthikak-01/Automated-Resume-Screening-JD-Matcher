"""API Pydantic Schemas for Request and Response serialization.

Stage: Stage 6 - FastAPI Schemas
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class RequirementMatchSchema(BaseModel):
    """Schema for individual JD requirement match details."""
    requirement_text: str
    is_required: bool = True
    matched: bool = False
    similarity_score: float = Field(0.0, ge=0.0, le=1.0)
    best_matching_chunk: Optional[str] = None
    matching_section: Optional[str] = None
    confidence_tier: str = "low" # high, medium, low


class HardConstraintSchema(BaseModel):
    """Schema for hard constraint pass/fail evaluation."""
    passed_all: bool = True
    experience_passed: bool = True
    experience_actual_years: float = 0.0
    experience_required_years: float = 0.0
    education_passed: bool = True
    education_actual: Optional[str] = None
    education_required: Optional[str] = None
    must_have_skills_passed: bool = True
    missing_mandatory_skills: List[str] = Field(default_factory=list)
    rejection_reasons: List[str] = Field(default_factory=list)


class SubScoreBreakdownSchema(BaseModel):
    """Schema for granular explainable sub-score breakdown."""
    semantic_similarity_score: float = Field(0.0, ge=0.0, le=1.0)
    skills_match_score: float = Field(0.0, ge=0.0, le=1.0)
    experience_match_score: float = Field(0.0, ge=0.0, le=1.0)
    education_match_score: float = Field(0.0, ge=0.0, le=1.0)
    preferred_bonus_score: float = Field(0.0, ge=0.0, le=0.15)
    composite_score: float = Field(0.0, ge=0.0, le=1.0)


class CandidateMatchResponse(BaseModel):
    """Per-candidate match result schema."""
    candidate_id: str
    filename: Optional[str] = None
    rank: int = 1
    composite_score: float = Field(0.0, ge=0.0, le=1.0)
    passed_hard_constraints: bool = True
    hard_constraints: HardConstraintSchema
    sub_scores: SubScoreBreakdownSchema
    matched_requirements: List[RequirementMatchSchema] = Field(default_factory=list)
    missing_requirements: List[RequirementMatchSchema] = Field(default_factory=list)
    extracted_skills: List[str] = Field(default_factory=list)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    explanation_summary: str = ""


class MatchJobResponse(BaseModel):
    """Complete batch match response schema."""
    job_title: Optional[str] = None
    total_candidates_evaluated: int = 0
    candidates_passed_hard_constraints: int = 0
    results: List[CandidateMatchResponse] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = "ok"
    version: str = "0.1.0"
    model_loaded: bool = False
    cache_enabled: bool = True
