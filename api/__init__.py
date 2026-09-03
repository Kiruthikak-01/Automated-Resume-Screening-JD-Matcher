"""API Package for Automated Resume Screening & JD Matcher."""

from .dependencies import get_config, get_matcher_pipeline
from .main import app
from .schemas import (
    CandidateMatchResponse,
    HardConstraintSchema,
    HealthResponse,
    MatchJobResponse,
    RequirementMatchSchema,
    SubScoreBreakdownSchema,
)

__all__ = [
    "app",
    "get_config",
    "get_matcher_pipeline",
    "MatchJobResponse",
    "CandidateMatchResponse",
    "RequirementMatchSchema",
    "HardConstraintSchema",
    "SubScoreBreakdownSchema",
    "HealthResponse",
]
