"""Data models for Structured Entity Extraction.

Defines schemas for skills, experience, education, and candidate profiles.

Stage: Stage 2 - Structured Entity Extraction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ExtractedSkill:
    """Represents an extracted skill with source and confidence."""
    name: str
    category: str = "general"
    frequency: int = 1
    match_source: str = "exact" # "exact", "alias", "fuzzy", "taxonomy"
    confidence: float = 1.0


@dataclass
class EducationRecord:
    """Represents a degree or educational qualification."""
    degree_level: str # e.g. "Bachelor", "Master", "Doctorate", "Associate", "High School"
    field_of_study: Optional[str] = None # e.g. "Computer Science", "Electrical Engineering"
    institution: Optional[str] = None # Optional; note bias considerations
    raw_text: str = ""


@dataclass
class WorkExperienceRecord:
    """Represents an employment or project tenure."""
    job_title: Optional[str] = None
    company: Optional[str] = None
    duration_years: float = 0.0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    description: str = ""


@dataclass
class CandidateProfile:
    """Aggregated structured entity profile of a candidate extracted from a resume.

    Note: Demographic info (name, address, age, gender, graduation years) is deliberately
    omitted to adhere to fairness and bias mitigation principles.
    """
    candidate_id: str
    skills: List[ExtractedSkill] = field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)
    total_years_experience: float = 0.0
    work_history: List[WorkExperienceRecord] = field(default_factory=list)
    education: List[EducationRecord] = field(default_factory=list)
    highest_education_level: Optional[str] = None
    job_titles: List[str] = field(default_factory=list)
    raw_sections: Optional[Dict[str, str]] = None
