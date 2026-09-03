"""Hard Constraint Evaluation Module.

Evaluates non-negotiable hard constraints (minimum experience, minimum degree, mandatory skills)
on a deterministic Pass/Fail basis, strictly separated from semantic scoring.

Stage: Stage 4 - Hard-Constraint Filtering
"""

from __future__ import annotations

from typing import List, Optional
from config.config_loader import HardConstraintsConfig
from extraction.models import CandidateProfile
from extraction.education_extractor import EDUCATION_HIERARCHY
from .models import HardConstraintResult


class HardConstraintChecker:
    """Evaluates candidates against absolute qualification cutoffs."""

    def __init__(self, config: Optional[HardConstraintsConfig] = None) -> None:
        self.config = config or HardConstraintsConfig()

    def evaluate_constraints(
        self,
        candidate_profile: CandidateProfile,
        min_required_years_experience: float = 0.0,
        min_required_education_level: Optional[str] = None,
        mandatory_skills: Optional[List[str]] = None
    ) -> HardConstraintResult:
        """Evaluate all configured hard constraints for a candidate.

        Stage: Stage 4 - Hard-Constraint Filtering

        Args:
            candidate_profile: Extracted candidate profile (experience, education, skills).
            min_required_years_experience: Minimum years of experience stated in JD.
            min_required_education_level: Minimum degree level (e.g. 'Bachelor', 'Master').
            mandatory_skills: List of non-negotiable skills that must be explicitly present.

        Returns:
            HardConstraintResult indicating pass/fail status and detailed reasons.
        """
        result = HardConstraintResult(
            passed_all=True,
            experience_passed=True,
            experience_actual_years=candidate_profile.total_years_experience,
            experience_required_years=min_required_years_experience,
            education_passed=True,
            education_actual=candidate_profile.highest_education_level,
            education_required=min_required_education_level,
            must_have_skills_passed=True,
            missing_mandatory_skills=[],
            rejection_reasons=[]
        )

        # 1. Experience Check
        if self.config.enforce_min_experience and min_required_years_experience > 0:
            effective_experience = candidate_profile.total_years_experience + self.config.experience_tolerance_years
            if effective_experience < min_required_years_experience:
                result.experience_passed = False
                result.rejection_reasons.append(
                    f"Insufficient experience: {candidate_profile.total_years_experience} yrs "
                    f"(required {min_required_years_experience} yrs)"
                )

        # 2. Education Check
        if self.config.enforce_min_education and min_required_education_level:
            req_rank = EDUCATION_HIERARCHY.get(min_required_education_level.lower(), 0)
            cand_level = candidate_profile.highest_education_level or "Unknown"
            cand_rank = EDUCATION_HIERARCHY.get(cand_level.lower(), 0)
            
            if cand_rank < req_rank:
                result.education_passed = False
                result.rejection_reasons.append(
                    f"Insufficient education: {cand_level} "
                    f"(required {min_required_education_level})"
                )

        # 3. Mandatory Skills Check
        if self.config.enforce_must_have_skills and mandatory_skills:
            candidate_skill_names = {s.name.lower() for s in candidate_profile.skills}
            for required_skill in mandatory_skills:
                # Basic subset check (could be expanded to fuzzy)
                req_lower = required_skill.lower()
                if req_lower not in candidate_skill_names:
                    # Try partial matching for safety
                    if not any(req_lower in s for s in candidate_skill_names) and \
                       not any(s in req_lower for s in candidate_skill_names):
                        result.missing_mandatory_skills.append(required_skill)
            
            if result.missing_mandatory_skills:
                result.must_have_skills_passed = False
                result.rejection_reasons.append(
                    f"Missing mandatory skills: {', '.join(result.missing_mandatory_skills)}"
                )

        # 4. Final Aggregation
        result.passed_all = (
            result.experience_passed and 
            result.education_passed and 
            result.must_have_skills_passed
        )

        return result
