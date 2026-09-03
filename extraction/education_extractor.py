"""Education Extraction Module.

Extracts degree levels (Bachelor, Master, PhD, Diploma), field of study / major,
and normalizes educational tiers for requirement comparison.

Stage: Stage 2 - Structured Entity Extraction (Education)
"""

from __future__ import annotations

import re
from typing import List, Optional
from .models import EducationRecord

# Educational hierarchy ranks (higher is more advanced)
EDUCATION_HIERARCHY = {
    "doctorate": 5,
    "phd": 5,
    "master": 4,
    "bachelor": 3,
    "associate": 2,
    "high school": 1,
    "unknown": 0
}

# Degree patterns mapped to canonical level names
_DEGREE_PATTERNS = [
    # PhD / Doctorate
    (re.compile(
        r"\b(?:Ph\.?D\.?|Doctor\s+of\s+Philosophy|Doctorate|"
        r"D\.?Phil\.?|Doctor(?:al|ate)\s+(?:degree|program)?)\b",
        re.IGNORECASE
    ), "Doctorate"),
    # Master's
    (re.compile(
        r"\b(?:M\.?S\.?c?\.?|M\.?A\.?|M\.?Eng\.?|M\.?Tech\.?|MBA|"
        r"Master(?:'?s)?\s+(?:of\s+)?(?:Science|Arts|Engineering|Business|Technology|"
        r"Computer\s+Science|Data\s+Science)?|"
        r"Masters?\s+(?:degree|program)?)\b",
        re.IGNORECASE
    ), "Master"),
    # Bachelor's
    (re.compile(
        r"\b(?:B\.?S\.?c?\.?|B\.?A\.?|B\.?Eng\.?|B\.?Tech\.?|B\.?E\.?|"
        r"Bachelor(?:'?s)?\s+(?:of\s+)?(?:Science|Arts|Engineering|Technology|"
        r"Computer\s+Science|Business)?|"
        r"Bachelors?\s+(?:degree|program)?|"
        r"Undergraduate\s+degree)\b",
        re.IGNORECASE
    ), "Bachelor"),
    # Associate
    (re.compile(
        r"\b(?:A\.?S\.?|A\.?A\.?|Associate(?:'?s)?\s+(?:of\s+)?(?:Science|Arts)?|"
        r"Associate\s+degree)\b",
        re.IGNORECASE
    ), "Associate"),
    # High School / GED
    (re.compile(
        r"\b(?:High\s+School|GED|Secondary\s+(?:School|Education)|"
        r"Diploma|H\.?S\.?\s+Diploma)\b",
        re.IGNORECASE
    ), "High School"),
]

# Field of study extraction pattern
_FIELD_OF_STUDY_RE = re.compile(
    r"(?:in|of|major(?:ing)?\s+in|concentration\s+in|specializ(?:ation|ing)\s+in)\s+"
    r"([A-Z][A-Za-z\s,&/]+?)(?:\.|,|\n|$|\s+(?:from|at|with|and))",
    re.IGNORECASE
)


class EducationExtractor:
    """Extracts education levels and degrees from resume education sections."""

    def extract_education(self, text: str) -> List[EducationRecord]:
        """Extract degree qualifications and major fields of study from education text.

        Stage: Stage 2 - Education Degree Extraction

        Args:
            text: Resume education section or full text.

        Returns:
            List of EducationRecord dataclasses.
        """
        if not text or not text.strip():
            return []

        records: List[EducationRecord] = []
        found_degrees: set = set()

        for pattern, degree_level in _DEGREE_PATTERNS:
            for match in pattern.finditer(text):
                # Avoid duplicate degree entries
                match_key = f"{degree_level}_{match.start()}"
                if match_key in found_degrees:
                    continue

                # Check if we already have this degree level (approximate dedup)
                already_found = any(r.degree_level == degree_level for r in records)
                if already_found:
                    # Only add if the raw text is significantly different
                    pass

                found_degrees.add(match_key)

                # Try to extract field of study near the match
                # Search within 200 chars after the degree mention
                context = text[match.start():min(len(text), match.end() + 200)]
                field_match = _FIELD_OF_STUDY_RE.search(context)
                field_of_study = None
                if field_match:
                    field_of_study = field_match.group(1).strip().rstrip(",.")

                # Extract raw text for context (the line containing the match)
                line_start = text.rfind("\n", 0, match.start()) + 1
                line_end = text.find("\n", match.end())
                if line_end == -1:
                    line_end = len(text)
                raw_line = text[line_start:line_end].strip()

                records.append(EducationRecord(
                    degree_level=degree_level,
                    field_of_study=field_of_study,
                    institution=None,  # Deliberately omitted for bias mitigation
                    raw_text=raw_line,
                ))

        return records

    def get_highest_education_level(self, education_records: List[EducationRecord]) -> str:
        """Determine the highest educational attainment among extracted degrees.

        Returns:
            String representing the highest degree level (e.g. 'Master', 'Bachelor').
        """
        if not education_records:
            return "Unknown"

        highest_rank = 0
        highest_level = "Unknown"

        for record in education_records:
            rank = EDUCATION_HIERARCHY.get(record.degree_level.lower(), 0)
            if rank > highest_rank:
                highest_rank = rank
                highest_level = record.degree_level

        return highest_level

    def compare_education_levels(self, candidate_level: str, required_level: str) -> bool:
        """Check if candidate's education level satisfies or exceeds the minimum required level.

        Returns:
            True if candidate_level >= required_level in hierarchy, False otherwise.
        """
        c_rank = EDUCATION_HIERARCHY.get(candidate_level.lower(), 0)
        r_rank = EDUCATION_HIERARCHY.get(required_level.lower(), 0)
        return c_rank >= r_rank
