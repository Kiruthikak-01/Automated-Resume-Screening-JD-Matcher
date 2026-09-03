"""Job Title and Seniority Extraction Module.

Extracts job titles, professional roles, and maps seniority levels (Junior, Mid, Senior, Lead, Principal).

Stage: Stage 2 - Structured Entity Extraction (Job Titles)
"""

from __future__ import annotations

import re
from typing import List, Optional

SENIORITY_LEVELS = ["intern", "junior", "associate", "mid", "senior", "lead", "staff", "principal", "manager", "director"]

# Seniority rank mapping for inference
_SENIORITY_RANK = {
    "intern": 0, "junior": 1, "associate": 2, "mid": 3,
    "senior": 4, "lead": 5, "staff": 6, "principal": 7,
    "manager": 8, "director": 9, "vp": 10, "cto": 11, "ceo": 11,
}

# Common role keywords that indicate a job title
_ROLE_KEYWORDS = [
    "Engineer", "Developer", "Programmer", "Architect",
    "Scientist", "Researcher", "Analyst", "Consultant",
    "Designer", "Manager", "Director", "Lead",
    "Specialist", "Coordinator", "Administrator",
    "Intern", "Fellow", "Associate", "Officer",
    "Strategist", "Evangelist", "Advocate",
]

# Build a comprehensive title extraction pattern
_TITLE_PATTERN = re.compile(
    r"(?:^|\n)\s*"
    r"(?:(?:Chief|Vice\s+President|VP|Head|"
    r"Principal|Staff|Senior|Lead|Junior|Associate|"
    r"Mid[\s-]?(?:Level|Senior)?|Entry[\s-]?Level|Founding)\s+)?"
    r"(?:(?:Software|Hardware|Machine\s+Learning|ML|AI|Data|Full[\s-]?Stack|"
    r"Front[\s-]?End|Back[\s-]?End|DevOps|Cloud|Platform|Site\s+Reliability|SRE|"
    r"NLP|Computer\s+Vision|Deep\s+Learning|Research|Product|Project|Program|"
    r"Solutions|Systems|Infrastructure|Security|QA|Test|Mobile|iOS|Android|"
    r"Web|UI|UX|UI/UX|Database|Network|Business|Technical|IT)\s+)*"
    r"(?:" + "|".join(re.escape(r) for r in _ROLE_KEYWORDS) + r")"
    r"(?:\s+(?:I{1,3}|[IVX]+|[123]))?"  # Level suffixes: I, II, III
    r"(?:\s*[-/&]\s*"
    r"(?:(?:Software|Data|ML|AI|NLP|Full[\s-]?Stack)\s+)?"
    r"(?:" + "|".join(re.escape(r) for r in _ROLE_KEYWORDS) + r"))?",
    re.IGNORECASE | re.MULTILINE
)


class JobTitleExtractor:
    """Extracts job titles and infers candidate seniority levels."""

    def extract_job_titles(self, text: str) -> List[str]:
        """Extract explicit job titles listed in resume experience or summary sections.

        Stage: Stage 2 - Job Title Extraction

        Args:
            text: Input resume text.

        Returns:
            List of distinct extracted job titles (e.g. ['Senior NLP Engineer', 'Data Scientist']).
        """
        if not text or not text.strip():
            return []

        matches = _TITLE_PATTERN.findall(text)
        if not matches:
            # Fallback: find any line containing role keywords
            titles = []
            for line in text.split("\n"):
                stripped = line.strip()
                if not stripped or len(stripped) > 80:
                    continue
                for keyword in _ROLE_KEYWORDS:
                    if re.search(r"\b" + re.escape(keyword) + r"\b", stripped, re.IGNORECASE):
                        # Clean and validate
                        cleaned = stripped.rstrip(":,-–—").strip()
                        if len(cleaned) < 60 and not cleaned.startswith(("-", "•", "*")):
                            titles.append(cleaned)
                        break
            return list(dict.fromkeys(titles))  # Deduplicate while preserving order

        # Clean up matches
        titles = []
        seen_lower: set = set()
        for match in matches:
            cleaned = match.strip().rstrip(":,-–—").strip()
            if cleaned and cleaned.lower() not in seen_lower and len(cleaned) >= 5:
                titles.append(cleaned)
                seen_lower.add(cleaned.lower())

        return titles

    def infer_seniority(self, job_titles: List[str], years_experience: float) -> str:
        """Infer aggregate seniority level based on titles held and years of experience.

        Returns:
            String representing seniority (e.g. 'Senior', 'Mid-Level', 'Junior').
        """
        max_rank = -1
        max_seniority = None

        # Check titles for seniority keywords
        for title in job_titles:
            title_lower = title.lower()
            for seniority, rank in _SENIORITY_RANK.items():
                if seniority in title_lower:
                    if rank > max_rank:
                        max_rank = rank
                        max_seniority = seniority.capitalize()

        if max_seniority:
            return max_seniority

        # Fallback: infer from years of experience
        if years_experience >= 10:
            return "Principal"
        elif years_experience >= 7:
            return "Senior"
        elif years_experience >= 4:
            return "Mid"
        elif years_experience >= 1:
            return "Junior"
        else:
            return "Intern"
