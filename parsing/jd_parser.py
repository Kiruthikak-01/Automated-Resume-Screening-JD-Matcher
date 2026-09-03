"""Job Description (JD) Parsing Module.

Parses unstructured job description text, extracts role titles, requirements, responsibilities,
and splits requirements into 'Required' (must-have) vs 'Preferred' (nice-to-have) qualifications.

Stage: Stage 1 - Job Description Parsing & Qualification Splitting
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class JobDescription:
    """Structured representation of a parsed Job Description."""
    raw_text: str = ""
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    summary: str = ""
    required_qualifications: List[str] = field(default_factory=list)
    preferred_qualifications: List[str] = field(default_factory=list)
    responsibilities: List[str] = field(default_factory=list)
    all_requirements: List[str] = field(default_factory=list)


# Section header patterns (case-insensitive)
_REQUIRED_HEADERS = [
    r"required\s+qualifications?",
    r"minimum\s+(?:requirements?|qualifications?)",
    r"must[\s-]+have",
    r"what\s+you\s+(?:bring|need)",
    r"requirements?",
    r"basic\s+qualifications?",
    r"key\s+qualifications?",
]

_PREFERRED_HEADERS = [
    r"preferred\s+qualifications?",
    r"nice\s+to\s+have",
    r"bonus\s+(?:points?|qualifications?)",
    r"desired\s+(?:skills?|qualifications?)",
    r"additional\s+qualifications?",
    r"plus",
]

_RESPONSIBILITY_HEADERS = [
    r"responsibilities",
    r"what\s+you(?:'ll|\s+will)\s+do",
    r"key\s+duties",
    r"role\s+description",
    r"job\s+duties",
    r"about\s+the\s+role",
]


def _build_header_pattern(patterns: List[str]) -> re.Pattern:
    """Build a compiled regex that matches any of the given header patterns on a line."""
    combined = "|".join(patterns)
    return re.compile(
        rf"^\s*(?:{combined})\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE
    )


_RE_REQUIRED = _build_header_pattern(_REQUIRED_HEADERS)
_RE_PREFERRED = _build_header_pattern(_PREFERRED_HEADERS)
_RE_RESPONSIBILITIES = _build_header_pattern(_RESPONSIBILITY_HEADERS)
_RE_ANY_SECTION = re.compile(
    r"^\s*(?:" +
    "|".join(_REQUIRED_HEADERS + _PREFERRED_HEADERS + _RESPONSIBILITY_HEADERS) +
    r")\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE
)


def _extract_bullets(text: str) -> List[str]:
    """Extract bullet-point items from a text block."""
    # Split on common bullet markers or numbered lists
    lines = re.split(r"\n", text)
    items = []
    for line in lines:
        # Remove leading bullet markers
        cleaned = re.sub(r"^\s*[-•●■▪▸►◦‣⁃*]\s*", "", line)
        cleaned = re.sub(r"^\s*\d+[.)]\s*", "", cleaned)
        cleaned = cleaned.strip()
        if cleaned and len(cleaned) > 10:  # Filter noise/short fragments
            items.append(cleaned)
    return items


def _extract_metadata(jd_text: str) -> dict:
    """Extract job title, company, and location from the top of the JD text."""
    metadata = {"title": None, "company": None, "location": None}

    lines = jd_text.strip().split("\n")[:10]  # Check first 10 lines

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue

        # Job Title pattern
        title_match = re.match(
            r"(?:job\s+title|position|role)\s*:\s*(.+)",
            line_stripped, re.IGNORECASE
        )
        if title_match:
            metadata["title"] = title_match.group(1).strip()
            continue

        # Company pattern
        company_match = re.match(
            r"(?:company|organization|employer)\s*:\s*(.+)",
            line_stripped, re.IGNORECASE
        )
        if company_match:
            metadata["company"] = company_match.group(1).strip()
            continue

        # Location pattern
        location_match = re.match(
            r"(?:location|based\s+in)\s*:\s*(.+)",
            line_stripped, re.IGNORECASE
        )
        if location_match:
            metadata["location"] = location_match.group(1).strip()
            continue

    return metadata


def parse_job_description(jd_text: str) -> JobDescription:
    """Parse raw Job Description text into structured sections and individual qualification line items.

    Stage: Stage 1 - Job Description Parsing

    Args:
        jd_text: Raw job description text.

    Returns:
        JobDescription dataclass containing parsed sections and bullet-level requirements.
    """
    if not jd_text or not jd_text.strip():
        return JobDescription(raw_text=jd_text)

    metadata = _extract_metadata(jd_text)

    # Find all section boundaries
    section_matches = list(_RE_ANY_SECTION.finditer(jd_text))

    required_quals: List[str] = []
    preferred_quals: List[str] = []
    responsibilities: List[str] = []
    summary_text = ""

    if not section_matches:
        # No explicit headers found — use heuristic splitting
        req, pref = split_qualifications(jd_text)
        required_quals = req
        preferred_quals = pref
        summary_text = jd_text[:500] if len(jd_text) > 500 else jd_text
    else:
        # Extract summary as text before the first section header
        first_header_start = section_matches[0].start()
        if first_header_start > 0:
            summary_text = jd_text[:first_header_start].strip()

        # Process each section
        for i, match in enumerate(section_matches):
            header_text = match.group().strip()
            section_start = match.end()
            section_end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(jd_text)
            section_body = jd_text[section_start:section_end].strip()
            bullets = _extract_bullets(section_body)

            if _RE_REQUIRED.match(header_text):
                required_quals.extend(bullets)
            elif _RE_PREFERRED.match(header_text):
                preferred_quals.extend(bullets)
            elif _RE_RESPONSIBILITIES.match(header_text):
                responsibilities.extend(bullets)

    all_requirements = required_quals + preferred_quals

    return JobDescription(
        raw_text=jd_text,
        title=metadata["title"],
        company=metadata["company"],
        location=metadata["location"],
        summary=summary_text,
        required_qualifications=required_quals,
        preferred_qualifications=preferred_quals,
        responsibilities=responsibilities,
        all_requirements=all_requirements,
    )


def split_qualifications(jd_text: str) -> Tuple[List[str], List[str]]:
    """Separate qualification statements in JD text into Required vs Preferred lists.

    Stage: Stage 1 - Qualification Splitting

    Args:
        jd_text: Raw JD text or qualifications section text.

    Returns:
        Tuple of (required_qualifications_list, preferred_qualifications_list).
    """
    if not jd_text or not jd_text.strip():
        return ([], [])

    # Try header-based splitting first
    req_match = _RE_REQUIRED.search(jd_text)
    pref_match = _RE_PREFERRED.search(jd_text)

    if req_match or pref_match:
        required = []
        preferred = []

        if req_match and pref_match:
            # Both headers found
            if req_match.start() < pref_match.start():
                req_body = jd_text[req_match.end():pref_match.start()]
                pref_body = jd_text[pref_match.end():]
            else:
                pref_body = jd_text[pref_match.end():req_match.start()]
                req_body = jd_text[req_match.end():]
            required = _extract_bullets(req_body)
            preferred = _extract_bullets(pref_body)
        elif req_match:
            req_body = jd_text[req_match.end():]
            required = _extract_bullets(req_body)
        elif pref_match:
            pref_body = jd_text[pref_match.end():]
            preferred = _extract_bullets(pref_body)

        return (required, preferred)

    # Fallback: keyword heuristics per bullet
    bullets = _extract_bullets(jd_text)
    required = []
    preferred = []

    preferred_keywords = re.compile(
        r"\b(?:prefer(?:red|ably)?|nice\s+to\s+have|bonus|plus|familiarity\s+with|ideally|desired)\b",
        re.IGNORECASE
    )
    required_keywords = re.compile(
        r"\b(?:must\s+have|required|at\s+least|minimum|mandatory|essential)\b",
        re.IGNORECASE
    )

    for bullet in bullets:
        if preferred_keywords.search(bullet):
            preferred.append(bullet)
        elif required_keywords.search(bullet):
            required.append(bullet)
        else:
            # Default: treat as required
            required.append(bullet)

    return (required, preferred)
