"""Resume Section Segmentation Module.

Segments flat resume text into semantic sections (Experience, Education, Skills, Projects, Summary/Profile, Certifications).

Stage: Stage 1 - Resume Section Segmentation
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ResumeSections:
    """Container holding segmented sections of a resume."""
    raw_text: str = ""
    summary: str = ""
    skills: str = ""
    experience: str = ""
    education: str = ""
    projects: str = ""
    certifications: str = ""
    other: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, str]:
        """Convert section container to dictionary."""
        base = {
            "summary": self.summary,
            "skills": self.skills,
            "experience": self.experience,
            "education": self.education,
            "projects": self.projects,
            "certifications": self.certifications,
        }
        base.update(self.other)
        return base


# Section header patterns mapped to ResumeSections field names
_SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("experience", re.compile(
        r"(?:work\s+experience|professional\s+experience|employment\s+history|"
        r"career\s+history|experience|work\s+history)",
        re.IGNORECASE
    )),
    ("education", re.compile(
        r"(?:education|academic\s+background|qualifications|degrees|"
        r"academic\s+qualifications)",
        re.IGNORECASE
    )),
    ("skills", re.compile(
        r"(?:technical\s+skills|core\s+competencies|skills\s*(?:&|and)?\s*tools?|"
        r"technologies|skills|competencies|technical\s+proficiency|tech\s+stack)",
        re.IGNORECASE
    )),
    ("projects", re.compile(
        r"(?:key\s+projects|academic\s+projects|personal\s+projects|"
        r"open\s+source\s+work|projects|side\s+projects)",
        re.IGNORECASE
    )),
    ("summary", re.compile(
        r"(?:executive\s+summary|about\s+me|professional\s+summary|"
        r"profile|summary|objective|career\s+objective|personal\s+statement)",
        re.IGNORECASE
    )),
    ("certifications", re.compile(
        r"(?:certifications?|licenses?|accreditations?|"
        r"professional\s+certifications?|certificates?)",
        re.IGNORECASE
    )),
]

# Pattern to detect a section header line
# Matches lines that are: ALL CAPS, end with colon, preceded by blank line,
# or look like standalone short headings
_HEADER_LINE_RE = re.compile(
    r"^\s*(?:[A-Z][A-Z\s&/,]+$|.{3,50}:\s*$|[-=]{3,}\s*$)",
    re.MULTILINE
)


def _find_section_boundaries(raw_text: str) -> List[Tuple[str, int, int]]:
    """Detect section header positions and their corresponding field names.

    Returns a list of (field_name, start_of_content, end_of_content) tuples
    sorted by position in text.
    """
    lines = raw_text.split("\n")
    boundaries: List[Tuple[str, int]] = []  # (field_name, line_index)

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or len(stripped) > 60:
            continue

        # Remove trailing colons, dashes, underscores for matching
        clean_header = re.sub(r"[:\-_=]+$", "", stripped).strip()
        if not clean_header or len(clean_header) < 3:
            continue

        # Check against known section patterns
        for field_name, pattern in _SECTION_PATTERNS:
            if pattern.fullmatch(clean_header):
                boundaries.append((field_name, i))
                break
        else:
            # Check if it looks like an ALL-CAPS header
            if (clean_header.isupper() and
                    len(clean_header.split()) <= 5 and
                    len(clean_header) >= 4):
                # Try to match against patterns with the uppercase text
                for field_name, pattern in _SECTION_PATTERNS:
                    if pattern.search(clean_header):
                        boundaries.append((field_name, i))
                        break
                else:
                    # Unknown section header
                    section_key = clean_header.lower().replace(" ", "_")
                    boundaries.append((f"other:{section_key}", i))

    if not boundaries:
        return []

    # Convert line indices to (field_name, content_start_line, content_end_line)
    results = []
    for idx, (field_name, line_idx) in enumerate(boundaries):
        content_start = line_idx + 1
        content_end = boundaries[idx + 1][1] if idx + 1 < len(boundaries) else len(lines)
        results.append((field_name, content_start, content_end))

    return results


def segment_resume_sections(raw_text: str) -> ResumeSections:
    """Segment raw resume text into logical sections based on structural headings and regex heuristics.

    Stage: Stage 1 - Resume Section Segmentation

    Args:
        raw_text: Full raw text extracted from a resume.

    Returns:
        ResumeSections dataclass containing mapped section texts.
    """
    if not raw_text or not raw_text.strip():
        return ResumeSections(raw_text=raw_text)

    sections = ResumeSections(raw_text=raw_text)
    lines = raw_text.split("\n")
    boundaries = _find_section_boundaries(raw_text)

    if not boundaries:
        # No sections detected — put everything in summary
        sections.summary = raw_text.strip()
        return sections

    # Text before the first detected section header becomes the summary (if no explicit summary section)
    first_section_line = boundaries[0][1] - 1  # line before content start = the header line
    if first_section_line > 0:
        preamble = "\n".join(lines[:first_section_line]).strip()
        if preamble and boundaries[0][0] != "summary":
            sections.summary = preamble

    # Assign section content
    for field_name, start_line, end_line in boundaries:
        content = "\n".join(lines[start_line:end_line]).strip()
        if not content:
            continue

        if field_name.startswith("other:"):
            key = field_name.split(":", 1)[1]
            sections.other[key] = content
        elif hasattr(sections, field_name):
            # If multiple sections match the same field, concatenate
            existing = getattr(sections, field_name)
            if existing:
                setattr(sections, field_name, existing + "\n\n" + content)
            else:
                setattr(sections, field_name, content)

    return sections
