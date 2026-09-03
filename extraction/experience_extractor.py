"""Experience Extraction Module.

Extracts total years of experience, employment dates, company names, and timeline spans.

Stage: Stage 2 - Structured Entity Extraction (Experience)
"""

from __future__ import annotations

import re
from datetime import datetime, date
from typing import List, Optional, Tuple
from .models import WorkExperienceRecord


# Month name to number mapping
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2,
    "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Regex for explicit experience mentions: "5+ years of experience", "3 yrs exp"
_EXPLICIT_YEARS_RE = re.compile(
    r"(\d+\.?\d*)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp|professional)",
    re.IGNORECASE
)

# Date range patterns
# "Jan 2019 - Present", "January 2019 - Dec 2021"
_DATE_RANGE_MONTH_YEAR = re.compile(
    r"(?P<start_month>[A-Za-z]+)\s*\.?\s*(?P<start_year>\d{4})\s*[-–—to]+\s*"
    r"(?:(?P<end_month>[A-Za-z]+)\s*\.?\s*(?P<end_year>\d{4})|(?P<present>present|current|now|ongoing))",
    re.IGNORECASE
)

# "03/2018 - 11/2021", "03-2018 – 11-2021"
_DATE_RANGE_NUMERIC = re.compile(
    r"(?P<start_month>\d{1,2})\s*[/\-]\s*(?P<start_year>\d{4})\s*[-–—to]+\s*"
    r"(?:(?P<end_month>\d{1,2})\s*[/\-]\s*(?P<end_year>\d{4})|(?P<present>present|current|now|ongoing))",
    re.IGNORECASE
)

# "2017 - 2020", "2019 – Present"
_DATE_RANGE_YEAR_ONLY = re.compile(
    r"(?<!\d)(?P<start_year>(?:19|20)\d{2})\s*[-–—to]+\s*"
    r"(?:(?P<end_year>(?:19|20)\d{2})|(?P<present>present|current|now|ongoing))(?!\d)",
    re.IGNORECASE
)


class ExperienceExtractor:
    """Extracts years of experience and work history from resume sections."""

    def __init__(self, default_years: float = 0.0) -> None:
        self.default_years = default_years

    def _parse_date_ranges(self, text: str) -> List[Tuple[date, date]]:
        """Extract all date intervals from text as (start_date, end_date) pairs."""
        intervals: List[Tuple[date, date]] = []
        today = date.today()

        # Pattern 1: Month-Year ranges
        for m in _DATE_RANGE_MONTH_YEAR.finditer(text):
            try:
                start_month_str = m.group("start_month").lower().rstrip(".")
                start_month = _MONTH_MAP.get(start_month_str, 1)
                start_year = int(m.group("start_year"))
                start = date(start_year, start_month, 1)

                if m.group("present"):
                    end = today
                else:
                    end_month_str = m.group("end_month").lower().rstrip(".")
                    end_month = _MONTH_MAP.get(end_month_str, 12)
                    end_year = int(m.group("end_year"))
                    end = date(end_year, end_month, 28)

                if start <= end and start.year >= 1970:
                    intervals.append((start, end))
            except (ValueError, AttributeError):
                continue

        # Pattern 2: Numeric date ranges (MM/YYYY)
        for m in _DATE_RANGE_NUMERIC.finditer(text):
            try:
                start_month = int(m.group("start_month"))
                start_year = int(m.group("start_year"))
                start = date(start_year, min(12, max(1, start_month)), 1)

                if m.group("present"):
                    end = today
                else:
                    end_month = int(m.group("end_month"))
                    end_year = int(m.group("end_year"))
                    end = date(end_year, min(12, max(1, end_month)), 28)

                if start <= end and start.year >= 1970:
                    intervals.append((start, end))
            except (ValueError, AttributeError):
                continue

        # Pattern 3: Year-only ranges
        for m in _DATE_RANGE_YEAR_ONLY.finditer(text):
            try:
                start_year = int(m.group("start_year"))
                start = date(start_year, 1, 1)

                if m.group("present"):
                    end = today
                else:
                    end_year = int(m.group("end_year"))
                    end = date(end_year, 12, 31)

                if start <= end and start.year >= 1970:
                    intervals.append((start, end))
            except (ValueError, AttributeError):
                continue

        return intervals

    def _merge_intervals(self, intervals: List[Tuple[date, date]]) -> List[Tuple[date, date]]:
        """Merge overlapping date intervals to avoid double-counting."""
        if not intervals:
            return []

        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]

        for start, end in sorted_intervals[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end:
                # Overlapping or adjacent — extend
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))

        return merged

    def _intervals_to_years(self, intervals: List[Tuple[date, date]]) -> float:
        """Convert merged date intervals to total years."""
        total_days = sum((end - start).days for start, end in intervals)
        years = total_days / 365.25
        return round(years, 1)

    def extract_years_of_experience(self, text: str) -> float:
        """Extract total cumulative years of experience from resume text.

        Stage: Stage 2 - Years of Experience Extraction

        Args:
            text: Resume experience section or full text.

        Returns:
            Float representing estimated total years of relevant work experience.
        """
        if not text or not text.strip():
            return self.default_years

        # 1. Try explicit mentions first
        explicit_matches = _EXPLICIT_YEARS_RE.findall(text)
        if explicit_matches:
            # Take the maximum explicit mention
            max_explicit = max(float(y) for y in explicit_matches)
            if max_explicit > 0:
                return round(max_explicit, 1)

        # 2. Parse date ranges and compute total duration
        intervals = self._parse_date_ranges(text)
        if intervals:
            merged = self._merge_intervals(intervals)
            total = self._intervals_to_years(merged)
            if total > 0:
                return total

        return self.default_years

    def extract_work_history(self, experience_text: str) -> List[WorkExperienceRecord]:
        """Extract structured work history records (job titles, tenure, company names).

        Stage: Stage 2 - Work History Parsing

        Args:
            experience_text: Raw text of the Experience section.

        Returns:
            List of WorkExperienceRecord dataclasses.
        """
        if not experience_text or not experience_text.strip():
            return []

        records: List[WorkExperienceRecord] = []
        intervals = self._parse_date_ranges(experience_text)

        # Split into job entries by date range boundaries
        # Simple heuristic: split on lines that contain date ranges
        lines = experience_text.split("\n")
        current_title: Optional[str] = None
        current_company: Optional[str] = None
        current_description_lines: List[str] = []
        current_interval_idx = 0

        # Title patterns: lines that look like job titles (short, capitalized, no bullet)
        title_pattern = re.compile(
            r"^(?![-•●*])\s*([A-Z][A-Za-z\s/&,]+(?:Engineer|Developer|Manager|"
            r"Scientist|Analyst|Designer|Architect|Consultant|Lead|Director|"
            r"Intern|Associate|Specialist|Coordinator))\s*$",
            re.IGNORECASE
        )

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            title_match = title_pattern.match(stripped)
            if title_match:
                # Save previous record
                if current_title:
                    interval = intervals[current_interval_idx] if current_interval_idx < len(intervals) else None
                    records.append(WorkExperienceRecord(
                        job_title=current_title,
                        company=current_company,
                        duration_years=round((interval[1] - interval[0]).days / 365.25, 1) if interval else 0.0,
                        start_date=str(interval[0]) if interval else None,
                        end_date=str(interval[1]) if interval else None,
                        description="\n".join(current_description_lines),
                    ))
                    current_interval_idx += 1
                current_title = title_match.group(1).strip()
                current_company = None
                current_description_lines = []
            else:
                current_description_lines.append(stripped)

        # Save last record
        if current_title:
            interval = intervals[current_interval_idx] if current_interval_idx < len(intervals) else None
            records.append(WorkExperienceRecord(
                job_title=current_title,
                company=current_company,
                duration_years=round((interval[1] - interval[0]).days / 365.25, 1) if interval else 0.0,
                start_date=str(interval[0]) if interval else None,
                end_date=str(interval[1]) if interval else None,
                description="\n".join(current_description_lines),
            ))

        return records
