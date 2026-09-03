"""Skills Extraction Module.

Performs taxonomy/dictionary-based matching against a configurable skills list/taxonomy.
Supports exact keyword matching, alias normalization, and optional fuzzy matching.

Stage: Stage 2 - Structured Entity Extraction (Skills)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Union
from .models import ExtractedSkill


# Common acronym/alias mappings
_SKILL_ALIASES: Dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "sklearn": "scikit-learn",
    "sk-learn": "scikit-learn",
    "sci-kit learn": "scikit-learn",
    "hf": "hugging face",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "node": "node.js",
    "express": "express.js",
    "react.js": "react",
    "vue": "vue.js",
    "next": "next.js",
    "gcp": "gcp",
    "ci/cd": "ci/cd",
    "llm": "llms",
    "large language models": "llms",
    "large language model": "llms",
    "dl": "deep learning",
    "ml": "machine learning",
    "nlp": "nlp",
    "cv": "computer vision",
    "rl": "reinforcement learning",
    "rest": "rest apis",
    "restful": "rest apis",
}


class SkillsExtractor:
    """Extracts technical and soft skills from resume and job description text.

    Uses a configurable JSON taxonomy of skills, categorized by domain.
    """

    def __init__(
        self,
        taxonomy_path: Optional[Union[str, Path]] = None,
        case_sensitive: bool = False,
        enable_fuzzy: bool = False,
        fuzzy_threshold: int = 85
    ) -> None:
        """Initialize the skills extractor with a taxonomy.

        Args:
            taxonomy_path: Path to skills taxonomy JSON file.
            case_sensitive: Whether to match skills strictly with casing.
            enable_fuzzy: Whether to enable approximate string matching.
            fuzzy_threshold: Levenshtein distance similarity threshold (0-100).
        """
        self.taxonomy_path = Path(taxonomy_path) if taxonomy_path else None
        self.case_sensitive = case_sensitive
        self.enable_fuzzy = enable_fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self.taxonomy: Dict[str, List[str]] = {}
        self.skill_to_category: Dict[str, str] = {}
        self._all_skills_lower: Set[str] = set()
        self._multi_word_skills: List[str] = []
        self._load_taxonomy()

    def _load_taxonomy(self) -> None:
        """Load skills taxonomy from disk and build lookup dictionary."""
        if self.taxonomy_path and self.taxonomy_path.exists():
            with open(self.taxonomy_path, "r", encoding="utf-8") as f:
                self.taxonomy = json.load(f)
                for cat, skills in self.taxonomy.items():
                    for skill in skills:
                        normalized = skill if self.case_sensitive else skill.lower()
                        self.skill_to_category[normalized] = cat
                        self._all_skills_lower.add(normalized)
                        if " " in normalized or "/" in normalized or "." in normalized:
                            self._multi_word_skills.append(normalized)

        # Sort multi-word skills by length descending for greedy matching
        self._multi_word_skills.sort(key=len, reverse=True)

    def extract_skills(self, text: str) -> List[ExtractedSkill]:
        """Extract all known skills found within the given text string.

        Stage: Stage 2 - Skills Extraction

        Args:
            text: Input resume or JD text (e.g., from 'Skills' or 'Experience' sections).

        Returns:
            List of ExtractedSkill objects with category, frequency, and match source.
        """
        if not text or not text.strip():
            return []

        text_to_search = text if self.case_sensitive else text.lower()
        found_skills: Dict[str, int] = {}  # normalized_name -> frequency
        match_sources: Dict[str, str] = {}  # normalized_name -> match_source

        # 1. Multi-word skill matching (greedy, longest first)
        for skill in self._multi_word_skills:
            # Use word boundary matching
            pattern = re.compile(
                r"(?<![a-zA-Z])" + re.escape(skill) + r"(?![a-zA-Z])",
                re.IGNORECASE if not self.case_sensitive else 0
            )
            matches = pattern.findall(text_to_search)
            if matches:
                found_skills[skill] = found_skills.get(skill, 0) + len(matches)
                match_sources[skill] = "exact"

        # 2. Single-word and acronym matching via word tokenization
        # Extract word-level tokens including hyphenated words
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#./-]*", text_to_search)

        for token in tokens:
            normalized = token if self.case_sensitive else token.lower()

            # Check alias mapping first
            if normalized in _SKILL_ALIASES:
                canonical = _SKILL_ALIASES[normalized]
                if canonical in self._all_skills_lower:
                    found_skills[canonical] = found_skills.get(canonical, 0) + 1
                    match_sources[canonical] = "alias"
                    continue

            # Direct match
            if normalized in self._all_skills_lower:
                found_skills[normalized] = found_skills.get(normalized, 0) + 1
                if normalized not in match_sources:
                    match_sources[normalized] = "exact"

        # 3. Optional fuzzy matching for unmatched n-grams
        if self.enable_fuzzy:
            try:
                from rapidfuzz import fuzz
                # Generate 2-grams and 3-grams from tokens for fuzzy matching
                for i in range(len(tokens)):
                    for n in range(2, 5):
                        if i + n > len(tokens):
                            break
                        ngram = " ".join(tokens[i:i + n])
                        if ngram in found_skills:
                            continue
                        for skill in self._all_skills_lower:
                            if skill in found_skills:
                                continue
                            score = fuzz.ratio(ngram, skill)
                            if score >= self.fuzzy_threshold:
                                found_skills[skill] = 1
                                match_sources[skill] = "fuzzy"
            except ImportError:
                pass  # rapidfuzz not installed, skip fuzzy matching

        # 4. Build ExtractedSkill objects
        results: List[ExtractedSkill] = []
        for skill_name, freq in found_skills.items():
            category = self.skill_to_category.get(skill_name, "general")
            source = match_sources.get(skill_name, "exact")
            # Find original-cased name from taxonomy
            original_name = skill_name
            for cat, skills in self.taxonomy.items():
                for s in skills:
                    if s.lower() == skill_name:
                        original_name = s
                        break
            results.append(ExtractedSkill(
                name=original_name,
                category=category,
                frequency=freq,
                match_source=source,
                confidence=1.0 if source in ("exact", "alias") else 0.85,
            ))

        return results

    def get_skill_overlap(
        self,
        resume_skills: List[ExtractedSkill],
        jd_skills: List[ExtractedSkill]
    ) -> Dict[str, Union[List[str], float]]:
        """Calculate skill overlap statistics between a resume and JD.

        Returns:
            Dictionary with 'matched_skills', 'missing_skills', and 'coverage_ratio'.
        """
        resume_set = {s.name.lower() for s in resume_skills}
        jd_set = {s.name.lower() for s in jd_skills}

        if not jd_set:
            return {
                "matched_skills": list(resume_set),
                "missing_skills": [],
                "coverage_ratio": 1.0
            }

        matched = resume_set & jd_set
        missing = jd_set - resume_set
        coverage = len(matched) / len(jd_set) if jd_set else 0.0

        # Restore original casing from JD skills
        jd_name_map = {s.name.lower(): s.name for s in jd_skills}
        resume_name_map = {s.name.lower(): s.name for s in resume_skills}

        return {
            "matched_skills": [resume_name_map.get(s, jd_name_map.get(s, s)) for s in matched],
            "missing_skills": [jd_name_map.get(s, s) for s in missing],
            "coverage_ratio": round(coverage, 4),
        }
