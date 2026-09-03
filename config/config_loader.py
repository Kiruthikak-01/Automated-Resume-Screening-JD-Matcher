"""Configuration management and Pydantic schema validation.

Loads YAML configuration files into strongly-typed Pydantic settings models.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Literal, Optional
import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    name: str = "Automated Resume Screening & JD Matcher"
    version: str = "0.1.0"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000


class EmbeddingsConfig(BaseModel):
    bi_encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_cross_encoder_rerank: bool = False
    device: str = "cpu"
    batch_size: int = 32
    normalize_embeddings: bool = True
    cache_embeddings: bool = True
    cache_dir: str = "./data/.embedding_cache"


class ChunkingConfig(BaseModel):
    strategy: Literal["section_sentence", "sliding_window", "paragraph"] = "section_sentence"
    chunk_size_tokens: int = 128
    chunk_overlap_tokens: int = 32
    min_chunk_len_chars: int = 20


class ParsingConfig(BaseModel):
    pdf_engine: Literal["pymupdf", "pdfplumber"] = "pymupdf"
    clean_whitespace: bool = True
    remove_bullet_characters: bool = True
    max_file_size_mb: int = 15


class ExtractionConfig(BaseModel):
    skills_taxonomy_path: str = "./data/skills_taxonomy.json"
    case_sensitive_skills: bool = False
    enable_fuzzy_skill_matching: bool = True
    fuzzy_threshold: int = 85
    min_experience_years_default: float = 0.0


class ScoringWeights(BaseModel):
    semantic_similarity: float = 0.50
    skills_match: float = 0.25
    experience_match: float = 0.15
    education_match: float = 0.10


class HardConstraintsConfig(BaseModel):
    enforce_min_experience: bool = True
    enforce_min_education: bool = False
    enforce_must_have_skills: bool = False
    experience_tolerance_years: float = 0.5


class ScoringConfig(BaseModel):
    weights: ScoringWeights = Field(default_factory=ScoringWeights)
    preferred_qualification_bonus: float = 0.05
    requirement_match_threshold: float = 0.55
    hard_constraints: HardConstraintsConfig = Field(default_factory=HardConstraintsConfig)


class EvaluationConfig(BaseModel):
    k_values: List[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    relevance_score_threshold: float = 0.70
    labeled_dataset_path: str = "./eval/sample_eval_dataset.csv"


class MasterConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    parsing: ParsingConfig = Field(default_factory=ParsingConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


def load_config(config_path: Optional[str] = None) -> MasterConfig:
    """Load configuration from a YAML file or fall back to default path.

    Args:
        config_path: Optional path to custom YAML config. If not specified,
                     checks 'CONFIG_PATH' env var or default path.

    Returns:
        MasterConfig instance with validated settings.
    """
    default_path = Path(__file__).resolve().parent.parent / "configs" / "default_config.yaml"
    target_path = Path(config_path or os.getenv("CONFIG_PATH", str(default_path)))

    if target_path.exists():
        with open(target_path, "r", encoding="utf-8") as f:
            raw_dict = yaml.safe_load(f) or {}
            return MasterConfig(**raw_dict)
    
    # Return default initialized config if file does not exist
    return MasterConfig()
