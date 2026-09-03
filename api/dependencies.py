"""FastAPI Dependency Injection and Singleton Resource Providers.

Stage: Stage 6 - FastAPI Dependencies
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional
from config.config_loader import MasterConfig, load_config
from matching.matcher_pipeline import MatcherPipeline


@lru_cache()
def get_config() -> MasterConfig:
    """Retrieve cached singleton application configuration."""
    return load_config()


_pipeline_instance: Optional[MatcherPipeline] = None


def get_matcher_pipeline() -> MatcherPipeline:
    """Retrieve singleton MatcherPipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        cfg = get_config()
        _pipeline_instance = MatcherPipeline(config=cfg)
    return _pipeline_instance
