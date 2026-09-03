"""FastAPI Application Main Entrypoint.

Exposes RESTful endpoints for matching resumes against job descriptions,
querying configuration, checking system health, and serving the frontend UI.

Stage: Stage 6 - FastAPI Application & Endpoints
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.dependencies import get_config, get_matcher_pipeline
from api.schemas import (
    CandidateMatchResponse,
    HardConstraintSchema,
    HealthResponse,
    MatchJobResponse,
    RequirementMatchSchema,
    SubScoreBreakdownSchema,
)
from config.config_loader import MasterConfig
from matching.matcher_pipeline import MatcherPipeline

app = FastAPI(
    title="Automated Resume Screening & JD Matcher API",
    description="Explainable semantic resume screening with granular per-requirement scoring",
    version="0.1.0"
)

# Enable CORS for local development & cross-origin frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files directory for frontend UI
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    config: MasterConfig = Depends(get_config),
    pipeline: MatcherPipeline = Depends(get_matcher_pipeline)
) -> HealthResponse:
    """Return health and readiness status of the API and underlying ML models."""
    return HealthResponse(
        status="ok",
        version=config.app.version,
        model_loaded=pipeline.embedder._model is not None,
        cache_enabled=config.embeddings.cache_embeddings
    )


@app.get("/api/config", tags=["Configuration"])
async def get_system_config(config: MasterConfig = Depends(get_config)) -> dict:
    """Return currently active configuration and scoring weights."""
    return config.model_dump()


@app.post("/match", response_model=MatchJobResponse, tags=["Screening"])
async def match_resumes_endpoint(
    jd_text: Optional[str] = Form(None, description="Raw text of the Job Description"),
    jd_file: Optional[UploadFile] = File(None, description="Optional uploaded JD file (.txt, .pdf, .docx)"),
    resumes: List[UploadFile] = File(..., description="One or more candidate resume files (.pdf, .docx, .txt)"),
    pipeline: MatcherPipeline = Depends(get_matcher_pipeline),
    config: MasterConfig = Depends(get_config)
) -> MatchJobResponse:
    """Match one or more candidate resumes against a Job Description.

    Stage: Stage 6 - Batch Resume Matching Endpoint

    Accepts:
    - `jd_text` or `jd_file`: Job Description content
    - `resumes`: Single or multiple resume file uploads

    Returns:
    - Structured per-candidate score breakdowns, ranked by composite score,
      with explainable matched/missing requirements and sub-scores.

    TODO [Stage 6 - API Match Handler]:
        1. Resolve JD text from either jd_text string or jd_file content.
           If neither is provided, raise HTTPException(400, "JD text or JD file must be supplied").
        2. Read and parse each uploaded resume file into in-memory bytes/text.
        3. Check embedding cache for pre-vectorized candidate resumes to accelerate matching.
        4. Pass payload to pipeline.match_resumes(jd_text, resume_payloads).
        5. Convert internal CandidateMatchReport objects into CandidateMatchResponse Pydantic models.
        6. Return MatchJobResponse with full ranked candidate list.
    """
    # -------------------------------------------------------------------------
    # STUB / BOILERPLATE IMPLEMENTATION
    # -------------------------------------------------------------------------
    # 1. Validate JD source
    effective_jd_text = jd_text or ""
    if jd_file and not effective_jd_text:
        content = await jd_file.read()
        effective_jd_text = content.decode("utf-8", errors="ignore")

    if not effective_jd_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide either 'jd_text' or upload a 'jd_file'."
        )

    # 2. Prepare resume list
    resume_payloads = []
    for r_file in resumes:
        file_bytes = await r_file.read()
        resume_payloads.append({
            "id": Path(r_file.filename).stem,
            "filename": r_file.filename,
            "content": file_bytes
        })

    # 3. Call pipeline match stub
    reports = pipeline.match_resumes(jd_text=effective_jd_text, resumes=resume_payloads)

    # 4. Map to Pydantic responses
    response_items = []
    for rep in reports:
        response_items.append(
            CandidateMatchResponse(
                candidate_id=rep.candidate_id,
                filename=rep.filename,
                rank=rep.rank,
                composite_score=rep.composite_score,
                passed_hard_constraints=rep.passed_hard_constraints,
                hard_constraints=HardConstraintSchema(
                    passed_all=rep.hard_constraints.passed_all,
                    experience_passed=rep.hard_constraints.experience_passed,
                    experience_actual_years=rep.hard_constraints.experience_actual_years,
                    experience_required_years=rep.hard_constraints.experience_required_years,
                    education_passed=rep.hard_constraints.education_passed,
                    education_actual=rep.hard_constraints.education_actual,
                    education_required=rep.hard_constraints.education_required,
                    must_have_skills_passed=rep.hard_constraints.must_have_skills_passed,
                    missing_mandatory_skills=rep.hard_constraints.missing_mandatory_skills,
                    rejection_reasons=rep.hard_constraints.rejection_reasons,
                ),
                sub_scores=SubScoreBreakdownSchema(
                    semantic_similarity_score=rep.sub_scores.semantic_similarity_score,
                    skills_match_score=rep.sub_scores.skills_match_score,
                    experience_match_score=rep.sub_scores.experience_match_score,
                    education_match_score=rep.sub_scores.education_match_score,
                    preferred_bonus_score=rep.sub_scores.preferred_bonus_score,
                    composite_score=rep.sub_scores.composite_score,
                ),
                matched_requirements=[],
                missing_requirements=[],
                extracted_skills=rep.extracted_skills,
                matched_skills=rep.matched_skills,
                missing_skills=rep.missing_skills,
                explanation_summary=rep.explanation_summary,
            )
        )

    return MatchJobResponse(
        job_title="Target Position",
        total_candidates_evaluated=len(response_items),
        candidates_passed_hard_constraints=len([r for r in response_items if r.passed_hard_constraints]),
        results=response_items
    )


# Serve UI Static Assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
