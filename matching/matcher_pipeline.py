"""End-to-End Matcher Pipeline Orchestrator.

Integrates parsing, structured entity extraction, vector embeddings, max-pooling matching,
hard-constraint filtering, and composite scoring into a unified ranking workflow.

Stage: Stage 4 - Pipeline Orchestration
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, List, Optional, Union
import numpy as np

from config.config_loader import MasterConfig, load_config
from embeddings.cache import EmbeddingCache
from embeddings.cross_encoder import CrossEncoderReranker
from embeddings.embedder import SentenceEmbedder
from extraction.education_extractor import EducationExtractor
from extraction.experience_extractor import ExperienceExtractor
from extraction.job_title_extractor import JobTitleExtractor
from extraction.models import CandidateProfile
from extraction.skills_extractor import SkillsExtractor
from parsing.chunker import TextChunk, chunk_text
from parsing.docx_parser import extract_text_from_docx
from parsing.jd_parser import JobDescription, parse_job_description
from parsing.pdf_parser import extract_text_from_pdf
from parsing.segmentation import segment_resume_sections
from .hard_constraints import HardConstraintChecker
from .models import (
    CandidateMatchReport,
    HardConstraintResult,
    RequirementMatchResult,
    SubScoreBreakdown,
)
from .pooling import compute_semantic_aggregate_score, max_pool_requirements
from .scorer import CompositeScorer
from .similarity import compute_cosine_similarity_matrix


class MatcherPipeline:
    """Complete modular pipeline for matching job descriptions against multiple resumes."""

    def __init__(self, config: Optional[MasterConfig] = None) -> None:
        self.config = config or load_config()

        # Initialize sub-components
        self.skills_extractor = SkillsExtractor(
            taxonomy_path=self.config.extraction.skills_taxonomy_path,
            case_sensitive=self.config.extraction.case_sensitive_skills,
            enable_fuzzy=self.config.extraction.enable_fuzzy_skill_matching,
            fuzzy_threshold=self.config.extraction.fuzzy_threshold,
        )
        self.experience_extractor = ExperienceExtractor(
            default_years=self.config.extraction.min_experience_years_default
        )
        self.education_extractor = EducationExtractor()
        self.job_title_extractor = JobTitleExtractor()

        self.embedder = SentenceEmbedder(
            model_name=self.config.embeddings.bi_encoder_model,
            device=self.config.embeddings.device,
            batch_size=self.config.embeddings.batch_size,
            normalize_embeddings=self.config.embeddings.normalize_embeddings,
        )

        self.cross_encoder = CrossEncoderReranker(
            model_name=self.config.embeddings.cross_encoder_model,
            device=self.config.embeddings.device,
        ) if self.config.embeddings.use_cross_encoder_rerank else None

        self.cache = EmbeddingCache(
            cache_dir=self.config.embeddings.cache_dir,
            enabled=self.config.embeddings.cache_embeddings,
        )

        self.hard_constraint_checker = HardConstraintChecker(
            config=self.config.scoring.hard_constraints
        )
        self.scorer = CompositeScorer(config=self.config.scoring)

    def parse_resume_document(
        self,
        file_source: Union[str, Path, bytes, BinaryIO],
        filename: str
    ) -> str:
        """Extract raw text from PDF or DOCX file."""
        lower_name = filename.lower()
        if lower_name.endswith(".pdf"):
            return extract_text_from_pdf(
                file_source,
                engine=self.config.parsing.pdf_engine,
                clean_whitespace=self.config.parsing.clean_whitespace
            )
        elif lower_name.endswith((".docx", ".doc")):
            return extract_text_from_docx(
                file_source,
                clean_whitespace=self.config.parsing.clean_whitespace
            )
        elif isinstance(file_source, (str, Path)) and Path(file_source).exists():
            with open(file_source, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif isinstance(file_source, (bytes, bytearray)):
            return file_source.decode("utf-8", errors="ignore")
        return ""

    def process_candidate(
        self,
        candidate_id: str,
        resume_text: str,
        parsed_jd: JobDescription,
        jd_req_embeddings: np.ndarray,
        all_req_texts: List[str],
        is_required_mask: List[bool],
        filename: Optional[str] = None
    ) -> CandidateMatchReport:
        """Run full extraction, chunking, embedding, matching, and scoring for a single candidate.

        Stage: Stage 4 - Single Candidate Matching Workflow
        """
        # 1. Segment resume into sections
        sections = segment_resume_sections(resume_text)

        # 2. Extract structured entities
        cand_skills = self.skills_extractor.extract_skills(sections.skills or sections.raw_text)
        years_exp = self.experience_extractor.extract_years_of_experience(sections.experience or sections.raw_text)
        edu_records = self.education_extractor.extract_education(sections.education or sections.raw_text)
        highest_edu = self.education_extractor.get_highest_education_level(edu_records)
        
        cand_profile = CandidateProfile(
            candidate_id=candidate_id,
            skills=cand_skills,
            total_years_experience=years_exp,
            education=edu_records,
            highest_education_level=highest_edu
        )

        # 3. Chunk resume sections
        chunks: List[TextChunk] = []
        for sec_name, sec_text in sections.to_dict().items():
            if sec_text:
                sec_chunks = chunk_text(
                    text=sec_text,
                    strategy=self.config.chunking.strategy,
                    chunk_size_tokens=self.config.chunking.chunk_size_tokens,
                    chunk_overlap_tokens=self.config.chunking.chunk_overlap_tokens,
                    section_name=sec_name,
                    min_chunk_len_chars=self.config.chunking.min_chunk_len_chars
                )
                chunks.extend(sec_chunks)
                
        if not chunks:
            # Fallback if chunking produced nothing
            chunks = [TextChunk(chunk_id="fallback", text=resume_text, section_name="raw")]

        # 4. Obtain resume chunk embeddings
        chunk_texts = [c.text for c in chunks]
        resume_embeddings = self.embedder.encode(chunk_texts)

        # 5. Compute similarity matrix
        sim_matrix = compute_cosine_similarity_matrix(jd_req_embeddings, resume_embeddings)

        # 6. Max-pool results per JD requirement
        req_results = max_pool_requirements(
            similarity_matrix=sim_matrix,
            jd_requirements=all_req_texts,
            resume_chunks=chunks,
            is_required_mask=is_required_mask,
            threshold=self.config.scoring.requirement_match_threshold
        )

        # 7. Evaluate hard constraints
        jd_skills = self.skills_extractor.extract_skills(" ".join(all_req_texts))
        skill_overlap = self.skills_extractor.get_skill_overlap(cand_skills, jd_skills)
        
        # Determine minimum experience from JD (rough heuristic: look in required quals)
        min_jd_exp = self.experience_extractor.extract_years_of_experience(" ".join(parsed_jd.required_qualifications))
        
        hard_constraints = self.hard_constraint_checker.evaluate_constraints(
            candidate_profile=cand_profile,
            min_required_years_experience=min_jd_exp,
            min_required_education_level=None, # Simplified for now
            mandatory_skills=[] # Could extract from required_quals
        )

        # 8. Compute sub-scores and aggregate
        semantic_score = compute_semantic_aggregate_score(req_results)
        
        matched_reqs = [r for r in req_results if r.matched]
        missing_reqs = [r for r in req_results if not r.matched]
        
        pref_matched_count = sum(1 for r in matched_reqs if not r.is_required)
        pref_total_count = sum(1 for r in req_results if not r.is_required)
        
        sub_scores = self.scorer.compute_sub_scores(
            semantic_score=semantic_score,
            skills_coverage_ratio=skill_overlap["coverage_ratio"],
            candidate_years_exp=years_exp,
            required_years_exp=min_jd_exp,
            candidate_education_level=highest_edu,
            required_education_level=None,
            preferred_matched_count=pref_matched_count,
            total_preferred_count=pref_total_count
        )
        
        final_score = self.scorer.finalize_composite_score(sub_scores, hard_constraints)
        
        # Cross-encoder reranking (optional)
        if self.cross_encoder and self.config.embeddings.use_cross_encoder_rerank:
            # Here we could refine the matched chunks for explanation
            pass

        explanation = self.scorer.generate_explanation_summary(
            sub_scores, hard_constraints, matched_reqs, missing_reqs
        )

        # 9 & 10. Return assembled CandidateMatchReport
        return CandidateMatchReport(
            candidate_id=candidate_id,
            filename=filename,
            rank=0, # Will be set during sorting
            composite_score=final_score,
            passed_hard_constraints=hard_constraints.passed_all,
            hard_constraints=hard_constraints,
            sub_scores=sub_scores,
            matched_requirements=matched_reqs,
            missing_requirements=missing_reqs,
            extracted_skills=[s.name for s in cand_skills],
            matched_skills=skill_overlap["matched_skills"],
            missing_skills=skill_overlap["missing_skills"],
            explanation_summary=explanation
        )

    def match_resumes(
        self,
        jd_text: str,
        resumes: List[dict] # Each dict: {"id": str, "content": Union[str, bytes], "filename": str}
    ) -> List[CandidateMatchReport]:
        """Match and rank multiple candidate resumes against a single job description.

        Stage: Stage 4 - Multi-Resume Ranking Workflow
        """
        # 1. Parse JD
        parsed_jd = parse_job_description(jd_text)
        
        # 2. Collect all requirements
        all_req_texts = []
        is_required_mask = []
        
        for req in parsed_jd.required_qualifications:
            all_req_texts.append(req)
            is_required_mask.append(True)
            
        for pref in parsed_jd.preferred_qualifications:
            all_req_texts.append(pref)
            is_required_mask.append(False)
            
        if not all_req_texts:
            # If parsing failed to find bullets, chunk the JD and treat as required
            jd_chunks = chunk_text(jd_text, strategy="paragraph", min_chunk_len_chars=30)
            all_req_texts = [c.text for c in jd_chunks]
            is_required_mask = [True] * len(all_req_texts)

        # 3. Encode JD requirement chunks
        jd_req_embeddings = self.embedder.encode(all_req_texts)

        # 4. Process each candidate
        reports: List[CandidateMatchReport] = []
        for idx, res in enumerate(resumes):
            cand_id = res.get("id", f"candidate_{idx+1}")
            filename = res.get("filename", f"resume_{idx+1}.pdf")
            content = res.get("content", "")
            
            resume_text = self.parse_resume_document(content, filename)
            
            report = self.process_candidate(
                candidate_id=cand_id,
                resume_text=resume_text,
                parsed_jd=parsed_jd,
                jd_req_embeddings=jd_req_embeddings,
                all_req_texts=all_req_texts,
                is_required_mask=is_required_mask,
                filename=filename
            )
            reports.append(report)

        # 5. Sort candidate reports descending by composite_score
        reports.sort(key=lambda r: r.composite_score, reverse=True)
        
        # 6. Assign ranks
        for i, report in enumerate(reports):
            report.rank = i + 1
            
        return reports
