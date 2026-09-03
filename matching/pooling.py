"""Max-Pooling and Requirement Alignment Module.

Performs max-pooling over the similarity matrix to align each JD requirement with its
highest-similarity supporting resume chunk.

Stage: Stage 4 - Max-Pooling per Requirement
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from parsing.chunker import TextChunk
from .models import RequirementMatchResult


def max_pool_requirements(
    similarity_matrix: np.ndarray,
    jd_requirements: List[str],
    resume_chunks: List[TextChunk],
    is_required_mask: List[bool],
    threshold: float = 0.55
) -> List[RequirementMatchResult]:
    """Extract highest-scoring matching resume chunk for each JD requirement via row-wise max-pooling.

    Stage: Stage 4 - Max-Pooling per JD Requirement

    Args:
        similarity_matrix: 2D numpy array (M, N) containing cosine similarity scores.
        jd_requirements: List of M requirement strings from the job description.
        resume_chunks: List of N TextChunk objects representing segmented resume text.
        is_required_mask: List of M booleans (True = Required, False = Preferred).
        threshold: Minimum similarity score required to mark a requirement as 'matched'.

    Returns:
        List of M RequirementMatchResult objects with highest similarity score and best supporting chunk.
    """
    results = []
    
    M = similarity_matrix.shape[0]
    if M == 0:
        return results

    for i in range(M):
        req_text = jd_requirements[i]
        is_req = is_required_mask[i]
        
        if similarity_matrix.shape[1] == 0:
            # Handle case where there are no resume chunks
            results.append(
                RequirementMatchResult(
                    requirement_text=req_text,
                    is_required=is_req,
                    matched=False,
                    similarity_score=0.0,
                    best_matching_chunk=None,
                    matching_section=None,
                    confidence_tier="low"
                )
            )
            continue

        # Argmax along the row
        row_scores = similarity_matrix[i, :]
        j_max = int(np.argmax(row_scores))
        max_score = float(row_scores[j_max])
        
        # Determine match status
        matched = max_score >= threshold
        
        # Determine confidence tier
        if max_score >= 0.75:
            confidence = "high"
        elif max_score >= 0.55:
            confidence = "medium"
        else:
            confidence = "low"
            
        best_chunk = resume_chunks[j_max]
        
        results.append(
            RequirementMatchResult(
                requirement_text=req_text,
                is_required=is_req,
                matched=matched,
                similarity_score=max_score,
                best_matching_chunk=best_chunk.text,
                matching_section=best_chunk.section_name,
                confidence_tier=confidence
            )
        )
        
    return results


def compute_semantic_aggregate_score(
    requirement_results: List[RequirementMatchResult]
) -> float:
    """Aggregate individual requirement match scores into an overall semantic score."""
    if not requirement_results:
        return 0.0
        
    # Filter for required items
    required_results = [r for r in requirement_results if r.is_required]
    
    # If no required items, use all items
    items_to_score = required_results if required_results else requirement_results
    
    # Calculate mean similarity score
    total_score = sum(r.similarity_score for r in items_to_score)
    mean_score = total_score / len(items_to_score)
    
    # Clamp to [0, 1]
    return max(0.0, min(1.0, mean_score))
