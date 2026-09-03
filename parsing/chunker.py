"""Text Chunking Module.

Provides configurable chunking strategies for splitting resumes and JD requirements
into optimal semantic units for transformer embedding encoding.

Stage: Stage 1 - Text Chunking Strategy
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Literal, Optional


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata regarding its source location."""
    chunk_id: str
    text: str
    section_name: Optional[str] = None
    start_char_idx: int = 0
    end_char_idx: int = 0
    metadata: Optional[dict] = None


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using regex-based boundary detection."""
    # Split on period/question/exclamation followed by space+uppercase, or newlines
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z])|(?<=\n)\s*(?=\S)",
        text
    )
    # Also handle bullet-point lines as separate sentences
    result = []
    for sent in sentences:
        # Further split on bullet markers at line starts
        sub_parts = re.split(r"\n\s*[-•●*]\s*", sent)
        for part in sub_parts:
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _word_count(text: str) -> int:
    """Count words in a text string."""
    return len(text.split())


def chunk_text(
    text: str,
    strategy: Literal["section_sentence", "sliding_window", "paragraph"] = "section_sentence",
    chunk_size_tokens: int = 128,
    chunk_overlap_tokens: int = 32,
    section_name: Optional[str] = None,
    min_chunk_len_chars: int = 20
) -> List[TextChunk]:
    """Break input text into granular chunks suitable for transformer bi-encoder embedding.

    Stage: Stage 1 - Text Chunking Strategy

    Args:
        text: Input text string to chunk.
        strategy:
            - 'section_sentence': Groups 1-3 sentences or single bullet points within a section.
            - 'sliding_window': Overlapping token/word windows.
            - 'paragraph': Paragraph-based splits.
        chunk_size_tokens: Maximum token/word budget per chunk.
        chunk_overlap_tokens: Number of overlapping tokens between consecutive windows.
        section_name: Name of the originating section (e.g. 'experience', 'skills').
        min_chunk_len_chars: Minimum character length to retain chunk (filters noise).

    Returns:
        List of TextChunk dataclass objects.
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    prefix = section_name or "generic"

    if strategy == "section_sentence":
        return _chunk_section_sentence(text, chunk_size_tokens, min_chunk_len_chars, prefix)
    elif strategy == "sliding_window":
        return _chunk_sliding_window(text, chunk_size_tokens, chunk_overlap_tokens, min_chunk_len_chars, prefix)
    elif strategy == "paragraph":
        return _chunk_paragraph(text, chunk_size_tokens, min_chunk_len_chars, prefix)
    else:
        # Fallback to section_sentence
        return _chunk_section_sentence(text, chunk_size_tokens, min_chunk_len_chars, prefix)


def _chunk_section_sentence(
    text: str,
    max_words: int,
    min_chars: int,
    prefix: str
) -> List[TextChunk]:
    """Group sentences into chunks that fit within the word budget."""
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: List[TextChunk] = []
    current_group: List[str] = []
    current_word_count = 0
    chunk_idx = 0

    for sentence in sentences:
        sent_words = _word_count(sentence)

        if current_word_count + sent_words > max_words and current_group:
            # Flush current group
            chunk_text_str = " ".join(current_group)
            if len(chunk_text_str) >= min_chars:
                start_idx = text.find(current_group[0])
                chunks.append(TextChunk(
                    chunk_id=f"{prefix}_chunk_{chunk_idx:03d}",
                    text=chunk_text_str,
                    section_name=prefix,
                    start_char_idx=max(0, start_idx),
                    end_char_idx=max(0, start_idx) + len(chunk_text_str),
                ))
                chunk_idx += 1
            current_group = [sentence]
            current_word_count = sent_words
        else:
            current_group.append(sentence)
            current_word_count += sent_words

    # Flush remaining
    if current_group:
        chunk_text_str = " ".join(current_group)
        if len(chunk_text_str) >= min_chars:
            start_idx = text.find(current_group[0])
            chunks.append(TextChunk(
                chunk_id=f"{prefix}_chunk_{chunk_idx:03d}",
                text=chunk_text_str,
                section_name=prefix,
                start_char_idx=max(0, start_idx),
                end_char_idx=max(0, start_idx) + len(chunk_text_str),
            ))

    return chunks


def _chunk_sliding_window(
    text: str,
    window_size: int,
    overlap: int,
    min_chars: int,
    prefix: str
) -> List[TextChunk]:
    """Generate overlapping word-level windows."""
    words = text.split()
    if not words:
        return []

    step = max(1, window_size - overlap)
    chunks: List[TextChunk] = []
    chunk_idx = 0

    for i in range(0, len(words), step):
        window_words = words[i:i + window_size]
        chunk_text_str = " ".join(window_words)

        if len(chunk_text_str) >= min_chars:
            chunks.append(TextChunk(
                chunk_id=f"{prefix}_chunk_{chunk_idx:03d}",
                text=chunk_text_str,
                section_name=prefix,
                start_char_idx=0,
                end_char_idx=len(chunk_text_str),
            ))
            chunk_idx += 1

        # Stop if we've reached the end
        if i + window_size >= len(words):
            break

    return chunks


def _chunk_paragraph(
    text: str,
    max_words: int,
    min_chars: int,
    prefix: str
) -> List[TextChunk]:
    """Split text by paragraphs (double newlines or bullet boundaries)."""
    # Split by double newlines or sequences of bullet points
    paragraphs = re.split(r"\n\s*\n", text)

    chunks: List[TextChunk] = []
    chunk_idx = 0

    for para in paragraphs:
        para = para.strip()
        if not para or len(para) < min_chars:
            continue

        # If paragraph exceeds word limit, sub-split using sentences
        if _word_count(para) > max_words:
            sub_chunks = _chunk_section_sentence(para, max_words, min_chars, f"{prefix}_p{chunk_idx}")
            for sc in sub_chunks:
                sc.chunk_id = f"{prefix}_chunk_{chunk_idx:03d}"
                sc.section_name = prefix
                chunks.append(sc)
                chunk_idx += 1
        else:
            start_idx = text.find(para)
            chunks.append(TextChunk(
                chunk_id=f"{prefix}_chunk_{chunk_idx:03d}",
                text=para,
                section_name=prefix,
                start_char_idx=max(0, start_idx),
                end_char_idx=max(0, start_idx) + len(para),
            ))
            chunk_idx += 1

    return chunks
