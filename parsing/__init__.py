"""Document and Job Description Parsing Package.

Contains parsers for PDF, DOCX, JD text, section segmentation, and chunking.
"""

from .chunker import TextChunk, chunk_text
from .docx_parser import extract_text_from_docx
from .jd_parser import JobDescription, parse_job_description, split_qualifications
from .pdf_parser import extract_metadata_from_pdf, extract_text_from_pdf
from .segmentation import ResumeSections, segment_resume_sections

__all__ = [
    "extract_text_from_pdf",
    "extract_metadata_from_pdf",
    "extract_text_from_docx",
    "segment_resume_sections",
    "ResumeSections",
    "parse_job_description",
    "split_qualifications",
    "JobDescription",
    "chunk_text",
    "TextChunk",
]
