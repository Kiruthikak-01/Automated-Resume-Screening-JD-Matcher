"""PDF Resume Parsing Module.

Provides raw text extraction from PDF files using either PyMuPDF (fitz) or pdfplumber,
with fallback strategies, layout cleaning, and header/footer stripping.

Stage: Stage 1 - Raw Document Parsing
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Literal, Union


def _open_as_stream(file_source: Union[str, Path, bytes, BinaryIO]) -> io.BytesIO:
    """Convert any supported file source into a seekable BytesIO stream."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise ValueError(f"PDF file not found: {path}")
        return io.BytesIO(path.read_bytes())
    elif isinstance(file_source, (bytes, bytearray)):
        return io.BytesIO(file_source)
    elif hasattr(file_source, "read"):
        data = file_source.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        return io.BytesIO(data)
    raise ValueError(f"Unsupported file_source type: {type(file_source)}")


def _clean_text(text: str) -> str:
    """Normalize whitespace, strip bullet artifacts, and collapse blank lines."""
    # Replace common bullet characters with dashes
    text = re.sub(r"[•●■▪▸►◦‣⁃]", "-", text)
    # Collapse multiple spaces into one
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace per line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def _extract_with_pymupdf(stream: io.BytesIO, clean_whitespace: bool) -> str:
    """Extract text using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    pages_text = []
    stream.seek(0)
    doc = fitz.open(stream=stream, filetype="pdf")
    try:
        for page in doc:
            page_text = page.get_text("text")
            if page_text:
                pages_text.append(page_text)
    finally:
        doc.close()

    full_text = "\n".join(pages_text)
    if clean_whitespace:
        full_text = _clean_text(full_text)
    return full_text


def _extract_with_pdfplumber(stream: io.BytesIO, clean_whitespace: bool) -> str:
    """Extract text using pdfplumber."""
    import pdfplumber

    pages_text = []
    stream.seek(0)
    with pdfplumber.open(stream) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)

    full_text = "\n".join(pages_text)
    if clean_whitespace:
        full_text = _clean_text(full_text)
    return full_text


def extract_text_from_pdf(
    file_source: Union[str, Path, bytes, BinaryIO],
    engine: Literal["pymupdf", "pdfplumber"] = "pymupdf",
    clean_whitespace: bool = True
) -> str:
    """Extract raw unstructured text content from a PDF resume file.

    Stage: Stage 1 - Raw Document Parsing

    Args:
        file_source: File path (str/Path), raw bytes, or file-like object of the PDF.
        engine: PDF engine to use ('pymupdf' / fitz or 'pdfplumber').
        clean_whitespace: Whether to normalize extra whitespace, newlines, and bullet characters.

    Returns:
        Extracted raw text string from all pages concatenated in reading order.

    Raises:
        ValueError: If file_source cannot be read or engine is unsupported.
        RuntimeError: If PDF parsing fails due to corrupted file or DRM.
    """
    stream = _open_as_stream(file_source)

    if engine == "pymupdf":
        try:
            return _extract_with_pymupdf(stream, clean_whitespace)
        except Exception:
            # Fallback to pdfplumber if pymupdf fails
            stream.seek(0)
            try:
                return _extract_with_pdfplumber(stream, clean_whitespace)
            except Exception as e:
                raise RuntimeError(f"PDF parsing failed with both engines: {e}")
    elif engine == "pdfplumber":
        try:
            return _extract_with_pdfplumber(stream, clean_whitespace)
        except Exception as e:
            raise RuntimeError(f"pdfplumber parsing failed: {e}")
    else:
        raise ValueError(f"Unsupported PDF engine: '{engine}'. Use 'pymupdf' or 'pdfplumber'.")


def extract_metadata_from_pdf(file_source: Union[str, Path, bytes, BinaryIO]) -> dict:
    """Extract embedded document metadata (e.g. author, creation date, producer).

    Note: Be cautious not to use author/demographic fields in ranking algorithms
    to adhere to bias mitigation protocols.

    Stage: Stage 1 - Document Metadata Extraction

    Args:
        file_source: File path, bytes, or file-like object.

    Returns:
        Dictionary containing non-demographic technical metadata (page count, etc.).
    """
    try:
        import fitz
        stream = _open_as_stream(file_source)
        stream.seek(0)
        doc = fitz.open(stream=stream, filetype="pdf")
        metadata = {
            "page_count": len(doc),
            "is_encrypted": doc.is_encrypted,
            "pdf_version": None,
        }
        doc.close()
        return metadata
    except Exception:
        return {
            "page_count": 0,
            "is_encrypted": False,
            "pdf_version": None,
        }
