"""DOCX Resume Parsing Module.

Provides raw text and table extraction from Microsoft Word (.docx) files using python-docx.

Stage: Stage 1 - Raw Document Parsing
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Union


def _open_as_stream(file_source: Union[str, Path, bytes, BinaryIO]) -> io.BytesIO:
    """Convert any supported file source into a seekable BytesIO stream."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise ValueError(f"DOCX file not found: {path}")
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
    """Normalize whitespace and collapse blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def extract_text_from_docx(
    file_source: Union[str, Path, bytes, BinaryIO],
    include_tables: bool = True,
    clean_whitespace: bool = True
) -> str:
    """Extract raw unstructured text content from a DOCX resume file.

    Stage: Stage 1 - Raw Document Parsing

    Args:
        file_source: File path (str/Path), raw bytes, or file-like object of the DOCX file.
        include_tables: Whether to parse text from embedded tables (often used for skills/education matrices).
        clean_whitespace: Whether to normalize superfluous spaces and carriage returns.

    Returns:
        Extracted raw text from paragraphs and tables combined in logical document order.

    Raises:
        ValueError: If file_source cannot be opened as a DOCX document.
    """
    import docx

    stream = _open_as_stream(file_source)
    stream.seek(0)

    try:
        doc = docx.Document(stream)
    except Exception as e:
        raise ValueError(f"Failed to open DOCX document: {e}")

    parts: list[str] = []

    # Extract paragraphs
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    # Extract table content if requested
    if include_tables:
        for table in doc.tables:
            for row in table.rows:
                row_cells = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_cells.append(cell_text)
                if row_cells:
                    parts.append(" | ".join(row_cells))

    full_text = "\n".join(parts)

    if clean_whitespace:
        full_text = _clean_text(full_text)

    return full_text
