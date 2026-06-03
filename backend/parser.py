"""PDF / DOCX / TXT text extraction utilities."""

from __future__ import annotations

import io
from typing import Optional

import docx  # python-docx
import fitz  # PyMuPDF


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file using PyMuPDF (fitz).

    Args:
        file_bytes: Raw bytes of the PDF file.

    Returns:
        Extracted plain text.
    """
    text_parts: list[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page in pdf:
            page_text: str = page.get_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file using python-docx.

    Args:
        file_bytes: Raw bytes of the DOCX file.

    Returns:
        Extracted plain text.
    """
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode plain-text bytes (UTF-8 with fallback to latin-1).

    Args:
        file_bytes: Raw bytes of the text file.

    Returns:
        Decoded string.
    """
    try:
        return file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1").strip()


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Auto-detect file type by extension and extract text.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename (used for extension detection).

    Returns:
        Extracted plain text.

    Raises:
        ValueError: If the file extension is not supported.
    """
    ext: str = _get_extension(filename)
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext == ".docx":
        return extract_text_from_docx(file_bytes)
    elif ext == ".txt":
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported: .pdf, .docx, .txt"
        )


def _get_extension(filename: str) -> str:
    """Return the lowercased file extension including the dot."""
    dot_idx: Optional[int] = filename.rfind(".")
    if dot_idx is None or dot_idx == -1:
        return ""
    return filename[dot_idx:].lower()
