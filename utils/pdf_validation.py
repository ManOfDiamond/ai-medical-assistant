"""Validation, text extraction and truncation for uploaded PDF reports.

Kept free of Streamlit so it can be unit-tested. Every failure raises
PdfValidationError with a message that is safe to show to the user.
"""

import os
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

ALLOWED_EXTENSIONS = (".pdf",)
PDF_MAGIC_BYTES = b"%PDF-"
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_PAGES = 50

# Rough estimate: about 4 characters per token for English text.
CHARS_PER_TOKEN = 4
MAX_REPORT_TOKENS = 3000
MAX_REPORT_CHARS = MAX_REPORT_TOKENS * CHARS_PER_TOKEN

TRUNCATION_NOTICE = (
    "\n\n[Note: this report was too long and has been truncated. "
    "Only the first part is included above.]"
)


class PdfValidationError(ValueError):
    """Raised when an uploaded PDF cannot be used. The message is user-facing."""


@dataclass
class PdfExtractionResult:
    text: str
    page_count: int
    was_truncated: bool
    original_char_count: int


def validate_upload(filename: str, size_bytes: int) -> None:
    """Check file type (by extension) and file size before reading the PDF."""
    extension = os.path.splitext(filename or "")[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise PdfValidationError("Please upload a PDF file (.pdf).")
    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise PdfValidationError(
            f"This file is too large ({size_bytes / (1024 * 1024):.1f} MB). "
            f"The maximum size is {MAX_FILE_SIZE_MB} MB."
        )


def extract_text(data: bytes) -> tuple[str, int]:
    """Read the PDF bytes and return (text, page_count)."""
    if not data:
        raise PdfValidationError("The uploaded file is empty.")
    if PDF_MAGIC_BYTES not in data[:1024]:
        raise PdfValidationError("This file is not a valid PDF.")

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfValidationError(
                "This PDF is password-protected. Please remove the password and upload it again."
            )
        page_count = len(reader.pages)
        if page_count > MAX_PAGES:
            raise PdfValidationError(
                f"This PDF has {page_count} pages. The maximum is {MAX_PAGES} pages."
            )
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfValidationError:
        raise
    except Exception as exc:
        # Untrusted input: pypdf can raise many error types on a damaged file.
        raise PdfValidationError(
            "This PDF could not be read. It may be corrupted or damaged."
        ) from exc

    if not text.strip():
        raise PdfValidationError(
            "No readable text was found in this PDF. It may be a scanned image. "
            "Please upload a text-based PDF."
        )
    return text, page_count


def truncate_report_text(text: str, max_chars: int = MAX_REPORT_CHARS) -> tuple[str, bool]:
    """Cut text to max_chars (at a word boundary when possible). Returns (text, was_truncated)."""
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars * 0.9:
        cut = cut[:last_space]
    return cut.rstrip() + TRUNCATION_NOTICE, True


def process_pdf_upload(filename: str, data: bytes) -> PdfExtractionResult:
    """Validate, extract and truncate an uploaded PDF in one step."""
    validate_upload(filename, len(data))
    text, page_count = extract_text(data)
    truncated_text, was_truncated = truncate_report_text(text)
    return PdfExtractionResult(
        text=truncated_text,
        page_count=page_count,
        was_truncated=was_truncated,
        original_char_count=len(text),
    )
