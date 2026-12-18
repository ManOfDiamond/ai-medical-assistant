"""Unit tests for utils/pdf_validation.py (test PDFs are generated in code)."""

from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from utils import pdf_validation
from utils.pdf_validation import (
    MAX_FILE_SIZE_BYTES,
    MAX_PAGES,
    MAX_REPORT_CHARS,
    PdfValidationError,
    process_pdf_upload,
    truncate_report_text,
)


def make_pdf(page_texts, password=None):
    """Build a PDF in memory. Each item is one page; None means a blank (scanned-like) page."""
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password, algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestValidPdf:
    def test_valid_pdf_returns_text(self):
        data = make_pdf(["Hemoglobin 13.5 g/dL", "WBC count normal"])

        result = process_pdf_upload("report.pdf", data)

        assert "Hemoglobin 13.5 g/dL" in result.text
        assert "WBC count normal" in result.text
        assert result.page_count == 2
        assert result.was_truncated is False

    def test_extension_check_is_case_insensitive(self):
        result = process_pdf_upload("REPORT.PDF", make_pdf(["Glucose 90 mg/dL"]))
        assert "Glucose 90 mg/dL" in result.text


class TestRejectedUploads:
    def test_empty_scanned_pdf_is_rejected(self):
        data = make_pdf([None, None])

        with pytest.raises(PdfValidationError, match="scanned"):
            process_pdf_upload("scan.pdf", data)

    def test_too_many_pages_is_rejected(self):
        data = make_pdf([None] * (MAX_PAGES + 1))

        with pytest.raises(PdfValidationError, match="pages"):
            process_pdf_upload("big.pdf", data)

    def test_too_large_file_is_rejected(self):
        data = b"%PDF-1.4\n" + b"0" * MAX_FILE_SIZE_BYTES

        with pytest.raises(PdfValidationError, match="too large"):
            process_pdf_upload("huge.pdf", data)

    @pytest.mark.parametrize("filename", ["notes.txt", "scan.png", "report", "report.pdf.exe"])
    def test_wrong_file_type_is_rejected(self, filename):
        with pytest.raises(PdfValidationError, match="PDF"):
            process_pdf_upload(filename, make_pdf(["Hemoglobin 13.5"]))

    def test_non_pdf_content_with_pdf_extension_is_rejected(self):
        with pytest.raises(PdfValidationError, match="not a valid PDF"):
            process_pdf_upload("fake.pdf", b"just some plain text, not a pdf")

    def test_password_protected_pdf_is_rejected(self):
        data = make_pdf(["Secret lab results"], password="hunter2")

        with pytest.raises(PdfValidationError, match="password"):
            process_pdf_upload("locked.pdf", data)

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"%PDF-1.4 garbage",
            b"%PDF-1.7\n" + bytes(range(256)) * 4,
        ],
    )
    def test_corrupted_pdf_is_rejected(self, data):
        with pytest.raises(PdfValidationError, match="corrupted|empty"):
            process_pdf_upload("broken.pdf", data)

    def test_truncated_real_pdf_is_rejected(self):
        data = make_pdf(["Hemoglobin 13.5 g/dL"])

        with pytest.raises(PdfValidationError):
            process_pdf_upload("cut.pdf", data[: len(data) // 2])

    def test_error_is_a_value_error(self):
        assert issubclass(PdfValidationError, ValueError)


class TestTruncation:
    def test_short_text_is_unchanged(self):
        text, was_truncated = truncate_report_text("Platelets 250k")
        assert text == "Platelets 250k"
        assert was_truncated is False

    def test_long_text_is_truncated_with_flag_and_marker(self):
        long_text = "word " * MAX_REPORT_CHARS

        text, was_truncated = truncate_report_text(long_text)

        assert was_truncated is True
        assert len(text) <= MAX_REPORT_CHARS + len(pdf_validation.TRUNCATION_NOTICE)
        assert text.endswith(pdf_validation.TRUNCATION_NOTICE)

    def test_over_threshold_pdf_is_truncated_with_warning_flag(self):
        page_text = "Cholesterol 180 mg/dL " * 60
        page_count = MAX_REPORT_CHARS // len(page_text) + 3
        data = make_pdf([page_text] * page_count)

        result = process_pdf_upload("long.pdf", data)

        assert result.was_truncated is True
        assert result.original_char_count > MAX_REPORT_CHARS
        assert result.text.startswith("Cholesterol 180 mg/dL")
        assert result.text.endswith(pdf_validation.TRUNCATION_NOTICE)
