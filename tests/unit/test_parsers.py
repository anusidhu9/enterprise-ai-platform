import pytest

from app.core.exceptions import UnsupportedFileError, ValidationFailedError
from app.documents.parsers import normalise_text, parse_document
from app.services.documents import compute_stats
from tests.helpers import make_docx, make_pdf


def test_pdf_text_and_page_count():
    data = make_pdf([["Quarterly report (draft)", "Revenue grew 12%."], ["Page two text."]])
    parsed = parse_document("report.pdf", data)
    assert parsed.file_type == "pdf" and parsed.page_count == 2
    assert "Quarterly report (draft)" in parsed.text and "Page two text." in parsed.text


def test_pdf_without_text_is_rejected_with_ocr_hint():
    with pytest.raises(ValidationFailedError, match="scanned"):
        parse_document("scan.pdf", make_pdf([[]]))


def test_docx_headings_lists_and_tables():
    data = make_docx("Board Update", ["Sales rose sharply."], bullets=["Hire two engineers"],
                     table=[["Region", "Revenue"], ["EMEA", "$1.2M"]])
    text = parse_document("update.docx", data).text
    assert "# Board Update" in text
    assert "- Hire two engineers" in text
    assert "EMEA | $1.2M" in text


@pytest.mark.parametrize("data,expected", [
    ("Café owner — résumé".encode("utf-8"), "Café owner — résumé"),
    ("﻿With BOM".encode("utf-8"), "With BOM"),
    ("Naïve".encode("cp1252"), "Naïve"),
    ("UTF16 text".encode("utf-16"), "UTF16 text"),
])
def test_text_encodings(data, expected):
    assert parse_document("notes.txt", data).text == expected


def test_markdown_keeps_its_type():
    assert parse_document("README.md", b"# Title\n\nBody").file_type == "md"


@pytest.mark.parametrize("name,data,error,match", [
    ("image.png", b"\x89PNG....", UnsupportedFileError, "Unsupported file type"),
    ("noext", b"hello", UnsupportedFileError, "Unsupported file type"),
    ("fake.pdf", b"hello world", UnsupportedFileError, "not a valid PDF"),
    ("fake.docx", b"hello world", UnsupportedFileError, "not a valid Word"),
    ("broken.docx", b"PK\x03\x04garbage", UnsupportedFileError, "could not be read"),
    ("binary.txt", b"abc\x00\x01\x02def", UnsupportedFileError, "binary"),
    ("empty.txt", b"", ValidationFailedError, "empty"),
    ("blank.txt", b"   \n\n  ", ValidationFailedError, "No extractable text"),
])
def test_rejections(name, data, error, match):
    with pytest.raises(error, match=match):
        parse_document(name, data)


def test_normalise_text():
    assert normalise_text("a  b \r\n\r\n\r\n\r\nc d  ") == "a b\n\nc d"


def test_compute_stats():
    stats = compute_stats("Revenue grew strongly. Revenue targets were met.\n\nOperating costs fell.")
    assert stats["word_count"] == 10 and stats["sentence_count"] == 3
    assert stats["paragraph_count"] == 2 and "revenue" in stats["keywords"]
    assert stats["truncated_for_llm"] is False
