"""Text extraction from uploaded files.

Files are identified by extension *and* checked against their magic bytes, so a
renamed binary is rejected instead of being fed to a parser. Parsing happens in
memory; original files are not kept, only the extracted text.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import PurePath

from app.core.exceptions import UnsupportedFileError, ValidationFailedError
from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_TYPES = {"pdf", "docx", "txt", "md"}
_TEXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


@dataclass
class ParsedDocument:
    text: str
    file_type: str
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)


def file_type_of(filename: str) -> str:
    ext = PurePath(filename or "").suffix.lower().lstrip(".")
    if ext not in SUPPORTED_TYPES:
        raise UnsupportedFileError(
            f"Unsupported file type '.{ext or '?'}'. Supported: "
            + ", ".join(f".{t}" for t in sorted(SUPPORTED_TYPES)),
        )
    return ext


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    if not data:
        raise ValidationFailedError("The uploaded file is empty.")
    ftype = file_type_of(filename)
    parser = {"pdf": _parse_pdf, "docx": _parse_docx, "txt": _parse_text, "md": _parse_text}[ftype]
    parsed = parser(data)
    parsed.file_type = ftype
    parsed.text = normalise_text(parsed.text)
    if not parsed.text.strip():
        hint = " It may be a scanned image; OCR is not supported." if ftype == "pdf" else ""
        raise ValidationFailedError(f"No extractable text was found in '{filename}'.{hint}")
    return parsed


def _parse_pdf(data: bytes) -> ParsedDocument:
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise UnsupportedFileError("The file has a .pdf extension but is not a valid PDF.")
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise UnsupportedFileError("The PDF is password-protected.") from exc
        pages: list[str] = []
        warnings: list[str] = []
        for i, page in enumerate(reader.pages, 1):
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # one bad page should not sink the document
                logger.warning("Failed to extract text from PDF page %d", i)
                warnings.append(f"Page {i} could not be read.")
                pages.append("")
    except (PdfReadError, ValueError) as exc:
        raise UnsupportedFileError(f"The PDF could not be read: {exc}") from exc
    return ParsedDocument(text="\n\n".join(pages), file_type="pdf", page_count=len(pages),
                          warnings=warnings)


def _parse_docx(data: bytes) -> ParsedDocument:
    if not data.startswith(b"PK"):
        raise UnsupportedFileError("The file has a .docx extension but is not a valid Word document.")
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # corrupt zip, missing parts, malformed XML: all untrusted input
        raise UnsupportedFileError("The Word document could not be read.") from exc

    blocks: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            level = re.sub(r"\D", "", style) or "1"
            text = "#" * min(int(level), 6) + " " + text
        elif style.startswith("list"):
            text = "- " + text
        blocks.append(text)
    for table in document.tables:  # tables become pipe-separated rows
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))
    return ParsedDocument(text="\n\n".join(blocks), file_type="docx")


def _parse_text(data: bytes) -> ParsedDocument:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise UnsupportedFileError("The file appears to be binary, not text.")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 only with a BOM
        return ParsedDocument(text=data.decode("utf-16", errors="replace"), file_type="txt")
    for encoding in _TEXT_ENCODINGS:
        try:
            return ParsedDocument(text=data.decode(encoding), file_type="txt")
        except UnicodeDecodeError:
            continue
    raise UnsupportedFileError("The text file encoding could not be detected.")  # pragma: no cover


def normalise_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
