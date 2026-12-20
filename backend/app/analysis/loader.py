"""Loading tabular files into clean DataFrames.

Business exports are messy: currency symbols and thousands separators in
numbers, percentages as text, dates as strings, blank padding rows, duplicate
or empty headers, semicolon delimiters and non-UTF-8 encodings. ``load_table``
normalises all of that so the statistics layer only sees typed columns.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from pathlib import PurePath

import pandas as pd

from app.core.exceptions import UnsupportedFileError, ValidationFailedError

SUPPORTED_TYPES = {"csv", "tsv", "xlsx"}
MAX_ROWS = 500_000
MAX_COLUMNS = 300
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
_NUMERIC_JUNK = re.compile(r"[\s$€£¥,]")
_PANDAS_DUPLICATE = re.compile(r"(.+)\.\d+")
_MIN_PARSE_RATIO = 0.9  # share of non-empty values that must convert before a column is retyped


def file_type_of(filename: str) -> str:
    ext = PurePath(filename or "").suffix.lower().lstrip(".")
    if ext not in SUPPORTED_TYPES:
        raise UnsupportedFileError(
            f"Unsupported file type '.{ext or '?'}'. Supported: "
            + ", ".join(f".{t}" for t in sorted(SUPPORTED_TYPES)))
    return ext


def load_table(filename: str, data: bytes) -> pd.DataFrame:
    if not data:
        raise ValidationFailedError("The uploaded file is empty.")
    ftype = file_type_of(filename)
    df = _read_excel(data) if ftype == "xlsx" else _read_delimited(data, "\t" if ftype == "tsv" else None)
    return clean_frame(df)


def _read_excel(data: bytes) -> pd.DataFrame:
    if not data.startswith(b"PK"):
        raise UnsupportedFileError("The file has an .xlsx extension but is not a valid Excel workbook.")
    try:
        return pd.read_excel(io.BytesIO(data), sheet_name=0, engine="openpyxl", nrows=MAX_ROWS + 1)
    except Exception as exc:  # corrupt zip / malformed workbook: untrusted input
        raise UnsupportedFileError("The Excel workbook could not be read.") from exc


def _read_delimited(data: bytes, sep: str | None) -> pd.DataFrame:
    if b"\x00" in data[:4096]:
        raise UnsupportedFileError("The file appears to be binary, not CSV text.")
    text = _decode(data)
    if sep is None:
        try:
            sep = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, nrows=MAX_ROWS + 1, skipinitialspace=True,
                           on_bad_lines="error")
    except pd.errors.EmptyDataError as exc:
        raise ValidationFailedError("The file contains no data.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise UnsupportedFileError(f"The file could not be parsed as a table: {exc}") from exc


def _decode(data: bytes) -> str:
    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnsupportedFileError("The file encoding could not be detected.")  # pragma: no cover


# ---------------------------------------------------------------- cleaning ---
def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.empty or len(df.columns) == 0:
        raise ValidationFailedError("The file has no data rows.")
    if len(df) > MAX_ROWS:
        raise ValidationFailedError(f"The file has more than {MAX_ROWS:,} rows.")
    if len(df.columns) > MAX_COLUMNS:
        raise ValidationFailedError(f"The file has more than {MAX_COLUMNS} columns.")
    df = df.copy()
    df.columns = _unique_names(df.columns)
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = _retype(df[col])
    return df.reset_index(drop=True)


def _unique_names(columns) -> list[str]:
    names: list[str] = []
    seen: dict[str, int] = {}
    for i, raw in enumerate(columns):
        name = " ".join(str(raw).split()) if raw is not None else ""
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        mangled = _PANDAS_DUPLICATE.fullmatch(name)  # pandas renames a repeated "Region" to "Region.1"
        if mangled and mangled.group(1).lower() in seen:
            name = mangled.group(1)
        key = name.lower()
        if key in seen:
            seen[key] += 1
            name = f"{name}_{seen[key]}"
        else:
            seen[key] = 1
        names.append(name)
    return names


def _retype(series: pd.Series) -> pd.Series:
    """Convert text columns that are really numbers, percentages, booleans or dates."""
    stripped = series.astype("string").str.strip()
    stripped = stripped.mask(stripped == "")
    values = stripped.dropna()
    if values.empty:
        return stripped.astype(object)

    lower = values.str.lower()
    if lower.isin({"true", "false", "yes", "no"}).all():
        return stripped.str.lower().map({"true": True, "yes": True, "false": False, "no": False}).astype("boolean")

    pct = values.str.endswith("%").mean() >= _MIN_PARSE_RATIO
    numbers = pd.to_numeric(_numeric_text(stripped), errors="coerce")
    if numbers[values.index].notna().mean() >= _MIN_PARSE_RATIO:
        return numbers / 100 if pct else numbers

    if values.str.contains(r"\d", regex=True).mean() >= _MIN_PARSE_RATIO:
        with warnings.catch_warnings():  # "could not infer format" is expected for mixed inputs
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(stripped, errors="coerce", format="mixed")
        if dates[values.index].notna().mean() >= _MIN_PARSE_RATIO:
            return dates
    return stripped.astype(object).where(stripped.notna(), None)


def _numeric_text(series: pd.Series) -> pd.Series:
    text = series.str.replace(_NUMERIC_JUNK, "", regex=True).str.rstrip("%")
    return text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # accounting negatives: (1,200)
