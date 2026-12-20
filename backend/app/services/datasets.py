"""Data analysis: dataset upload, profiling, statistics, aggregation and AI insights.

The uploaded file is validated by parsing it once, then stored under
``UPLOAD_DIR/datasets`` with a random name (the user's filename never touches
the filesystem). ``stored_path`` is relative to ``UPLOAD_DIR`` so the data
folder can be moved. Parsed frames and computed statistics are cached in
memory per file, keyed by path and modification time.
"""

from __future__ import annotations

import json
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analysis.loader import file_type_of, load_table
from app.analysis.profile import column_kind, num
from app.analysis.stats import analyze_frame, llm_summary
from app.core.config import get_settings
from app.core.exceptions import NotFoundError, ValidationFailedError
from app.core.logging import get_logger
from app.db.models import AIResult, Dataset
from app.llm.base import LLMResponse
from app.llm.gateway import LLMGateway
from app.schemas.ai_outputs import DatasetInsights
from app.services.history import record_result

logger = get_logger(__name__)

Agg = Literal["sum", "mean", "median", "count", "min", "max"]
Period = Literal["day", "week", "month", "quarter", "year"]
_PERIOD_CODES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
MAX_GROUPS = 100


# ---------------------------------------------------------------- storage ---
def _dataset_dir() -> Path:
    path = get_settings().upload_dir / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _file_of(ds: Dataset) -> Path:
    root = get_settings().upload_dir.resolve()
    path = (root / ds.stored_path).resolve()
    if not path.is_relative_to(root):  # defence in depth: stored_path is always ours
        raise NotFoundError(f"Data file for dataset {ds.id} is unavailable.")
    if not path.exists():
        raise NotFoundError(f"Data file for dataset {ds.id} is missing; please upload it again.")
    return path


@lru_cache(maxsize=8)
def _cached_frame(path: str, mtime: float) -> pd.DataFrame:
    return load_table(path, Path(path).read_bytes())


@lru_cache(maxsize=8)
def _cached_stats(path: str, mtime: float) -> dict[str, Any]:
    return analyze_frame(_cached_frame(path, mtime))


def _key(ds: Dataset) -> tuple[str, float]:
    path = _file_of(ds)
    return str(path), path.stat().st_mtime


def load_frame(ds: Dataset) -> pd.DataFrame:
    return _cached_frame(*_key(ds)).copy()


def get_stats(ds: Dataset) -> dict[str, Any]:
    return _cached_stats(*_key(ds))


# ------------------------------------------------------------------- CRUD ---
def create_dataset(db: Session, filename: str, data: bytes) -> tuple[Dataset, pd.DataFrame]:
    ftype = file_type_of(filename)
    df = load_table(filename, data)  # validates before anything is written
    relative = f"datasets/{uuid.uuid4().hex}.{ftype}"
    target = _dataset_dir() / Path(relative).name
    target.write_bytes(data)
    ds = Dataset(filename=filename[:255], stored_path=relative, row_count=len(df),
                 column_count=len(df.columns), columns=[str(c) for c in df.columns])
    db.add(ds)
    try:
        db.commit()
    except Exception:
        target.unlink(missing_ok=True)
        raise
    db.refresh(ds)
    return ds, df


def column_kinds(df: pd.DataFrame) -> dict[str, str]:
    return {str(c): column_kind(df[c]) for c in df.columns}


def list_datasets(db: Session, limit: int = 50, offset: int = 0) -> list[Dataset]:
    return list(db.scalars(select(Dataset).order_by(Dataset.id.desc()).limit(limit).offset(offset)))


def get_dataset(db: Session, dataset_id: int) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise NotFoundError(f"Dataset {dataset_id} not found.")
    return ds


def delete_dataset(db: Session, dataset_id: int) -> None:
    ds = get_dataset(db, dataset_id)
    try:
        _file_of(ds).unlink(missing_ok=True)
    except NotFoundError:
        pass  # file already gone: still remove the record
    except OSError:
        logger.warning("Could not delete data file for dataset %s", ds.id)
    db.delete(ds)
    db.commit()


# ---------------------------------------------------------------- queries ---
def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe rows: NaN -> null, timestamps -> ISO strings."""
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s"))


def preview(ds: Dataset, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    df = load_frame(ds)
    return {"total": len(df), "columns": [str(c) for c in df.columns],
            "rows": records(df.iloc[offset:offset + limit])}


def aggregate(ds: Dataset, group_by: str, metric: str | None = None, agg: Agg = "sum",
              period: Period = "month") -> dict[str, Any]:
    """Grouped totals for charts; a datetime ``group_by`` is bucketed by ``period``."""
    df = load_frame(ds)
    _require_columns(df, group_by, metric)
    if metric is None and agg != "count":
        raise ValidationFailedError("A metric column is required unless agg is 'count'.")
    if metric is not None and agg != "count" and not pd.api.types.is_numeric_dtype(df[metric]):
        raise ValidationFailedError(f"Column '{metric}' is not numeric; use agg=count.")

    is_time = pd.api.types.is_datetime64_any_dtype(df[group_by])
    keys = df[group_by].dt.to_period(_PERIOD_CODES[period]).astype(str) if is_time else df[group_by].astype(str)
    keys = keys.where(df[group_by].notna())
    grouped = df.groupby(keys, dropna=True)
    values = grouped.size() if agg == "count" else getattr(grouped[metric], agg)()
    values = values.sort_index() if is_time else values.sort_values(ascending=False)
    truncated = len(values) > MAX_GROUPS
    rows = [{"group": str(k), "value": num(v)} for k, v in values.head(MAX_GROUPS).items()]
    return {"group_by": group_by, "metric": metric, "agg": agg, "period": period if is_time else None,
            "groups": int(len(values)), "truncated": truncated, "rows": rows}


def _require_columns(df: pd.DataFrame, *names: str | None) -> None:
    missing = [n for n in names if n is not None and n not in df.columns]
    if missing:
        raise ValidationFailedError(f"Unknown column(s): {', '.join(missing)}.",
                                    details={"columns": [str(c) for c in df.columns]})


# --------------------------------------------------------------------- AI ---
def insights(db: Session, gateway: LLMGateway, dataset_id: int,
             question: str | None = None) -> tuple[AIResult, LLMResponse]:
    ds = get_dataset(db, dataset_id)
    summary = llm_summary(get_stats(ds))
    parsed, response = gateway.run_template(
        "analysis.insights",
        {"dataset_name": ds.filename, "stats_json": json.dumps(summary, ensure_ascii=False),
         "question": question or ""},
        feature="analysis", operation="insights", hints={"stats": summary},
        output_model=DatasetInsights,
    )
    output = {"dataset_id": ds.id, "question": question, **parsed.model_dump()}
    return record_result(db, "analysis", f"Insights: {ds.filename}", question or ds.filename, output), response
