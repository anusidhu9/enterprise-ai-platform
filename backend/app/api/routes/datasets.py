"""Data analysis: dataset upload, profiling, statistics, charts and AI insights."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_llm
from app.core.config import Settings, get_settings
from app.core.exceptions import FileTooLargeError
from app.db.database import get_db
from app.llm.gateway import LLMGateway
from app.schemas.api import (
    DatasetOut,
    DatasetUploadResponse,
    InsightsRequest,
    StructuredResponse,
    UsageInfo,
)
from app.services import datasets
from app.services.datasets import Agg, Period

router = APIRouter(prefix="/datasets", tags=["data analysis"])


@router.post("", response_model=DatasetUploadResponse, status_code=status.HTTP_201_CREATED,
             summary="Upload a CSV, TSV or Excel (.xlsx) file")
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db),
                 settings: Settings = Depends(get_settings)):
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    ds, df = datasets.create_dataset(db, file.filename or "upload.csv", data)
    return DatasetUploadResponse(dataset=DatasetOut.model_validate(ds), column_kinds=datasets.column_kinds(df))


@router.get("", response_model=list[DatasetOut], summary="List uploaded datasets")
def list_datasets(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                  db: Session = Depends(get_db)):
    return datasets.list_datasets(db, limit, offset)


@router.get("/{dataset_id}", response_model=DatasetOut, summary="One dataset")
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    return datasets.get_dataset(db, dataset_id)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a dataset and its stored file")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    datasets.delete_dataset(db, dataset_id)


@router.get("/{dataset_id}/preview", summary="Rows of the cleaned table")
def preview(dataset_id: int, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
            db: Session = Depends(get_db)) -> dict[str, Any]:
    return datasets.preview(datasets.get_dataset(db, dataset_id), limit, offset)


@router.get("/{dataset_id}/analysis",
            summary="Column profiles, correlations, trends, anomalies, segments and clusters")
def analysis(dataset_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    return datasets.get_stats(datasets.get_dataset(db, dataset_id))


@router.get("/{dataset_id}/aggregate", summary="Grouped totals for charts")
def aggregate(dataset_id: int, group_by: str = Query(..., max_length=200),
              metric: str | None = Query(None, max_length=200), agg: Agg = "sum",
              period: Period = "month", db: Session = Depends(get_db)) -> dict[str, Any]:
    return datasets.aggregate(datasets.get_dataset(db, dataset_id), group_by, metric, agg, period)


@router.post("/{dataset_id}/insights", response_model=StructuredResponse,
             summary="AI interpretation of the computed statistics, optionally focused on a question")
def insights(dataset_id: int, body: InsightsRequest | None = None, db: Session = Depends(get_db),
             llm: LLMGateway = Depends(get_llm)):
    result, response = datasets.insights(db, llm, dataset_id, body.question if body else None)
    return StructuredResponse(result_id=result.id, data=result.output, usage=UsageInfo.from_response(response))
