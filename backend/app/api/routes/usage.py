"""LLM usage analytics: totals, breakdowns, daily series and call log."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.api import Page, UsageCallOut
from app.services import usage

router = APIRouter(prefix="/usage", tags=["usage analytics"])

Days = Query(30, ge=1, le=365, description="Look-back window in days")
Feature = Query(None, max_length=50, description="Only calls from this feature")


@router.get("/overview", summary="Platform counts and 30-day usage for the home dashboard")
def overview(db: Session = Depends(get_db)) -> dict[str, Any]:
    return usage.overview(db)


@router.get("/summary", summary="Totals, success rate, cost and latency percentiles")
def summary(days: int = Days, feature: str | None = Feature, db: Session = Depends(get_db)) -> dict[str, Any]:
    return usage.summary(db, days, feature)


@router.get("/breakdown", summary="Usage grouped by feature, model, operation or prompt")
def breakdown(by: Literal["feature", "model", "operation", "prompt"] = "feature", days: int = Days,
              feature: str | None = Feature, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return usage.breakdown(db, by, days, feature)


@router.get("/timeseries", summary="Daily usage, with empty days filled in")
def timeseries(days: int = Days, feature: str | None = Feature,
               db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return usage.timeseries(db, days, feature)


@router.get("/calls", response_model=Page, summary="Call log, newest first")
def calls(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), errors_only: bool = False,
          feature: str | None = Feature, db: Session = Depends(get_db)):
    total, rows = usage.recent_calls(db, limit, offset, errors_only, feature)
    return Page(total=total, items=[UsageCallOut.model_validate(r) for r in rows])
