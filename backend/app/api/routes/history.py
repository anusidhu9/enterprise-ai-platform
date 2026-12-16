"""Activity feed of saved AI results."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.api import AIResultOut, Page
from app.services import history

router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=Page, summary="Recent AI results, newest first")
def list_results(feature: str | None = Query(None, max_length=50),
                 limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                 db: Session = Depends(get_db)):
    total, rows = history.list_results(db, feature, limit, offset)
    return Page(total=total, items=[AIResultOut.model_validate(r) for r in rows])


@router.get("/{result_id}", response_model=AIResultOut, summary="One saved result")
def get_result(result_id: int, db: Session = Depends(get_db)):
    return history.get_result(db, result_id)


@router.delete("/{result_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a saved result")
def delete_result(result_id: int, db: Session = Depends(get_db)):
    history.delete_result(db, result_id)
