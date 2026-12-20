"""LLM usage analytics over the ``llm_usage`` table.

Every model call, successful or not, is recorded by the gateway. This module
aggregates those rows for the analytics dashboard: totals, breakdowns by
feature / model / operation, a daily time series (with empty days filled in so
charts have no gaps), latency percentiles and recent failures.

Costs are estimates from the configured per-million-token prices; offline mock
calls cost nothing, and token counts the provider did not report are estimated
and flagged.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from sqlalchemy import Select, case, func, select
from sqlalchemy.orm import Session

from app.analysis.profile import num
from app.db.models import (
    AIResult,
    Conversation,
    Dataset,
    Document,
    LLMUsage,
    PromptTemplate,
    Workflow,
    WorkflowRun,
)

GROUPS = {"feature": (LLMUsage.feature,), "model": (LLMUsage.provider, LLMUsage.model),
          "operation": (LLMUsage.feature, LLMUsage.operation), "prompt": (LLMUsage.prompt_key,)}


def _since(days: int) -> datetime:
    return datetime.now(UTC).replace(tzinfo=None) - timedelta(days=days)


def _window(query: Select, days: int, feature: str | None) -> Select:
    query = query.where(LLMUsage.created_at >= _since(days))
    return query.where(LLMUsage.feature == feature) if feature else query


def _metrics() -> list:
    return [
        func.count(LLMUsage.id).label("calls"),
        func.sum(case((LLMUsage.success.is_(False), 1), else_=0)).label("errors"),
        func.coalesce(func.sum(LLMUsage.input_tokens), 0).label("input_tokens"),
        func.coalesce(func.sum(LLMUsage.output_tokens), 0).label("output_tokens"),
        func.coalesce(func.sum(LLMUsage.cost_usd), 0.0).label("cost_usd"),
        func.avg(case((LLMUsage.success.is_(True), LLMUsage.latency_ms))).label("avg_latency_ms"),
    ]


def _shape(row: Any) -> dict[str, Any]:
    calls, errors = int(row.calls or 0), int(row.errors or 0)
    return {
        "calls": calls, "errors": errors,
        "success_rate": num(100 * (calls - errors) / calls, 2) if calls else None,
        "input_tokens": int(row.input_tokens or 0), "output_tokens": int(row.output_tokens or 0),
        "total_tokens": int((row.input_tokens or 0) + (row.output_tokens or 0)),
        "cost_usd": num(row.cost_usd or 0.0, 6), "avg_latency_ms": num(row.avg_latency_ms, 1),
    }


def summary(db: Session, days: int = 30, feature: str | None = None) -> dict[str, Any]:
    totals = _shape(db.execute(_window(select(*_metrics()), days, feature)).one())
    latencies = sorted(db.scalars(_window(select(LLMUsage.latency_ms), days, feature)
                                  .where(LLMUsage.success.is_(True))))
    estimated = db.scalar(_window(select(func.count(LLMUsage.id)), days, feature)
                          .where(LLMUsage.tokens_estimated.is_(True))) or 0
    return {**totals, "days": days, "feature": feature,
            "p50_latency_ms": _percentile(latencies, 50), "p95_latency_ms": _percentile(latencies, 95),
            "estimated_token_calls": int(estimated)}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    rank = (len(values) - 1) * pct / 100  # linear interpolation, same as numpy's default
    lo, hi = int(rank), min(int(rank) + 1, len(values) - 1)
    return num(values[lo] + (values[hi] - values[lo]) * (rank - lo), 1)


def breakdown(db: Session, by: str, days: int = 30, feature: str | None = None) -> list[dict[str, Any]]:
    columns = GROUPS[by]
    query = _window(select(*columns, *_metrics()), days, feature).group_by(*columns)
    rows = [{**{c.key: getattr(r, c.key) for c in columns}, **_shape(r)} for r in db.execute(query)]
    return sorted(rows, key=lambda r: (-r["calls"], -r["total_tokens"]))


def timeseries(db: Session, days: int = 30, feature: str | None = None) -> list[dict[str, Any]]:
    day = func.date(LLMUsage.created_at).label("day")
    query = _window(select(day, *_metrics()), days, feature).group_by(day)
    found = {str(r.day): _shape(r) for r in db.execute(query)}
    today = datetime.now(UTC).date()
    empty = _shape(SimpleNamespace(calls=0, errors=0, input_tokens=0, output_tokens=0, cost_usd=0.0,
                                   avg_latency_ms=None))
    out = []
    for offset in range(days, -1, -1):
        d: date = today - timedelta(days=offset)
        out.append({"date": d.isoformat(), **found.get(d.isoformat(), empty)})
    return out


def recent_calls(db: Session, limit: int = 50, offset: int = 0, errors_only: bool = False,
                 feature: str | None = None) -> tuple[int, list[LLMUsage]]:
    query = select(LLMUsage)
    count = select(func.count(LLMUsage.id))
    if errors_only:
        query, count = query.where(LLMUsage.success.is_(False)), count.where(LLMUsage.success.is_(False))
    if feature:
        query, count = query.where(LLMUsage.feature == feature), count.where(LLMUsage.feature == feature)
    rows = db.scalars(query.order_by(LLMUsage.id.desc()).limit(limit).offset(offset)).all()
    return db.scalar(count) or 0, list(rows)


def overview(db: Session) -> dict[str, Any]:
    """Platform-wide counts for the home dashboard, plus the last 30 days of usage."""
    def count(model: Any, *where: Any) -> int:
        return int(db.scalar(select(func.count(model.id)).where(*where)) or 0)

    return {
        "conversations": count(Conversation),
        "documents": count(Document),
        "datasets": count(Dataset),
        "workflows": count(Workflow),
        "workflow_runs": count(WorkflowRun),
        "saved_results": count(AIResult),
        "prompt_templates": count(PromptTemplate),
        "custom_prompt_templates": count(PromptTemplate, PromptTemplate.is_builtin.is_(False)),
        "usage_30d": summary(db, 30),
    }
