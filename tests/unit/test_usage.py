from datetime import UTC, datetime, timedelta

import pytest

from app.db.models import LLMUsage
from app.services import usage


def _now():
    return datetime.now(UTC).replace(tzinfo=None)


@pytest.fixture
def calls(db_session):
    rows = [
        # feature, model, op, in, out, latency, cost, success, days ago
        ("content", "claude-opus-5-5", "generate", 1000, 500, 100.0, 0.014, True, 0),
        ("content", "claude-opus-5-5", "rewrite", 400, 200, 300.0, 0.0056, True, 0),
        ("content", "claude-opus-5-5", "generate", 0, 0, 0.0, 0.0, False, 1),
        ("documents", "mock-local-nlp-1", "qa", 2000, 100, 200.0, 0.0, True, 2),
        ("documents", "mock-local-nlp-1", "qa", 50, 50, 400.0, 0.0, True, 40),  # outside 30 days
    ]
    for feature, model, op, i, o, lat, cost, ok, ago in rows:
        db_session.add(LLMUsage(feature=feature, provider="mock" if "mock" in model else "anthropic",
                                model=model, operation=op, input_tokens=i, output_tokens=o,
                                latency_ms=lat, cost_usd=cost, success=ok,
                                error=None if ok else "rate limited",
                                created_at=_now() - timedelta(days=ago, minutes=1)))
    db_session.commit()
    return db_session


def test_summary_totals_and_percentiles(calls):
    s = usage.summary(calls, 30)
    assert s["calls"] == 4 and s["errors"] == 1 and s["success_rate"] == 75.0
    assert s["input_tokens"] == 3400 and s["output_tokens"] == 800 and s["total_tokens"] == 4200
    assert s["cost_usd"] == pytest.approx(0.0196)
    assert s["avg_latency_ms"] == 200.0  # failed calls excluded from latency
    assert s["p50_latency_ms"] == 200.0 and s["p95_latency_ms"] == 290.0

    assert usage.summary(calls, 60)["calls"] == 5
    assert usage.summary(calls, 30, feature="documents")["calls"] == 1


def test_empty_summary(db_session):
    s = usage.summary(db_session, 7)
    assert s["calls"] == 0 and s["success_rate"] is None and s["p95_latency_ms"] is None


def test_breakdowns(calls):
    by_feature = usage.breakdown(calls, "feature", 30)
    assert [r["feature"] for r in by_feature] == ["content", "documents"]
    assert by_feature[0]["calls"] == 3 and by_feature[0]["errors"] == 1

    by_model = usage.breakdown(calls, "model", 30)
    assert {(r["provider"], r["model"]) for r in by_model} == {("anthropic", "claude-opus-5-5"),
                                                               ("mock", "mock-local-nlp-1")}
    ops = usage.breakdown(calls, "operation", 30, feature="content")
    assert {r["operation"]: r["calls"] for r in ops} == {"generate": 2, "rewrite": 1}


def test_timeseries_fills_empty_days(calls):
    series = usage.timeseries(calls, 7)
    assert len(series) == 8 and series[-1]["date"] == _now().date().isoformat()
    assert sum(d["calls"] for d in series) == 4
    assert all(d["calls"] == 0 and d["avg_latency_ms"] is None for d in series[:-3])


def test_recent_calls_filters(calls):
    total, rows = usage.recent_calls(calls, errors_only=True)
    assert total == 1 and rows[0].error == "rate limited"
    total, rows = usage.recent_calls(calls, limit=2, feature="content")
    assert total == 3 and len(rows) == 2 and rows[0].id > rows[1].id
