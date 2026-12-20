import io

import numpy as np
import pandas as pd
import pytest

from app.analysis.loader import load_table
from app.analysis.profile import column_kind, profile_frame
from app.analysis.stats import (
    aggregation_for,
    analyze_frame,
    anomalies,
    clusters,
    correlations,
    llm_summary,
    segments,
    time_trends,
)
from app.core.exceptions import UnsupportedFileError, ValidationFailedError

def csv_bytes(text: str) -> bytes:
    return text.encode("utf-8")


# ------------------------------------------------------------------ loader ---
def test_loader_cleans_business_formats():
    data = csv_bytes(
        "Order ID, Date ,Region,Amount,Discount,Paid,,Region\n"
        "1,2025-01-05,North,\"$1,200.00\",10%,yes,,N\n"
        "2,2025-02-10,South,(300),5%,no,,S\n"
        ",,,,,,,\n"
        "3,2025-03-15,North,\"$4,500.50\",0%,YES,,N\n"
    )
    df = load_table("orders.csv", data)
    assert list(df.columns) == ["Order ID", "Date", "Region", "Amount", "Discount", "Paid", "Region_2"]
    assert len(df) == 3  # blank row dropped, empty column dropped
    assert df["Amount"].tolist() == [1200.0, -300.0, 4500.5]  # currency + accounting negative
    assert df["Discount"].tolist() == pytest.approx([0.10, 0.05, 0.0])
    assert df["Paid"].tolist() == [True, False, True]
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])


def test_loader_sniffs_semicolons_and_cp1252():
    data = "Name;Score\nZoë;4\nRené;5\n".encode("cp1252")
    df = load_table("people.csv", data)
    assert df["Name"].tolist() == ["Zoë", "René"] and df["Score"].tolist() == [4, 5]


def test_loader_reads_tsv_and_xlsx():
    assert load_table("t.tsv", b"a\tb\n1\t2\n").to_dict("list") == {"a": [1], "b": [2]}
    buf = io.BytesIO()
    pd.DataFrame({"city": ["Oslo", "Lima"], "sales": [10, 20]}).to_excel(buf, index=False)
    df = load_table("book.xlsx", buf.getvalue())
    assert df.to_dict("list") == {"city": ["Oslo", "Lima"], "sales": [10, 20]}


def test_mostly_text_column_stays_text():
    df = load_table("x.csv", csv_bytes("code\nA1\nB2\n100\nC3\n"))
    assert df["code"].tolist() == ["A1", "B2", "100", "C3"]


@pytest.mark.parametrize("name,data,error,match", [
    ("x.json", b"{}", UnsupportedFileError, "Unsupported file type"),
    ("x.csv", b"", ValidationFailedError, "empty"),
    ("x.csv", b"a,b\n,\n", ValidationFailedError, "no data rows"),
    ("x.csv", b"\x00\x01binary", UnsupportedFileError, "binary"),
    ("x.xlsx", b"not a zip", UnsupportedFileError, "not a valid Excel"),
    ("x.xlsx", b"PK\x03\x04broken", UnsupportedFileError, "could not be read"),
])
def test_loader_rejections(name, data, error, match):
    with pytest.raises(error, match=match):
        load_table(name, data)


# ----------------------------------------------------------------- profile ---
def test_column_kinds():
    n = 40
    df = pd.DataFrame({
        "order_id": range(1000, 1000 + n),
        "amount": np.linspace(10, 50, n),
        "region": ["North", "South"] * (n // 2),
        "comment": [f"free text number {i}" for i in range(n)],
        "when": pd.date_range("2025-01-01", periods=n),
        "flag": [True, False] * (n // 2),
    })
    kinds = {c: column_kind(df[c]) for c in df.columns}
    assert kinds == {"order_id": "identifier", "amount": "numeric", "region": "categorical",
                     "comment": "text", "when": "datetime", "flag": "boolean"}


def test_profile_is_json_safe_and_counts_missing():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 4.0], "label": ["a", "a", None, "b"]})
    prof = profile_frame(df)
    x, label = prof["columns"]
    assert prof["missing"] == {"x": 25.0, "label": 25.0}
    assert x["mean"] == pytest.approx(2.6667, abs=1e-4) and x["histogram"]["counts"]
    assert label["top_values"][0] == {"value": "a", "count": 2, "pct": 66.67}


# ------------------------------------------------------------------- stats ---
def test_correlations_threshold():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(scale=0.1, size=200), "noise": rng.normal(size=200)})
    found = correlations(df, ["x", "y", "noise"])
    assert len(found) == 1 and found[0]["a"] == "x" and found[0]["b"] == "y"
    assert found[0]["strength"] == "very strong"


def test_trend_detection_ignores_partial_last_month():
    days = pd.date_range("2025-01-01", "2025-12-03", freq="D")  # December is only 3 days
    df = pd.DataFrame({"day": days, "sales": np.linspace(100, 300, len(days))})
    series, trends = time_trends(df, "day", ["sales"])
    assert trends[0]["direction"] == "increasing" and trends[0]["over"] == "11 months"
    assert [p["period"] for p in series[0]["points"]][-1] == "2025-11"


def test_flat_series_has_no_trend():
    df = pd.DataFrame({"day": pd.date_range("2025-01-01", periods=365), "sales": 100.0})
    assert time_trends(df, "day", ["sales"])[1] == []


def test_anomalies_find_injected_outliers_only():
    rng = np.random.default_rng(3)
    revenue = rng.lognormal(mean=8, sigma=0.6, size=500)  # skewed, like real revenue
    revenue[[10, 200]] = [revenue.max() * 60, revenue.max() * 80]
    df = pd.DataFrame({"revenue": revenue, "units": rng.poisson(5, 500)})
    result = anomalies(df, ["revenue", "units"])
    assert {r["row"] for r in result["rows"]} == {10, 200} and result["count"] == 2


def test_anomalies_need_enough_rows():
    assert anomalies(pd.DataFrame({"x": range(20)}), ["x"])["count"] == 0


def test_segments_use_additive_metrics():
    df = pd.DataFrame({"region": ["N", "N", "N", "S"], "revenue": [50.0, 30.0, 0.0, 20.0],
                       "price": [9.5, 9.0, 8.0, 7.0]})
    segs = segments(df, ["region"], ["revenue", "price"])
    assert len(segs) == 1 and segs[0]["metric"] == "revenue"
    assert segs[0]["top"] == "N" and segs[0]["top_share"] == 80.0
    assert aggregation_for("price", df["price"]) == "mean"


def test_clusters_found_in_separated_groups_but_not_for_single_outliers():
    rng = np.random.default_rng(1)
    groups = pd.DataFrame({"spend": np.r_[rng.normal(100, 10, 100), rng.normal(500, 20, 100)],
                           "visits": np.r_[rng.normal(5, 1, 100), rng.normal(20, 2, 100)]})
    found = clusters(groups, ["spend", "visits"])
    assert found["k"] == 2 and sorted(p["size"] for p in found["profiles"]) == [100, 100]

    one_blob = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    one_blob.loc[0] = [100, 100]
    assert clusters(one_blob, ["a", "b"]) is None


def test_full_analysis_on_sample_sales(sample_dir):
    df = load_table("sales_2025.csv", (sample_dir / "sales_2025.csv").read_bytes())
    stats = analyze_frame(df)
    kinds = {c["name"]: c["kind"] for c in stats["columns"]}
    assert kinds["order_id"] == "identifier" and kinds["order_date"] == "datetime"
    assert {t["column"] for t in stats["trends"]} >= {"revenue"}
    assert all(t["direction"] == "increasing" for t in stats["trends"])
    assert stats["anomalies"]["count"] == 3
    assert stats["segments"][0]["top_share"] > 40
    assert stats["top_correlations"][0]["a"] == "units" and stats["top_correlations"][0]["b"] == "revenue"

    compact = llm_summary(stats)
    assert "time_series" not in compact and "rows" not in compact["anomalies"]
    assert all("histogram" not in c for c in compact["columns"])
