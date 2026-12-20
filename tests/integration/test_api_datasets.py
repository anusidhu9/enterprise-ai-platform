"""End-to-end data analysis tests (mock provider)."""

import pytest

pytestmark = pytest.mark.integration

API = "/api/v1"


def _upload(client, name, data):
    return client.post(f"{API}/datasets", files={"file": (name, data, "application/octet-stream")})


@pytest.fixture
def sales_id(client, sample_dir):
    resp = _upload(client, "sales_2025.csv", (sample_dir / "sales_2025.csv").read_bytes())
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset"]["id"]


def test_upload_reports_shape_and_column_kinds(client, sample_dir):
    body = _upload(client, "sales_2025.csv", (sample_dir / "sales_2025.csv").read_bytes()).json()
    assert body["dataset"]["row_count"] == 720 and body["dataset"]["column_count"] == 10
    kinds = body["column_kinds"]
    assert kinds["order_id"] == "identifier" and kinds["region"] == "categorical"
    assert kinds["unit_price"] == "numeric" and kinds["order_date"] == "datetime"


def test_file_is_stored_under_upload_dir_and_removed_on_delete(client, sales_id):
    from app.core.config import get_settings
    from app.db.database import session_factory
    from app.db.models import Dataset

    with session_factory()() as db:
        stored = get_settings().upload_dir / db.get(Dataset, sales_id).stored_path
    assert stored.exists() and stored.parent.name == "datasets" and "sales" not in stored.name

    assert client.delete(f"{API}/datasets/{sales_id}").status_code == 204
    assert not stored.exists()
    assert client.get(f"{API}/datasets/{sales_id}").status_code == 404


def test_list_and_preview(client, sales_id):
    assert client.get(f"{API}/datasets").json()[0]["id"] == sales_id
    page = client.get(f"{API}/datasets/{sales_id}/preview", params={"limit": 5, "offset": 10}).json()
    assert page["total"] == 720 and len(page["rows"]) == 5
    row = page["rows"][0]
    assert row["order_id"] == 10010 and isinstance(row["unit_price"], float)
    assert row["order_date"].startswith("2025-")  # ISO date string


def test_analysis(client, sales_id):
    stats = client.get(f"{API}/datasets/{sales_id}/analysis").json()
    assert stats["row_count"] == 720 and stats["anomalies"]["count"] == 3
    assert stats["trends"] and stats["time_series"][0]["points"]
    assert stats["segments"][0]["breakdown"]
    assert stats["missing"]["customer_satisfaction"] > 0


@pytest.mark.parametrize("params,check", [
    ({"group_by": "region", "metric": "revenue"}, lambda b: b["rows"][0]["group"] == "North"),
    ({"group_by": "order_date", "metric": "revenue", "period": "quarter"},
     lambda b: [r["group"] for r in b["rows"]] == ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]),
    ({"group_by": "product", "agg": "count"}, lambda b: sum(r["value"] for r in b["rows"]) == 720),
    ({"group_by": "channel", "metric": "customer_satisfaction", "agg": "mean"},
     lambda b: all(1 <= r["value"] <= 5 for r in b["rows"])),
])
def test_aggregate(client, sales_id, params, check):
    resp = client.get(f"{API}/datasets/{sales_id}/aggregate", params=params)
    assert resp.status_code == 200, resp.text
    assert check(resp.json())


@pytest.mark.parametrize("params,message", [
    ({"group_by": "nope", "metric": "revenue"}, "Unknown column"),
    ({"group_by": "region"}, "metric column is required"),
    ({"group_by": "region", "metric": "product"}, "not numeric"),
])
def test_aggregate_errors(client, sales_id, params, message):
    resp = client.get(f"{API}/datasets/{sales_id}/aggregate", params=params)
    assert resp.status_code == 422 and message in resp.json()["error"]["message"]


def test_insights_with_and_without_question(client, sales_id):
    plain = client.post(f"{API}/datasets/{sales_id}/insights")
    assert plain.status_code == 200, plain.text
    data = plain.json()["data"]
    assert data["headline"].startswith("Analysed 720 rows") and data["recommendations"]
    titles = " ".join(i["title"] for i in data["insights"])
    assert "Anomalies" in titles and "Trend in" in titles

    focused = client.post(f"{API}/datasets/{sales_id}/insights",
                          json={"question": "Which region drives revenue?"}).json()
    assert focused["data"]["question"] == "Which region drives revenue?"
    history = client.get(f"{API}/history", params={"feature": "analysis"}).json()
    assert history["total"] == 2


@pytest.mark.parametrize("name,data,status,code", [
    ("data.json", b"{}", 415, "unsupported_file"),
    ("empty.csv", b"", 422, "validation_failed"),
    ("fake.xlsx", b"hello", 415, "unsupported_file"),
])
def test_upload_rejections(client, name, data, status, code):
    resp = _upload(client, name, data)
    assert resp.status_code == status and resp.json()["error"]["code"] == code


def test_missing_file_is_reported_not_crashed(client, sales_id):
    from app.core.config import get_settings
    from app.db.database import session_factory
    from app.db.models import Dataset

    with session_factory()() as db:
        (get_settings().upload_dir / db.get(Dataset, sales_id).stored_path).unlink()
    resp = client.get(f"{API}/datasets/{sales_id}/analysis")
    assert resp.status_code == 404 and "upload it again" in resp.json()["error"]["message"]
    assert client.delete(f"{API}/datasets/{sales_id}").status_code == 204
