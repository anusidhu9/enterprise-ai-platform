"""Dataset statistics: correlations, trends, anomalies, segments and clusters.

The numbers are computed here, deterministically; the LLM only *interprets*
them (prompt ``analysis.insights``). That keeps figures exact and reproducible
and means the analysis still works in offline mode.

Each detector is conservative so the insights do not report noise:

* correlations need |r| >= 0.5 over at least 10 complete rows;
* a trend needs >= 4 periods and a linear fit with R² >= 0.3 and a change of
  at least 5%; partial first/last periods are dropped so a half-finished month
  does not look like a collapse;
* a row is anomalous only if an Isolation Forest flags it *and* at least one of
  its values is extreme on its own (robust z-score > 3.5, on a log scale for
  skewed non-negative measures such as revenue);
* clusters are reported only when the best silhouette score is >= 0.25 and
  every cluster holds at least 5% of the rows.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from app.analysis.profile import columns_of_kind, num, profile_frame

MIN_CORRELATION = 0.5
MIN_TREND_R2 = 0.3
MIN_TREND_CHANGE_PCT = 5.0
MIN_SILHOUETTE = 0.25
MIN_CLUSTER_SHARE = 0.05
ROBUST_Z = 3.5
SAMPLE_ROWS = 20_000
SEED = 42
_MEAN_METRIC = re.compile(r"rate|ratio|pct|percent|price|margin|score|avg|average|age|rating|"
                          r"temperature|satisfaction|nps|discount", re.I)


def analyze_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Profile plus every detector; the full result served by the API."""
    profile = profile_frame(df)
    numeric = columns_of_kind(profile, "numeric")
    categorical = columns_of_kind(profile, "categorical", "boolean")
    dates = columns_of_kind(profile, "datetime")
    series, trends = time_trends(df, dates[0], numeric) if dates else ([], [])
    return {
        **profile,
        "top_correlations": correlations(df, numeric),
        "trends": trends,
        "time_series": series,
        "anomalies": anomalies(df, numeric),
        "segments": segments(df, categorical, numeric),
        "clusters": clusters(df, numeric),
    }


def llm_summary(stats: dict[str, Any]) -> dict[str, Any]:
    """Compact version for the prompt: no histograms or chart series."""
    columns = [{k: v for k, v in c.items() if k not in {"histogram", "dtype"}} for c in stats["columns"]]
    segs = [{**s, "breakdown": s["breakdown"][:5]} for s in stats["segments"]]
    anomalies_ = {k: v for k, v in stats["anomalies"].items() if k != "rows"}
    return {**{k: v for k, v in stats.items() if k not in {"columns", "time_series", "segments", "anomalies"}},
            "columns": columns, "segments": segs, "anomalies": anomalies_}


def aggregation_for(column: str, values: pd.Series) -> str:
    """Sum for additive measures (revenue, units), mean for rates, prices and scores."""
    non_null = values.dropna()
    if _MEAN_METRIC.search(column) or (not non_null.empty and non_null.between(0, 1).all()):
        return "mean"
    return "sum"


# ------------------------------------------------------------ correlations ---
def correlations(df: pd.DataFrame, numeric: list[str], limit: int = 5) -> list[dict[str, Any]]:
    if len(numeric) < 2:
        return []
    corr = df[numeric].corr(method="pearson", min_periods=10)
    found = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= MIN_CORRELATION:
                found.append({"a": a, "b": b, "correlation": num(r, 3),
                              "strength": "very strong" if abs(r) >= 0.8 else "strong"})
    return sorted(found, key=lambda x: -abs(x["correlation"]))[:limit]


# ------------------------------------------------------------------ trends ---
def _period(span_days: int) -> tuple[str, str]:
    if span_days >= 120:
        return "M", "months"
    if span_days >= 21:
        return "W", "weeks"
    return "D", "days"


def time_trends(df: pd.DataFrame, date_col: str, numeric: list[str],
                max_metrics: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dates = df[date_col]
    valid = dates.notna()
    if valid.sum() < 4 or not numeric:
        return [], []
    span = int((dates[valid].max() - dates[valid].min()).days)
    freq, unit = _period(span)
    periods = dates[valid].dt.to_period(freq)
    frame = df.loc[valid, numeric[:max_metrics]].assign(_period=periods.values)
    grouped = frame.groupby("_period", sort=True)
    counts = grouped.size()
    keep = counts.index
    if len(counts) >= 6:  # drop under-filled edge periods (partial months/weeks)
        median = counts.median()
        keep = [p for i, p in enumerate(counts.index)
                if not ((i == 0 or i == len(counts) - 1) and counts[p] < 0.5 * median)]

    series, trends = [], []
    for col in numeric[:max_metrics]:
        agg = aggregation_for(col, df[col])
        values = getattr(grouped[col], agg)().loc[keep]
        points = [{"period": str(p), "value": num(v)} for p, v in values.items()]
        series.append({"column": col, "agg": agg, "period": unit, "date_column": date_col, "points": points})
        trend = _fit(values.to_numpy(dtype=float))
        if trend is None:
            continue
        slope, r2, pct = trend
        if r2 >= MIN_TREND_R2 and abs(pct) >= MIN_TREND_CHANGE_PCT:
            trends.append({"column": col, "agg": agg, "direction": "increasing" if slope > 0 else "decreasing",
                           "over": f"{len(values)} {unit}", "pct_change": num(pct, 1), "r2": num(r2, 3),
                           "slope_per_period": num(slope)})
    trends.sort(key=lambda t: -t["r2"])
    return series, trends


def _fit(y: np.ndarray) -> tuple[float, float, float] | None:
    mask = ~np.isnan(y)
    y = y[mask]
    if len(y) < 4 or np.allclose(y, y[0]):
        return None
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res, ss_tot = float(((y - fitted) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    start, end = fitted[0], fitted[-1]  # fitted ends: robust to a noisy first/last point
    pct = (end - start) / abs(start) * 100 if start else 0.0
    return float(slope), float(r2), float(pct)


# --------------------------------------------------------------- anomalies ---
def anomalies(df: pd.DataFrame, numeric: list[str], max_rows: int = 10) -> dict[str, Any]:
    empty = {"count": 0, "pct": 0.0, "method": "isolation_forest+robust_z", "rows": []}
    if not numeric or len(df) < 50:
        return empty
    from sklearn.ensemble import IsolationForest

    data = df[numeric].astype(float)
    data = data.fillna(data.median())
    median = data.median()
    scaled = _log_skewed(data)  # a big order is not an anomaly just because revenue is right-skewed
    centre = scaled.median()
    mad = (scaled - centre).abs().median().replace(0, np.nan)
    robust_z = (0.6745 * (scaled - centre) / mad).abs().fillna(0)

    model = IsolationForest(n_estimators=100, contamination="auto", random_state=SEED)
    fit_on = data.sample(min(len(data), SAMPLE_ROWS), random_state=SEED)
    model.fit(fit_on.to_numpy())
    flagged = model.predict(data.to_numpy()) == -1
    extreme = robust_z.max(axis=1) > ROBUST_Z
    hits = data.index[flagged & extreme.to_numpy()]
    if len(hits) == 0:
        return empty

    scores = robust_z.loc[hits].max(axis=1).sort_values(ascending=False)
    rows = []
    for idx in scores.index[:max_rows]:
        col = robust_z.loc[idx].idxmax()
        rows.append({"row": int(idx), "column": col, "value": num(df.at[idx, col]),
                     "typical": num(median[col]), "robust_z": num(robust_z.at[idx, col], 2)})
    return {**empty, "count": int(len(hits)), "pct": num(100 * len(hits) / len(df), 2), "rows": rows}


def _log_skewed(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    for col in out.columns:
        values = out[col]
        if values.min() >= 0 and values.skew() > 1:
            out[col] = np.log1p(values)
    return out


# ---------------------------------------------------------------- segments ---
def segments(df: pd.DataFrame, dimensions: list[str], numeric: list[str],
             max_dims: int = 3, max_metrics: int = 2) -> list[dict[str, Any]]:
    dims = [d for d in dimensions if 2 <= df[d].nunique() <= 30][:max_dims]
    metrics = [m for m in numeric if aggregation_for(m, df[m]) == "sum"][:max_metrics]
    out = []
    for dim in dims:
        for metric in metrics:
            totals = df.groupby(df[dim].astype(str), dropna=True)[metric].sum().sort_values(ascending=False)
            grand = totals.sum()
            if grand <= 0 or len(totals) < 2:
                continue
            breakdown = [{"label": k, "value": num(v), "share": num(100 * v / grand, 2)}
                         for k, v in totals.head(10).items()]
            out.append({"dimension": dim, "metric": metric, "top": breakdown[0]["label"],
                        "top_share": breakdown[0]["share"], "groups": int(len(totals)),
                        "breakdown": breakdown})
    return sorted(out, key=lambda s: -s["top_share"])


# ---------------------------------------------------------------- clusters ---
def clusters(df: pd.DataFrame, numeric: list[str], max_k: int = 6) -> dict[str, Any] | None:
    if len(numeric) < 2 or len(df) < 30:
        return None
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    data = df[numeric].astype(float)
    data = data.fillna(data.median()).sample(min(len(df), SAMPLE_ROWS), random_state=SEED)
    if (data.std() == 0).all():
        return None
    scaled = StandardScaler().fit_transform(data)
    sample = min(len(scaled), 2000)
    best: tuple[float, int, Any] | None = None
    for k in range(2, min(max_k, len(data) - 1) + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled)
        sizes = np.bincount(model.labels_, minlength=k)
        if sizes.min() < max(MIN_CLUSTER_SHARE * len(data), 5):  # a cluster of outliers is not a segment
            continue
        score = silhouette_score(scaled, model.labels_, sample_size=sample, random_state=SEED)
        if best is None or score > best[0]:
            best = (float(score), k, model.labels_)
    if best is None or best[0] < MIN_SILHOUETTE:
        return None
    score, k, labels = best
    groups = data.assign(_cluster=labels).groupby("_cluster")
    profiles = [{"cluster": int(c), "size": int(len(g)),
                 "means": {col: num(g[col].mean()) for col in numeric[:8]}} for c, g in groups]
    return {"k": k, "silhouette": num(score, 3), "features": numeric,
            "profiles": sorted(profiles, key=lambda p: -p["size"])}
