"""Per-column profiling.

Every column gets a *kind* that decides how the rest of the engine treats it:

* ``numeric``: measures (sums, means, correlations, clustering);
* ``identifier``: unique keys such as ``order_id``; excluded from statistics;
* ``categorical``: low-cardinality labels used as segment dimensions;
* ``datetime``: drives trend analysis;
* ``boolean`` and ``text`` (free text / high-cardinality labels).

All values returned are plain JSON types (no numpy scalars, no NaN).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

MAX_CATEGORIES = 50
TOP_VALUES = 10
HISTOGRAM_BINS = 10
_ID_NAME = re.compile(r"(^|[_\s])(id|key|code|number|no)$|^id[_\s]", re.I)


def num(value: Any, digits: int = 4) -> float | None:
    """JSON-safe float: numpy scalars converted, NaN/inf become None."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def column_kind(series: pd.Series) -> str:
    non_null = series.dropna()
    n, unique = len(non_null), non_null.nunique()
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        is_integer = n > 0 and bool((non_null % 1 == 0).all())
        if is_integer and n >= 20 and unique == n and _ID_NAME.search(str(series.name)):
            return "identifier"
        return "numeric"
    if n and unique == n and n >= 20:
        return "identifier" if _ID_NAME.search(str(series.name)) else "text"
    if unique <= MAX_CATEGORIES and (n < 20 or unique <= max(2, 0.5 * n)):
        return "categorical"
    return "text"


def profile_column(series: pd.Series) -> dict[str, Any]:
    kind = column_kind(series)
    total = len(series)
    missing = int(series.isna().sum())
    out: dict[str, Any] = {
        "name": str(series.name), "kind": kind, "dtype": str(series.dtype),
        "missing": missing, "missing_pct": num(100 * missing / total if total else 0, 2),
        "unique": int(series.nunique()),
    }
    non_null = series.dropna()
    if kind in {"numeric", "identifier"} and not non_null.empty:
        values = non_null.astype(float)
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        out.update(mean=num(values.mean()), std=num(values.std()), min=num(values.min()),
                   p25=num(q1), median=num(median), p75=num(q3), max=num(values.max()),
                   sum=num(values.sum()), outliers=outliers)
        if kind == "numeric":
            out["histogram"] = _histogram(values)
    elif kind == "datetime" and not non_null.empty:
        out.update(min=non_null.min().isoformat(), max=non_null.max().isoformat(),
                   span_days=int((non_null.max() - non_null.min()).days))
    elif not non_null.empty:
        counts = non_null.astype(str).value_counts().head(TOP_VALUES)
        out["top_values"] = [{"value": v, "count": int(c), "pct": num(100 * c / len(non_null), 2)}
                             for v, c in counts.items()]
    return out


def _histogram(values: pd.Series) -> dict[str, list]:
    if values.min() == values.max():
        return {"edges": [num(values.min()), num(values.max())], "counts": [int(len(values))]}
    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
    return {"edges": [num(e) for e in edges], "counts": [int(c) for c in counts]}


def profile_frame(df: pd.DataFrame) -> dict[str, Any]:
    columns = [profile_column(df[c]) for c in df.columns]
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells_pct": num(100 * df.isna().sum().sum() / df.size if df.size else 0, 2),
        "columns": columns,
        "missing": {c["name"]: c["missing_pct"] for c in columns},
    }


def columns_of_kind(profile: dict[str, Any], *kinds: str) -> list[str]:
    return [c["name"] for c in profile["columns"] if c["kind"] in kinds]
