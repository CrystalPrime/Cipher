"""Post-answer checks that do not depend on the model being honest."""

from __future__ import annotations

import re
from decimal import Decimal

# Identifiers the model might be tempted to invent: ORD-000123, RET-000045, CUS-000009
_ID_RE = re.compile(r"\b(?:ORD|RET|CUS)-\d{6}\b")


def invented_ids(answer: str, seen_texts: list[str]) -> list[str]:
    """IDs that appear in the answer but in no tool result and not in the user's own message."""
    seen = set(_ID_RE.findall(" ".join(seen_texts)))
    return sorted(set(_ID_RE.findall(answer or "")) - seen)


# --------------------------------------------------------------------------- charts
CHART_MIN_ROWS, CHART_MAX_ROWS = 2, 30
_TIME_HINTS = ("MONTH", "DATE", "DAY", "WEEK", "YEAR", "PERIOD", "QUARTER")


def chart_from_result(cols: list[str], rows: list[tuple]) -> dict | None:
    """Turn a captured result into chart data, or None if it doesn't suit a chart.

    Rule: first column is the label, at least one other column is numeric, 2-30 rows.
    The model never sees or shapes this; the numbers come straight from the database.
    """
    if not cols or len(cols) < 2 or not (CHART_MIN_ROWS <= len(rows) <= CHART_MAX_ROWS):
        return None
    numeric = []
    for i in range(1, len(cols)):
        sample = next((r[i] for r in rows if r[i] is not None), None)
        if isinstance(sample, (int, float, Decimal)) and not isinstance(sample, bool):
            numeric.append(i)
    if not numeric:
        return None
    # don't plot a count next to a currency on one axis: keep columns within 20x of the first
    peak = [max((abs(float(r[i])) for r in rows if r[i] is not None), default=0.0) for i in numeric]
    numeric = [i for i, p in zip(numeric, peak) if peak[0] == 0 or p == 0 or 1 / 20 <= p / peak[0] <= 20]
    labels = [str(r[0])[:10] if hasattr(r[0], "isoformat") else str(r[0]) for r in rows]
    timeline = any(h in cols[0].upper() for h in _TIME_HINTS) or all(
        len(s) >= 7 and s[:4].isdigit() and s[4] == "-" for s in labels)
    return {
        "type": "line" if timeline else "bar",
        "labels": labels,
        "datasets": [{"label": cols[i], "data": [float(r[i]) if r[i] is not None else 0.0 for r in rows]}
                     for i in numeric[:3]],
    }
