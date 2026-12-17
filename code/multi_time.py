"""Conservative date filtering for multi-session supporting evidence only."""

import calendar
import re
from datetime import date


def date_interval(value):
    text = str(value or "").strip()
    match = re.search(r"\b(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?", text)
    if match:
        year, month, day = match.groups()
        year = int(year)
        month = int(month)
        try:
            if day:
                point = date(year, month, int(day))
                return point, point
            return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        except ValueError:
            return None
    months = {name: i for i, name in enumerate(calendar.month_name) if name}
    natural = re.search(r"\b(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b", text)
    if natural and natural[2].title() in months:
        try:
            point = date(int(natural[3]), months[natural[2].title()], int(natural[1]))
            return point, point
        except ValueError:
            return None
    year = re.fullmatch(r"(\d{4})", text)
    if year:
        try:
            return date(int(year[1]), 1, 1), date(int(year[1]), 12, 31)
        except ValueError:
            return None
    return None


def time_decision(fact, question, start=None, end=None):
    """Keep uncertain dates/roles for dialogue verification; prune explicit events only."""
    if not start and not end:
        return True, "no_date_constraint"
    if question:
        # Generated dates for relative expressions are hypotheses, not authoritative bounds.
        explicit = re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", question)
        if not explicit:
            return True, "relative_or_inferred_bounds_deferred"
    kind = str(fact.get("fact_type") or "").lower()
    if kind and kind not in {"event", "activity"}:
        return True, "supporting_fact_retained"
    current = date_interval(fact.get("normalized_time"))
    low = date_interval(start)
    high = date_interval(end)
    if current is None:
        return True, "unknown_date_retained"
    if (start and low is None) or (end and high is None):
        return True, "invalid_bound_deferred"
    keep = not ((low and current[1] < low[0]) or (high and current[0] > high[1]))
    return bool(keep), "overlapping_date_interval" if keep else "outside_explicit_event_interval"
