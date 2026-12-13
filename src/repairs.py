"""The fixed set of repair operations Claude may choose from.

Every operation is deterministic. A value it cannot convert is left unchanged,
so it fails validation and ends up in the dead-letter queue.
"""

import re
from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from src.schema import COLUMNS, STATUSES

Column = Literal["order_id", "customer_email", "order_date", "quantity", "unit_price", "status"]
Status = Literal["pending", "shipped", "delivered", "cancelled"]


class RenameColumn(BaseModel):
    op: Literal["rename_column"]
    source: str = Field(description="Column present in the file")
    target: Column = Field(description="Missing schema column it corresponds to")


class ParseDates(BaseModel):
    op: Literal["parse_dates"]
    column: Literal["order_date"]
    formats: list[str] = Field(description="Python strptime formats found in the data")


class ParseNumber(BaseModel):
    op: Literal["parse_number"]
    column: Literal["quantity", "unit_price"]
    remove: list[str] = Field(description="Currency symbols, codes or units to delete")
    thousands_separator: Literal["", ",", ".", " "]
    decimal_separator: Literal[".", ","]


class ValueMapping(BaseModel):
    from_value: str
    to_value: Status


class MapValues(BaseModel):
    op: Literal["map_values"]
    column: Literal["status"]
    mappings: list[ValueMapping]


class NormalizeText(BaseModel):
    op: Literal["normalize_text"]
    column: Column
    lowercase: bool = Field(description="Only honoured for status and customer_email")
    strip: bool = Field(
        default=True,
        description=(
            "Remove leading and trailing whitespace. Applied in list order, so a later "
            "map_values does not need from_value entries that differ only by such spaces"
        ),
    )


Operation = RenameColumn | ParseDates | ParseNumber | MapValues | NormalizeText


class RepairPlan(BaseModel):
    operations: list[Operation]
    notes: str = Field(description="Short explanation, including what cannot be repaired")


# --- dates -----------------------------------------------------------------

_NUMERIC_DATE = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{4})")


def _day_month_orders(values: pd.Series) -> dict[str, str]:
    """For each separator, decide from the data whether dates are day or month first.

    "dmy" or "mdy" when some value proves it and none contradicts it; else absent.
    """
    proof: dict[str, set[str]] = {}
    for value in values:
        match = _NUMERIC_DATE.fullmatch(value.strip())
        if not match:
            continue
        first, sep, second = int(match[1]), match[2], int(match[3])
        if first > 12:
            proof.setdefault(sep, set()).add("dmy")
        if second > 12:
            proof.setdefault(sep, set()).add("mdy")
    return {sep: next(iter(seen)) for sep, seen in proof.items() if len(seen) == 1}


def _parse_date(value: str, formats: list[str], orders: dict[str, str]) -> str:
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text

    match = _NUMERIC_DATE.fullmatch(text)
    if match:
        sep = match[2]
        day_first, month_first = f"%d{sep}%m{sep}%Y", f"%m{sep}%d{sep}%Y"
        if not {day_first, month_first} & set(formats):
            return value
        # Without proof from the column, try both readings and require agreement.
        order = orders.get(sep)
        candidates = {"dmy": [day_first], "mdy": [month_first]}.get(order, [day_first, month_first])
    else:
        candidates = formats

    parsed = set()
    for fmt in candidates:
        try:
            parsed.add(datetime.strptime(text, fmt).strftime("%Y-%m-%d"))
        except (ValueError, re.error):
            pass
    return parsed.pop() if len(parsed) == 1 else value


# --- numbers ---------------------------------------------------------------


def _parse_number(value: str, op: ParseNumber) -> str:
    text = value.strip()
    # Longest first, so "USD" is removed before "US".
    for token in sorted(op.remove, key=len, reverse=True):
        text = text.replace(token, "")
    text = text.strip()

    whole = r"\d+"
    if op.thousands_separator:
        sep = re.escape(op.thousands_separator)
        whole = rf"(?:\d{{1,3}}(?:{sep}\d{{3}})+|\d+)"
    decimal = re.escape(op.decimal_separator)
    if not re.fullmatch(rf"-?{whole}(?:{decimal}\d+)?", text):
        return value

    if op.thousands_separator:
        text = text.replace(op.thousands_separator, "")
    return text.replace(op.decimal_separator, ".")


# --- application -----------------------------------------------------------


def _refusal_reason(df: pd.DataFrame, op: Operation) -> str | None:
    if isinstance(op, RenameColumn):
        if op.source not in df.columns:
            return f"no column named {op.source!r}"
        if op.source in COLUMNS:
            return f"{op.source!r} is already a schema column"
        if op.target in df.columns:
            return f"{op.target!r} already exists"
        return None
    if op.column not in df.columns:
        return f"no column named {op.column!r}"
    if isinstance(op, ParseNumber):
        if op.thousands_separator == op.decimal_separator:
            return "thousands and decimal separators are the same"
        # Removing digits, signs or separators would change the number itself.
        if any(not t.strip() or re.search(r"[\d\-+.,]", t) for t in op.remove):
            return "remove may not contain digits, signs or separators"
    return None


def apply_repairs(df: pd.DataFrame, plan: RepairPlan) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Apply a plan to an all-string frame.

    Returns (new frame, applied operations, rejected operations).
    """
    df = df.copy()
    applied: list[dict] = []
    rejected: list[dict] = []

    # Renames go first so later operations can refer to the new names.
    for op in sorted(plan.operations, key=lambda o: not isinstance(o, RenameColumn)):
        reason = _refusal_reason(df, op)
        if reason:
            rejected.append({**op.model_dump(), "reason": reason})
            continue

        if isinstance(op, RenameColumn):
            df = df.rename(columns={op.source: op.target})
        elif isinstance(op, ParseDates):
            orders = _day_month_orders(df[op.column])
            df[op.column] = df[op.column].map(lambda v: _parse_date(v, op.formats, orders))
        elif isinstance(op, ParseNumber):
            df[op.column] = df[op.column].map(lambda v: _parse_number(v, op))
        elif isinstance(op, MapValues):
            table = {m.from_value: m.to_value for m in op.mappings if m.to_value in STATUSES}
            df[op.column] = df[op.column].map(lambda v: table.get(v, v))
        elif isinstance(op, NormalizeText):
            if op.strip:
                df[op.column] = df[op.column].str.strip()
            if op.lowercase and op.column in ("status", "customer_email"):
                df[op.column] = df[op.column].str.lower()
        applied.append(op.model_dump())

    return df, applied, rejected
