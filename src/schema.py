"""Target schema: canonical casting plus a Pandera check with per-row failures."""

import re
from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa

STATUSES = ("pending", "shipped", "delivered", "cancelled")
COLUMNS = ("order_id", "customer_email", "order_date", "quantity", "unit_price", "status")

RULES = {
    "order_id": "non-empty text, unique within the file",
    "customer_email": "email address",
    "order_date": "date written as YYYY-MM-DD",
    "quantity": "integer greater than 0, digits only",
    "unit_price": "number >= 0 with '.' as decimal separator and no symbols or thousands separators",
    "status": "exactly one of: " + ", ".join(STATUSES),
}

EMAIL = r"[^@\s]+@[^@\s]+\.[^@\s]+"

# A value must already be in canonical form to be cast. Anything else becomes null
# and fails validation, so nothing is converted by guesswork.
_PATTERNS = {
    "order_id": r"\S+",
    "customer_email": EMAIL,
    "order_date": r"\d{4}-\d{2}-\d{2}",
    "quantity": r"-?\d{1,9}",
    "unit_price": r"-?\d{1,12}(\.\d+)?",
    "status": "|".join(STATUSES),
}

SCHEMA = pa.DataFrameSchema(
    {
        "order_id": pa.Column(str, unique=True, report_duplicates="exclude_first"),
        "customer_email": pa.Column(str),
        "order_date": pa.Column("datetime64[ns]"),
        "quantity": pa.Column("Int64", pa.Check.gt(0)),
        "unit_price": pa.Column(float, pa.Check.ge(0)),
        "status": pa.Column(str, pa.Check.isin(STATUSES)),
    },
    strict="filter",
)


@dataclass(frozen=True)
class Failure:
    column: str
    check: str
    value: str  # the value as it was before casting


def missing_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in COLUMNS if c not in df.columns]


def cast(df: pd.DataFrame) -> pd.DataFrame:
    """Turn an all-string frame into typed columns. Requires every schema column."""
    canonical = {
        c: df[c].where(df[c].str.fullmatch(_PATTERNS[c]).astype(bool), None) for c in COLUMNS
    }
    return pd.DataFrame(
        {
            "order_id": canonical["order_id"].astype("str"),
            "customer_email": canonical["customer_email"].astype("str"),
            "order_date": pd.to_datetime(
                canonical["order_date"], format="%Y-%m-%d", errors="coerce"
            ).astype("datetime64[ns]"),
            "quantity": pd.to_numeric(canonical["quantity"]).astype("Int64"),
            "unit_price": pd.to_numeric(canonical["unit_price"]).astype(float),
            "status": canonical["status"].astype("str"),
        },
        index=df.index,
    )


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, list[Failure]]]:
    """Return the typed frame and the failures for each bad row."""
    typed = cast(df)
    failures: dict[int, list[Failure]] = {}
    try:
        SCHEMA.validate(typed, lazy=True)
    except pa.errors.SchemaErrors as exc:
        for case in exc.failure_cases.itertuples():
            if pd.isna(case.index) or case.column not in COLUMNS:
                # A column-wide error here means the casting above is wrong.
                raise
            row = int(case.index)
            check = str(case.check)
            if check == "not_nullable":
                check = "missing or not in the expected format"
            failure = Failure(case.column, check, df.at[row, case.column])
            if failure not in failures.setdefault(row, []):
                failures[row].append(failure)
    return typed, failures
