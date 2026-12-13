import pandas as pd
import pytest

from src.repairs import RepairPlan, apply_repairs


def run(column: str, values: list[str], **op):
    plan = RepairPlan(operations=[{"column": column, **op}], notes="")
    df, applied, rejected = apply_repairs(pd.DataFrame({column: values}), plan)
    return list(df[column]), applied, rejected


def dates(values, formats):
    return run("order_date", values, op="parse_dates", formats=formats)[0]


def test_ambiguous_date_without_proof_is_left_alone():
    assert dates(["03/04/2026"], ["%d/%m/%Y"]) == ["03/04/2026"]


def test_day_month_order_is_taken_from_the_column():
    assert dates(["25/01/2026", "03/04/2026"], ["%d/%m/%Y"]) == ["2026-01-25", "2026-04-03"]


def test_contradicting_evidence_keeps_ambiguous_dates():
    values = ["25/01/2026", "01/25/2026", "03/04/2026"]
    result = dates(values, ["%d/%m/%Y", "%m/%d/%Y"])
    assert result == ["2026-01-25", "2026-01-25", "03/04/2026"]


def test_number_parsing_respects_grouping():
    values, _, _ = run(
        "unit_price",
        ["$1,234.50", "$12,5", "free"],
        op="parse_number",
        remove=["$"],
        thousands_separator=",",
        decimal_separator=".",
    )
    assert values == ["1234.50", "$12,5", "free"]


def test_number_parsing_may_not_remove_signs():
    values, applied, rejected = run(
        "quantity",
        ["-2"],
        op="parse_number",
        remove=["-"],
        thousands_separator="",
        decimal_separator=".",
    )
    assert values == ["-2"] and not applied and rejected


def test_rename_cannot_overwrite_a_schema_column():
    plan = RepairPlan(
        operations=[{"op": "rename_column", "source": "quantity", "target": "unit_price"}],
        notes="",
    )
    df, applied, rejected = apply_repairs(pd.DataFrame({"quantity": ["1"]}), plan)
    assert list(df.columns) == ["quantity"] and not applied and rejected


@pytest.mark.parametrize(
    "options, expected",
    [({}, "delivered"), ({"strip": True}, "delivered"), ({"strip": False}, " delivered ")],
)
def test_normalize_text_strip_option(options, expected):
    values, _, _ = run("status", [" DELIVERED "], op="normalize_text", lowercase=True, **options)
    assert values == [expected]
