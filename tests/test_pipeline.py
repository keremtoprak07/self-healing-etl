from types import SimpleNamespace

import pandas as pd
import pytest

from src.generate_data import ROWS, generate
from src.healer import ClaudeHealer, HealerError
from src.pipeline import run
from src.repairs import RepairPlan

# One plan covering every fault the generator introduces.
PLAN = RepairPlan(
    notes="test",
    operations=[
        {"op": "rename_column", "source": "email", "target": "customer_email"},
        {"op": "rename_column", "source": "qty", "target": "quantity"},
        {"op": "rename_column", "source": "price", "target": "unit_price"},
        {"op": "parse_dates", "column": "order_date", "formats": ["%d.%m.%Y", "%b %d, %Y"]},
        {
            "op": "parse_number",
            "column": "unit_price",
            "remove": ["$"],
            "thousands_separator": ",",
            "decimal_separator": ".",
        },
        {"op": "normalize_text", "column": "status", "lowercase": True},
        {
            "op": "map_values",
            "column": "status",
            "mappings": [
                {"from_value": "awaiting", "to_value": "pending"},
                {"from_value": "in transit", "to_value": "shipped"},
                {"from_value": "canceled", "to_value": "cancelled"},
            ],
        },
    ],
)


@pytest.fixture
def data_dir(tmp_path):
    generate(tmp_path)
    return tmp_path


def by_file(reports):
    return {r["file"].removesuffix(".csv"): r for r in reports}


def test_without_healing_only_good_rows_pass(data_dir):
    reports = by_file(run(data_dir, None))
    assert reports["orders_clean"]["clean"] == ROWS
    assert reports["orders_unfixable"]["dlq"] == 5
    assert reports["orders_prices"]["dlq"] == ROWS
    assert "missing required columns" in reports["orders_renamed"]["error"]
    assert all(r["clean"] + r["dlq"] == ROWS for r in reports.values())


def test_healing_fixes_format_faults_only(data_dir):
    before = {p.name: p.read_bytes() for p in (data_dir / "raw").iterdir()}
    reports = by_file(run(data_dir, lambda summary: PLAN))

    unfixable = reports.pop("orders_unfixable")
    assert (unfixable["clean"], unfixable["dlq"]) == (ROWS - 5, 5)
    assert all(r["clean"] == ROWS for r in reports.values())
    assert before == {p.name: p.read_bytes() for p in (data_dir / "raw").iterdir()}


def test_healer_failure_sends_the_file_to_the_dlq(data_dir):
    def broken(summary):
        raise HealerError("unavailable")

    reports = by_file(run(data_dir, broken))
    assert reports["orders_clean"]["clean"] == ROWS
    assert reports["orders_prices"]["dlq"] == ROWS
    dead = pd.read_csv(data_dir / "dlq" / "orders_prices.csv")
    assert dead["_reason"].str.contains("unavailable").all()


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unfinished_response_is_not_used(stop_reason):
    response = SimpleNamespace(stop_reason=stop_reason, parsed_output=PLAN)
    messages = SimpleNamespace(parse=lambda **kwargs: response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    with pytest.raises(HealerError):
        ClaudeHealer(client)({})
