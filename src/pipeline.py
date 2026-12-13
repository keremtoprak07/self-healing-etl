"""Load raw CSVs, validate, heal, and split rows into clean and dead-letter files."""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.healer import (
    GROQ_MODEL,
    MODEL,
    ClaudeHealer,
    GroqHealer,
    HealerError,
    build_summary,
)
from src.repairs import RepairPlan, apply_repairs
from src.schema import COLUMNS, missing_columns, validate

MAX_ROUNDS = 2
Healer = Callable[[dict], RepairPlan]


def _check(df: pd.DataFrame):
    missing = missing_columns(df)
    if missing:
        return missing, None, {}
    typed, failures = validate(df)
    return [], typed, failures


def process_file(path: Path, data_dir: Path, healer: Healer | None) -> dict:
    """Process one raw file. The raw file itself is never modified."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = raw.copy()
    report: dict = {"file": path.name, "rows": len(raw), "rounds": []}
    file_error = None

    missing, typed, failures = _check(df)
    while healer and (missing or failures) and len(report["rounds"]) < MAX_ROUNDS:
        try:
            plan = healer(build_summary(df, missing, failures))
        except HealerError as exc:
            file_error = f"healing failed: {exc}"
            break
        repaired, applied, rejected = apply_repairs(df, plan)
        report["rounds"].append({"applied": applied, "rejected": rejected, "notes": plan.notes})
        if repaired.equals(df) and list(repaired.columns) == list(df.columns):
            break
        df = repaired
        missing, typed, failures = _check(df)

    if missing and not file_error:
        file_error = f"missing required columns: {', '.join(missing)}"

    if file_error:
        clean = pd.DataFrame(columns=list(COLUMNS))
        dead = raw.assign(_reason=file_error)
        report["error"] = file_error
    else:
        bad = sorted(failures)
        clean = typed.drop(index=bad)
        dead = raw.loc[bad].assign(
            _reason=[
                "; ".join(f"{f.column}: {f.check}" for f in failures[row]) for row in bad
            ]
        )

    assert len(clean) + len(dead) == len(raw), "rows were lost or duplicated"

    for folder, frame in (("clean", clean), ("dlq", dead)):
        target = data_dir / folder / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False, date_format="%Y-%m-%d")

    report["clean"], report["dlq"] = len(clean), len(dead)
    return report


def run(data_dir: Path, healer: Healer | None) -> list[dict]:
    paths = sorted((data_dir / "raw").glob("*.csv"))
    reports = []
    for path in paths:
        try:
            report = process_file(path, data_dir, healer)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            report = {"file": path.name, "error": f"could not read file: {exc}"}
        reports.append(report)
    (data_dir / "run_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--no-llm", action="store_true", help="validate only, never call the API")
    parser.add_argument("--provider", choices=["anthropic", "groq"], default="anthropic")
    parser.add_argument("--model", help=f"default: {MODEL} (anthropic), {GROQ_MODEL} (groq)")
    args = parser.parse_args()

    load_dotenv()
    if args.no_llm:
        healer = None
    elif args.provider == "groq":
        healer = GroqHealer(model=args.model or GROQ_MODEL)
    else:
        healer = ClaudeHealer(model=args.model or MODEL)
    reports = run(args.data_dir, healer)
    if not reports:
        print(f"No CSV files in {args.data_dir / 'raw'}", file=sys.stderr)
        return 1

    for r in reports:
        counts = f"rows={r['rows']} clean={r['clean']} dlq={r['dlq']}" if "rows" in r else ""
        print(f"{r['file']:<28} {counts}")
        if "error" in r:
            print(f"    error: {r['error']}")
    print(f"Report: {args.data_dir / 'run_report.json'}")
    return 1 if any("error" in r for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
