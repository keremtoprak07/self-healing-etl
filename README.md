# self-healing-etl

Loads order CSVs, validates them, and when validation fails asks Claude to choose
repairs from a fixed set of operations (Claude by default, Groq optionally). No model-written code is run.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For API access, either sign in with the `ant` CLI (`ant auth login`) or put
`ANTHROPIC_API_KEY=...` in `.env`.

## Run

```bash
python -m src.generate_data     # synthetic files in data/raw
python -m src.pipeline --no-llm # validate only
python -m src.pipeline          # validate and repair (paid API calls)
pytest -q                       # no API calls
```

| Output | Contents |
|---|---|
| `data/clean/` | Rows that pass validation |
| `data/dlq/` | Original values of rejected rows, with `_reason` |
| `data/run_report.json` | Counts, and the operations applied or rejected per file |

## Groq

Put `GROQ_API_KEY=...` in `.env`, then:

```bash
python -m src.pipeline --provider groq
```

The default Groq model is `openai/gpt-oss-120b`. Pass `--model` to use another one.

With `--provider groq`, the data described below goes to Groq instead.

## How repair works

`src/schema.py` accepts only canonical values. On failure, `src/healer.py` sends
Claude the schema, column names, failure counts and up to 30 distinct bad values
per failure. Claude picks from `rename_column`, `parse_dates`, `parse_number`,
`map_values` and `normalize_text` (`src/repairs.py`), for at most two rounds.

- Values an operation cannot convert stay unchanged and are rejected.
- `03/04/2026` is rejected unless other values in the column show whether it is
  day-first or month-first.
- If the API call fails, the whole file goes to the dead-letter queue.

## Limits

- Bad values are sent to the API. Review this before using real customer data.
- A status mapping or column rename is Claude's judgment. Check `run_report.json`.
- Each file is loaded into memory.
