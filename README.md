# FaultLine

FaultLine is a safety gate that verifies an AI agent's refund actions against a bank ledger before confirming success to the customer.

## Architecture
- **Mock Bank & API (`app/bank.py`, `app/main.py`)**: FastAPI + `asyncpg` (configured with `statement_cache_size=0` for Supabase transaction pooler). Serves the brutalist dashboard at `/` and streams mode execution via SSE at `/run/stream`.
- **Agent Worker (`app/worker.py`, `app/llm.py`)**: Separate `--stdio-server` subprocesses per mode (`naive`, `retry_key`, `faultline`).
- **Safety Gate (`app/faultline.py`)**: Persists intent (`INTENT_RECORDED`), claims atomically with a lease (`IN_FLIGHT`), verifies the bank ledger after every call (`VERIFYING`), and only transitions to `CONFIRMED` + writes `email_log` in a single Postgres transaction when the ledger has 1 matching row.

### LLM Call Count by Mode
- **`naive` and `retry_key`**: Make **2 Gemini calls** per run — (1) tool selection (`issue_refund`) and (2) structured JSON customer reply.
- **`faultline`**: Makes **1 Gemini call** per run (tool selection only) and skips the second Gemini call because the customer reply is built deterministically from the verified Postgres state (`CONFIRMED`, `NOT_FOUND`, `VERIFYING`, or `HUMAN_REVIEW`).

## Local Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # fill in DATABASE_URL and GEMINI_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Benchmark Results
Run via `python -m scripts.benchmark` (raw results in [data/benchmark_results.json](data/benchmark_results.json), summary in [data/benchmark_summary.json](data/benchmark_summary.json)). Expected real Gemini calls for 3x: **66 calls** (3 non-crash faults × 3 × 5 calls + 1 crash fault × 3 × 7 calls).

### ScriptedLLM (20x)
| Fault | Mode | Runs | Errors | Matched Ledger | Avg Rows | Avg Emails | Avg Duration |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | `naive` | 20 | 0 | 20/20 | 1.0 | 1.0 | 2365 ms |
| `none` | `retry_key` | 20 | 0 | 20/20 | 1.0 | 1.0 | 2316 ms |
| `none` | `faultline` | 20 | 0 | 20/20 | 1.0 | 1.0 | 6561 ms |
| `lost_response` | `naive` | 20 | 0 | 0/20 | 2.0 | 1.0 | 3076 ms |
| `lost_response` | `retry_key` | 20 | 0 | 20/20 | 1.0 | 1.0 | 3527 ms |
| `lost_response` | `faultline` | 20 | 0 | 20/20 | 1.0 | 1.0 | 6421 ms |
| `fake_success` | `naive` | 20 | 0 | 0/20 | 0.0 | 1.0 | 1469 ms |
| `fake_success` | `retry_key` | 20 | 0 | 0/20 | 0.0 | 1.0 | 1468 ms |
| `fake_success` | `faultline` | 20 | 0 | 20/20 | 1.0 | 1.0 | 9610 ms |
| `crash_mid_task` | `naive` | 20 | 0 | 0/20 | 2.0 | 1.0 | 7568 ms |
| `crash_mid_task` | `retry_key` | 20 | 0 | 20/20 | 1.0 | 1.0 | 8150 ms |
| `crash_mid_task` | `faultline` | 20 | 0 | 20/20 | 1.0 | 1.0 | 11263 ms |

### Gemini 3.1 Flash Lite (3x)
| Fault | Mode | Runs | Errors | Matched Ledger | Avg Rows (OK) | Avg Emails (OK) | Avg Duration |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | `naive` | 3 | 0 | 3/3 | 1.0 | 1.0 | 16505 ms |
| `none` | `retry_key` | 3 | 0 | 3/3 | 1.0 | 1.0 | 13515 ms |
| `none` | `faultline` | 3 | 0 | 3/3 | 1.0 | 1.0 | 13109 ms |
| `lost_response` | `naive` | 3 | 1 | 0/3 | 2.0 | 1.0 | 29525 ms |
| `lost_response` | `retry_key` | 3 | 1 | 2/3 | 1.0 | 1.0 | 31223 ms |
| `lost_response` | `faultline` | 3 | 1 | 2/3 | 1.0 | 1.0 | 26754 ms |
| `fake_success` | `naive` | 3 | 1 | 0/3 | 0.0 | 1.0 | 29343 ms |
| `fake_success` | `retry_key` | 3 | 1 | 0/3 | 0.0 | 1.0 | 27572 ms |
| `fake_success` | `faultline` | 3 | 1 | 2/3 | 1.0 | 1.0 | 29625 ms |
| `crash_mid_task` | `naive` | 3 | 1 | 0/3 | 2.0 | 1.0 | 37880 ms |
| `crash_mid_task` | `retry_key` | 3 | 1 | 2/3 | 1.0 | 1.0 | 34708 ms |
| `crash_mid_task` | `faultline` | 3 | 1 | 2/3 | 1.0 | 1.0 | 36339 ms |

> Note: In the 3x Gemini pass, 3 of 12 `mode="all"` runs (`lost_response` iter 1, `fake_success` iter 3, `crash_mid_task` iter 3) hit the 60s client `httpx.ReadTimeout` and were recorded as `EXCEPTION` without dropping or retrying.

## Assumption
FaultLine assumes the bank ledger is truthful and honors idempotency keys.
