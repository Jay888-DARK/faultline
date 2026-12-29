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

## Assumption
FaultLine assumes the bank ledger is truthful and honors idempotency keys.
