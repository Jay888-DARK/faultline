# FaultLine

**Live Demo:** https://faultline-mqvh.onrender.com/

AI support agents routinely trust HTTP `200 OK` responses from payment or refund APIs. When a bank returns `200` without actually persisting the refund (`fake_success`), both a naive retry loop and an idempotency-key retry loop believe the refund succeeded—telling the customer their money is on the way and sending a confirmation email with **0 rows in the bank ledger** (`0/20` ledger-matched in 20x `ScriptedLLM` runs; `0/3` in 3x `Gemini 3.1 Flash Lite` runs).

**FaultLine** is a transactional safety gate that sits between the AI agent and the bank: it records intent in Postgres before calling the bank, verifies the bank ledger after every call (including `200`), and only confirms the refund and sends the customer email in a single database transaction when the ledger proves one matching row exists.

---

## Architecture

```text
+-------------------+        SSE / HTTP         +----------------------------------+
|  Brutalist Web UI | <-----------------------> |  FastAPI Server (app/main.py)    |
|  app/static/      |                           |  - GET / , GET /health           |
|  index.html       |                           |  - POST /run , GET /run/stream   |
+-------------------+                           |  - Per-IP limit & daily LLM cap  |
                                                |  - Mock Bank (/bank/refund,      |
                                                |    /bank/ledger/{order_id})      |
                                                +----------------+-----------------+
                                                                 |
                                       stdio JSON-lines (3 warm  |  respawns on
                                       separate worker processes)|  os._exit(1)
                                                                 v
+-------------------+       tool call           +----------------------------------+
| Gemini API        | <-----------------------> |  Agent Worker (app/worker.py)    |
| gemini-3.1-       |   (1 call in faultline,   |  - naive / retry_key / faultline |
| flash-lite        |    2 calls in baselines)  |  - Safety Gate (app/faultline.py)|
+-------------------+                           +----------------+-----------------+
                                                                 |
                                                                 | asyncpg (statement_cache_size=0)
                                                                 v
                                                +----------------------------------+
                                                |  Supabase Postgres               |
                                                |  - ledger (idempotency_key uniq) |
                                                |  - actions (lease & state)       |
                                                |  - email_log (faultline uniq)    |
                                                +----------------------------------+
```

### LLM Call Count by Mode
- **`naive` and `retry_key`**: Make **2 Gemini calls** per run — (1) tool selection (`issue_refund`) and (2) structured JSON customer reply.
- **`faultline`**: Makes **1 Gemini call** per run (tool selection only) and skips the second Gemini call because the customer reply is built deterministically from the verified Postgres state (`CONFIRMED`, `NOT_FOUND`, `VERIFYING`, or `HUMAN_REVIEW`).

---

## State Machine (`actions.state`)

All 6 states enforced by `sql/schema.sql`:

1. **`INTENT_RECORDED`**: Inserted before calling the bank (`business_key = refund:{run_id}:{order_id}`, `retry_count = 0`).
2. **`IN_FLIGHT`**: Claimed atomically via `UPDATE ... WHERE state IN ('INTENT_RECORDED', 'NOT_FOUND') AND retry_count < 3 RETURNING`, incrementing `retry_count` and setting `lease_until`.
3. **`VERIFYING`**: Set after every bank call (including HTTP `200`) before reading `GET /bank/ledger/{order_id}`. If the ledger read fails, the action **stays `VERIFYING`**.
4. **`CONFIRMED`**: Reached only when the ledger returns **1 row** matching `amount_minor` and `status = 'REFUNDED'`. Updates `actions.state = 'CONFIRMED'` and inserts into `email_log` in one Postgres transaction.
5. **`NOT_FOUND`**: Reached when the ledger returns `0` rows. Retries with the same `idempotency_key` up to 2 retries (`retry_count < 3`), then transitions to `HUMAN_REVIEW`.
6. **`HUMAN_REVIEW`**: Reached when retries are exhausted (`retry_count >= 3`) or the ledger returns anything else (e.g., wrong amount or >1 row).

**Crash Recovery (`crash_mid_task`)**: If a worker exits abnormally (`os._exit(1)`) after the bank call, the supervisor in `app/main.py` respawns the worker. For `faultline`, `recover_faultline_refund` claims expired leases (`state IN ('IN_FLIGHT', 'VERIFYING') AND lease_until < NOW()`), checks the bank ledger first, and either confirms + writes `email_log` transactionally or retries if `NOT_FOUND`. For `naive` and `retry_key`, the supervisor reruns the job once without the fault (simulating a standard job queue).

---

## Benchmark Results

Executed via `scripts/benchmark.py` (raw data in [data/benchmark_results.json](data/benchmark_results.json), summary in [data/benchmark_summary.json](data/benchmark_summary.json)).  
Expected real Gemini calls for 3x: **66 calls** (`3 non-crash faults × 3 × 5 calls = 45` + `1 crash fault × 3 × 7 calls = 21`).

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

### Latency & Timeout Notes
- **FaultLine is slower**: In `ScriptedLLM` (20x), `faultline` averages `6,421–11,263 ms` vs `1,468–8,150 ms` for `naive` and `retry_key`, because every `faultline` run writes Postgres state transitions (`INTENT_RECORDED` → `IN_FLIGHT` → `VERIFYING` → `CONFIRMED`), performs a bank ledger `GET` verification, and writes `actions` + `email_log` in a transaction. (In `Gemini 3.1 Flash Lite` `none`, `faultline` averaged `13,109 ms` vs `16,505 ms` / `13,515 ms` only because `faultline` skips the second Gemini call.)
- **60s Client Timeouts in Gemini (3x)**: `scripts/benchmark.py` uses a `60s` `httpx.Client` timeout per `mode="all"` request. Three of the 12 `mode="all"` runs (`lost_response` iter 1, `fake_success` iter 3, `crash_mid_task` iter 3) exceeded `60s` when Gemini API calls stalled and hit `10s` per-call timeouts with retries, triggering `httpx.ReadTimeout`. Per benchmark rules, failed runs were recorded as `EXCEPTION` without dropping or silently retrying.

---

## Limits & Assumptions
- **Ledger truthfulness & idempotency**: FaultLine assumes the bank ledger (`GET /bank/ledger/{order_id}`) is truthful and that the bank honors `idempotency_key` on `POST /bank/refund`.
- **Mock bank**: `app/bank.py` is a simulated bank backed by the `ledger` table in Supabase Postgres, not a real payment processor.
- **Tested fault scope**: Only `none`, `lost_response`, `fake_success`, and `crash_mid_task` were tested.
- **In-memory rate & daily caps**: `RATE_LIMIT_PER_MIN` and `MAX_DAILY_LLM_CALLS` are tracked in-memory per API process and reset on server restart.
- **Money representation**: All monetary amounts are stored and computed as integer minor units (`amount_minor`), formatted from each order's `currency` in `data/orders.json`.

---

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Set the environment variables in `.env` (see `.env.example`):
- `DATABASE_URL`: Supabase Postgres connection string (pooler uses `statement_cache_size=0`)
- `GEMINI_API_KEY`: Google Gemini API key
- `GEMINI_MODEL`: `gemini-3.1-flash-lite` (default)
- `RATE_LIMIT_PER_MIN`: `10` (default)
- `MAX_DAILY_LLM_CALLS`: `50` (default)

Apply `sql/schema.sql` to your Postgres database, then run:
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run tests:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Third-Party Libraries, Models & Tools
- **Libraries** (`requirements.txt`): `fastapi==0.170.1`, `uvicorn==0.58.0`, `asyncpg==0.32.0`, `python-dotenv==1.2.5`, `httpx==0.29.0`, `google-genai==3.12.0`, `pytest==9.2.0`, `pytest-asyncio==1.5.0`, plus `pydantic`.
- **Database**: Supabase Postgres.
- **LLM**: Google Gemini `gemini-3.1-flash-lite` via `google-genai` Interactions API.
- **AI Coding Tools Used**: Antigravity, Claude.
