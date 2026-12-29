# FaultLine Project Rules

## Project Overview
FaultLine is a safety gate that verifies an AI agent's refunds against a bank ledger.

## Tech Stack
- Python 3.11+
- FastAPI
- `asyncpg`
- Supabase Postgres
- One LLM with tool calling
- One static HTML page served by FastAPI

## Mandatory Rules
- **All code is new.**
- **No secrets in code or Git:** Use `.env` (gitignored) and `.env.example` (committed).
- **Money is integer minor units:** Always represent and calculate monetary amounts as integer minor units (e.g., cents), never floats.
- **Never invent test results:** Only report exact observed test outputs.
- **Small, verified increments:** Make small changes, run tests after each change, and show the test output.
- **Ask before changes:** Always ask for approval before adding a dependency or changing the database schema.
