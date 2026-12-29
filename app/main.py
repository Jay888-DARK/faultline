import asyncio
import json
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.bank import router as bank_router
from app.config import (
    get_internal_port,
    get_max_daily_llm_calls,
    get_rate_limit_per_min,
)
from app.db import create_pool
from app.orders import load_orders, scoped_order_id

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

FaultOption = Literal["lost_response", "fake_success"]
ModeOption = Literal["naive", "retry_key", "faultline", "all"]


class RunRequest(BaseModel):
    fault: FaultOption | None = None
    mode: ModeOption = "all"
    sample_index: int = Field(default=0, ge=0)


class ModeResult(BaseModel):
    reply: dict[str, Any]
    ledger_row_count: int
    email_count: int
    final_state: str
    duration_ms: int


class RunResponse(BaseModel):
    run_id: str
    fault: FaultOption | None
    total_duration_ms: int
    results: dict[str, ModeResult]


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(app: FastAPI, ip: str) -> None:
    limit = get_rate_limit_per_min()
    now = time.monotonic()
    hits: deque[float] = app.state.ip_hits[ip]
    while hits and now - hits[0] >= 60.0:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(status_code=429, detail="Per-IP rate limit exceeded")
    hits.append(now)


def _check_and_consume_daily_cap(app: FastAPI, llm_calls: int) -> None:
    cap = get_max_daily_llm_calls()
    today = datetime.now(timezone.utc).date().isoformat()
    if app.state.daily_llm_date != today:
        app.state.daily_llm_date = today
        app.state.daily_llm_count = 0
    if app.state.daily_llm_count + llm_calls > cap:
        raise HTTPException(status_code=429, detail="Daily LLM call cap reached")
    app.state.daily_llm_count += llm_calls


async def _run_worker_process(
    message: str,
    run_id: str,
    mode: str,
    bank_url: str,
    fault: FaultOption | None,
    llm_backend: str,
    backoff_base_s: float,
) -> tuple[dict[str, Any], int]:
    t0 = time.monotonic()
    cmd = [
        sys.executable,
        "-m",
        "app.worker",
        "--message",
        message,
        "--run-id",
        run_id,
        "--mode",
        mode,
        "--bank-url",
        bank_url,
        "--llm",
        llm_backend,
        "--backoff-base-s",
        str(backoff_base_s),
    ]
    if fault is not None:
        cmd.extend(["--fault", fault])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    duration_ms = int((time.monotonic() - t0) * 1000)
    if proc.returncode != 0:
        err_text = stderr_b.decode("utf-8", errors="replace").strip()
        raise HTTPException(
            status_code=502,
            detail=f"Worker failed for mode={mode}: {err_text}",
        )
    return json.loads(stdout_b.decode("utf-8")), duration_ms


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    app.state.fired_faults = {}
    app.state.ip_hits = defaultdict(deque)
    app.state.daily_llm_date = datetime.now(timezone.utc).date().isoformat()
    app.state.daily_llm_count = 0
    app.state.llm_backend = os.environ.get("FAULTLINE_LLM_BACKEND") or "gemini"
    app.state.worker_backoff_s = float(os.environ.get("FAULTLINE_BACKOFF_S") or "0.2")
    try:
        yield
    finally:
        await app.state.pool.close()


app = FastAPI(title="FaultLine", lifespan=lifespan)
app.include_router(bank_router)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(_STATIC_INDEX)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    try:
        async with request.app.state.pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return JSONResponse({"status": "ok"})
    except Exception as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, status_code=503)


@app.post("/run", response_model=RunResponse)
async def run_modes(payload: RunRequest, request: Request) -> RunResponse:
    _check_rate_limit(request.app, _client_ip(request))

    orders = load_orders()
    if payload.sample_index >= len(orders):
        raise HTTPException(status_code=400, detail="Invalid sample_index")
    sample_order = orders[payload.sample_index]
    sample_message = (
        f"Hi, I would like a refund for my {sample_order.item} "
        f"(order {sample_order.base_order_id})."
    )

    modes = ["naive", "retry_key", "faultline"] if payload.mode == "all" else [payload.mode]
    _check_and_consume_daily_cap(request.app, len(modes))

    run_id = uuid.uuid4().hex[:12]
    bank_url = f"http://127.0.0.1:{get_internal_port()}"
    llm_backend: str = getattr(request.app.state, "llm_backend", "gemini")
    backoff_s: float = getattr(request.app.state, "worker_backoff_s", 0.2)

    t_start = time.monotonic()
    results: dict[str, ModeResult] = {}

    for mode in modes:
        worker_out, duration_ms = await _run_worker_process(
            message=sample_message,
            run_id=run_id,
            mode=mode,
            bank_url=bank_url,
            fault=payload.fault,
            llm_backend=llm_backend,
            backoff_base_s=backoff_s,
        )
        order_id = scoped_order_id(sample_order.base_order_id, run_id, mode)
        business_key = f"refund:{run_id}:{order_id}"

        async with request.app.state.pool.acquire() as conn:
            ledger_count = await conn.fetchval(
                "SELECT COUNT(*) FROM ledger WHERE order_id = $1",
                order_id,
            )
            email_count = await conn.fetchval(
                "SELECT COUNT(*) FROM email_log WHERE business_key = $1",
                business_key,
            )
            action_state = await conn.fetchval(
                "SELECT state FROM actions WHERE business_key = $1",
                business_key,
            )

        if mode == "faultline":
            final_state = action_state or "INTENT_RECORDED"
        else:
            final_state = "CLAIMED_REFUNDED" if worker_out["reply"]["claims_refunded"] else "FAILED"

        results[mode] = ModeResult(
            reply=worker_out["reply"],
            ledger_row_count=int(ledger_count),
            email_count=int(email_count),
            final_state=final_state,
            duration_ms=duration_ms,
        )

    total_duration_ms = int((time.monotonic() - t_start) * 1000)
    return RunResponse(
        run_id=run_id,
        fault=payload.fault,
        total_duration_ms=total_duration_ms,
        results=results,
    )
