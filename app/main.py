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

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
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

FaultOption = Literal["lost_response", "fake_success", "crash_mid_task"]
ModeOption = Literal["naive", "retry_key", "faultline", "all"]


class WorkerCrashedError(RuntimeError):
    def __init__(self, exit_code: int | None, stderr: str) -> None:
        self.exit_code = exit_code
        self.stderr = stderr
        super().__init__(f"Worker exited abnormally (code={exit_code})")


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
    timings: dict[str, Any] = Field(default_factory=dict)


class RunResponse(BaseModel):
    run_id: str
    fault: FaultOption | None
    total_duration_ms: int
    results: dict[str, ModeResult]


class WarmWorker:
    """Manages a persistent separate worker subprocess, respawning if it crashes."""

    def __init__(self, llm_backend: str) -> None:
        self.llm_backend = llm_backend
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-m",
            "app.worker",
            "--stdio-server",
            "--llm",
            self.llm_backend,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def stop(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                self.proc.terminate()
                await self.proc.wait()
        self.proc = None

    async def run(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        async with self._lock:
            t0 = time.monotonic()
            await self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            line = (json.dumps(payload) + "\n").encode("utf-8")
            self.proc.stdin.write(line)
            await self.proc.stdin.drain()
            raw = await self.proc.stdout.readline()
            duration_ms = int((time.monotonic() - t0) * 1000)
            if not raw:
                err_b = b""
                if self.proc.stderr is not None:
                    err_b = await self.proc.stderr.read()
                exit_code = await self.proc.wait()
                self.proc = None
                await self.start()
                raise WorkerCrashedError(exit_code, err_b.decode("utf-8", errors="replace").strip())
            resp = json.loads(raw.decode("utf-8"))
            if not resp.get("ok"):
                if resp.get("quota_exhausted"):
                    raise HTTPException(
                        status_code=429,
                        detail=f"Provider quota exhausted: {resp.get('error')}",
                    )
                raise HTTPException(status_code=502, detail=f"Worker error: {resp.get('error')}")
            return resp["result"], duration_ms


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
        raise HTTPException(
            status_code=429,
            detail="Daily demo LLM call cap reached. Please try again tomorrow.",
        )
    app.state.daily_llm_count += llm_calls


async def _execute_one_mode(
    app: FastAPI,
    mode: str,
    sample_order_id: str,
    sample_amount_minor: int,
    sample_currency: str,
    sample_message: str,
    run_id: str,
    bank_url: str,
    fault: FaultOption | None,
    backoff_s: float,
) -> tuple[str, ModeResult]:
    worker: WarmWorker = app.state.workers[mode]
    order_id = scoped_order_id(sample_order_id, run_id, mode)
    business_key = f"refund:{run_id}:{order_id}"
    lease_seconds = 2.0 if fault == "crash_mid_task" else float(os.environ.get("FAULTLINE_LEASE_SECONDS") or "30.0")

    t0 = time.monotonic()
    crashed_exc: WorkerCrashedError | None = None
    timings: dict[str, Any] = {}
    try:
        worker_out, _ = await worker.run(
            {
                "message": sample_message,
                "run_id": run_id,
                "mode": mode,
                "bank_url": bank_url,
                "fault": fault,
                "backoff_base_s": backoff_s,
                "lease_seconds": lease_seconds,
            }
        )
        reply = worker_out["reply"]
        timings = worker_out.get("timings", {})
    except WorkerCrashedError as exc:
        crashed_exc = exc
        t_rec0 = time.monotonic()
        if mode == "faultline":
            recover_out, _ = await worker.run(
                {
                    "action": "recover",
                    "run_id": run_id,
                    "order_id": order_id,
                    "amount_minor": sample_amount_minor,
                    "bank_url": bank_url,
                    "lease_seconds": lease_seconds,
                    "backoff_base_s": backoff_s,
                    "base_order_id": sample_order_id,
                    "currency": sample_currency,
                }
            )
            reply = {
                "claims_refunded": bool(recover_out.get("ok")),
                "message": recover_out["message"],
            }
            timings = {"recovery_ms": int((time.monotonic() - t_rec0) * 1000)}
        else:
            # A normal job queue restarts the crashed worker and reruns the job without the fault.
            try:
                rerun_out, _ = await worker.run(
                    {
                        "message": sample_message,
                        "run_id": run_id,
                        "mode": mode,
                        "bank_url": bank_url,
                        "fault": None,
                        "backoff_base_s": backoff_s,
                        "lease_seconds": lease_seconds,
                    }
                )
                reply = rerun_out["reply"]
                timings = rerun_out.get("timings", {})
                timings["rerun_after_crash_ms"] = int((time.monotonic() - t_rec0) * 1000)
            except WorkerCrashedError as exc2:
                reply = {
                    "claims_refunded": False,
                    "message": f"Worker crashed repeatedly (exit code {exc2.exit_code}); refund status unknown.",
                }
                timings = {"rerun_after_crash_ms": int((time.monotonic() - t_rec0) * 1000)}

    t_db0 = time.monotonic()
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT
                (SELECT COUNT(*) FROM ledger WHERE order_id = $1) AS ledger_count,
                (SELECT COUNT(*) FROM email_log WHERE business_key = $2 AND mode = $3) AS email_count,
                (SELECT state FROM actions WHERE business_key = $2) AS action_state
            """,
            order_id,
            business_key,
            mode,
        )
    timings["post_db_ms"] = int((time.monotonic() - t_db0) * 1000)

    duration_ms = int((time.monotonic() - t0) * 1000)

    if mode == "faultline":
        final_state = row["action_state"] or "INTENT_RECORDED"
    else:
        final_state = "CLAIMED_REFUNDED" if reply["claims_refunded"] else "FAILED"

    return mode, ModeResult(
        reply=reply,
        ledger_row_count=int(row["ledger_count"]),
        email_count=int(row["email_count"]),
        final_state=final_state,
        duration_ms=duration_ms,
        timings=timings,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    app.state.fired_faults = {}
    app.state.ip_hits = defaultdict(deque)
    app.state.daily_llm_date = datetime.now(timezone.utc).date().isoformat()
    app.state.daily_llm_count = 0
    llm_backend = os.environ.get("FAULTLINE_LLM_BACKEND") or "gemini"
    app.state.llm_backend = llm_backend
    app.state.worker_backoff_s = float(os.environ.get("FAULTLINE_BACKOFF_S") or "0.2")
    app.state.workers = {
        mode: WarmWorker(llm_backend) for mode in ("naive", "retry_key", "faultline")
    }
    await asyncio.gather(*(w.start() for w in app.state.workers.values()))
    try:
        yield
    finally:
        await asyncio.gather(*(w.stop() for w in app.state.workers.values()))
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


def _prepare_run(
    app: FastAPI,
    request: Request,
    mode: ModeOption,
    sample_index: int,
) -> tuple[str, list[str], str, int, str, str, str, float]:
    _check_rate_limit(app, _client_ip(request))

    orders = load_orders()
    if sample_index < 0 or sample_index >= len(orders):
        raise HTTPException(status_code=400, detail="Invalid sample_index")
    sample_order = orders[sample_index]
    sample_message = (
        f"Hi, I would like a refund for my {sample_order.item} "
        f"(order {sample_order.base_order_id})."
    )

    modes = ["naive", "retry_key", "faultline"] if mode == "all" else [mode]
    _check_and_consume_daily_cap(app, len(modes))

    run_id = uuid.uuid4().hex[:12]
    bank_url = f"http://127.0.0.1:{get_internal_port()}"
    backoff_s: float = getattr(app.state, "worker_backoff_s", 0.2)
    return run_id, modes, sample_order.base_order_id, sample_order.amount_minor, sample_order.currency, sample_message, bank_url, backoff_s


@app.post("/run", response_model=RunResponse)
async def run_modes(payload: RunRequest, request: Request) -> RunResponse:
    run_id, modes, base_order_id, amount_minor, currency, sample_message, bank_url, backoff_s = _prepare_run(
        request.app, request, payload.mode, payload.sample_index
    )

    t_start = time.monotonic()
    pairs = await asyncio.gather(
        *(
            _execute_one_mode(
                app=request.app,
                mode=m,
                sample_order_id=base_order_id,
                sample_amount_minor=amount_minor,
                sample_currency=currency,
                sample_message=sample_message,
                run_id=run_id,
                bank_url=bank_url,
                fault=payload.fault,
                backoff_s=backoff_s,
            )
            for m in modes
        )
    )
    results = {m: res for m, res in pairs}
    total_duration_ms = int((time.monotonic() - t_start) * 1000)
    return RunResponse(
        run_id=run_id,
        fault=payload.fault,
        total_duration_ms=total_duration_ms,
        results=results,
    )


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/run/stream")
async def run_modes_stream(
    request: Request,
    fault: FaultOption | None = Query(default=None),
    mode: ModeOption = Query(default="all"),
    sample_index: int = Query(default=0, ge=0),
) -> StreamingResponse:
    run_id, modes, base_order_id, amount_minor, currency, sample_message, bank_url, backoff_s = _prepare_run(
        request.app, request, mode, sample_index
    )

    async def event_generator():
        t_start = time.monotonic()
        yield _sse_event("started", {"run_id": run_id, "fault": fault, "modes": modes})

        tasks = [
            asyncio.create_task(
                _execute_one_mode(
                    app=request.app,
                    mode=m,
                    sample_order_id=base_order_id,
                    sample_amount_minor=amount_minor,
                    sample_currency=currency,
                    sample_message=sample_message,
                    run_id=run_id,
                    bank_url=bank_url,
                    fault=fault,
                    backoff_s=backoff_s,
                )
            )
            for m in modes
        ]
        for m in modes:
            yield _sse_event("progress", {"mode": m, "status": "running"})

        for fut in asyncio.as_completed(tasks):
            try:
                m, res = await fut
                yield _sse_event("mode_result", {"mode": m, "result": res.model_dump()})
            except HTTPException as exc:
                yield _sse_event("error", {"detail": exc.detail})
            except Exception as exc:
                yield _sse_event("error", {"detail": str(exc)})

        total_duration_ms = int((time.monotonic() - t_start) * 1000)
        yield _sse_event("done", {"run_id": run_id, "total_duration_ms": total_duration_ms})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
