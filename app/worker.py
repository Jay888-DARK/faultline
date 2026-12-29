import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, Literal

import asyncpg
import httpx

from app.db import create_pool
from app.faultline import fixed_pending_message, recover_faultline_refund, run_faultline_refund
from app.llm import AgentReply, GeminiLLM, LLMClient, LLMQuotaExceededError, ScriptedLLM
from app.orders import get_order, load_orders, scoped_order_id

WorkerMode = Literal["naive", "retry_key", "faultline"]
FaultType = Literal["lost_response", "fake_success", "crash_mid_task"]


def call_bank_refund_with_retries(
    bank_url: str,
    order_id: str,
    amount_minor: int,
    run_id: str,
    mode: Literal["naive", "retry_key"],
    fault: FaultType | None = None,
    max_retries: int = 2,
    backoff_base_s: float = 0.2,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call POST /bank/refund with up to max_retries retries. Both modes trust HTTP 200."""
    idempotency_key = f"refund:{run_id}:{order_id}" if mode == "retry_key" else None
    bank_fault = fault if fault in ("lost_response", "fake_success") else None
    payload: dict[str, Any] = {
        "order_id": order_id,
        "amount_minor": amount_minor,
        "idempotency_key": idempotency_key,
        "run_id": run_id,
        "fault": bank_fault,
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(base_url=bank_url, timeout=10.0)
    try:
        last_error = "unknown error"
        for attempt in range(max_retries + 1):
            try:
                resp = client.post("/bank/refund", json=payload)
                if fault == "crash_mid_task":
                    os._exit(1)
                if resp.status_code == 200:
                    return {
                        "ok": True,
                        "attempts": attempt + 1,
                        "order_id": order_id,
                        "amount_minor": amount_minor,
                        "bank_response": resp.json(),
                    }
                last_error = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last_error = str(exc)

            if attempt < max_retries and backoff_base_s > 0:
                time.sleep(backoff_base_s * (2**attempt))

        return {
            "ok": False,
            "attempts": max_retries + 1,
            "order_id": order_id,
            "amount_minor": amount_minor,
            "error": last_error,
        }
    finally:
        if owns_client:
            client.close()


async def _write_non_faultline_email(
    run_id: str,
    mode: str,
    business_key: str,
    body: str,
    pool: asyncpg.Pool | None = None,
) -> None:
    owns_pool = pool is None
    db_pool = pool or await create_pool()
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO email_log (run_id, mode, business_key, body)
                VALUES ($1, $2, $3, $4)
                """,
                run_id,
                mode,
                business_key,
                body,
            )
    finally:
        if owns_pool:
            await db_pool.close()


async def run_worker_async(
    customer_message: str,
    run_id: str,
    mode: WorkerMode,
    bank_url: str,
    llm: LLMClient,
    fault: FaultType | None = None,
    backoff_base_s: float = 0.2,
    lease_seconds: float = 30.0,
    http_client: httpx.Client | None = None,
    async_http_client: httpx.AsyncClient | None = None,
    db_pool: asyncpg.Pool | None = None,
) -> dict[str, Any]:
    """Run the refund agent worker for one customer message, run_id, and mode."""
    orders = load_orders()
    tool_calls: list[dict[str, Any]] = []
    tool_duration_ms = 0
    loop = asyncio.get_running_loop()

    def refund_tool(base_order_id: str) -> dict[str, Any]:
        nonlocal tool_duration_ms
        t_tool0 = time.monotonic()
        order = get_order(base_order_id)
        unique_order_id = scoped_order_id(order.base_order_id, run_id, mode)
        if mode == "faultline":
            fut = asyncio.run_coroutine_threadsafe(
                run_faultline_refund(
                    bank_url=bank_url,
                    run_id=run_id,
                    order_id=unique_order_id,
                    amount_minor=order.amount_minor,
                    fault=fault,
                    lease_seconds=lease_seconds,
                    backoff_base_s=backoff_base_s,
                    pool=db_pool,
                    http_client=async_http_client,
                    base_order_id=order.base_order_id,
                    currency=order.currency,
                ),
                loop,
            )
            result = fut.result()
        else:
            result = call_bank_refund_with_retries(
                bank_url=bank_url,
                order_id=unique_order_id,
                amount_minor=order.amount_minor,
                run_id=run_id,
                mode=mode,
                fault=fault,
                max_retries=2,
                backoff_base_s=backoff_base_s,
                http_client=http_client,
            )
        tool_duration_ms += int((time.monotonic() - t_tool0) * 1000)
        result["unique_order_id"] = unique_order_id
        tool_calls.append(result)
        return result

    # Run synchronous LLM call in a thread so the event loop stays free for DB/HTTP coroutines.
    t_llm0 = time.monotonic()
    reply: AgentReply = await asyncio.to_thread(
        llm.run_refund_agent,
        customer_message,
        orders,
        refund_tool,
        mode == "faultline",
    )
    total_llm_thread_ms = int((time.monotonic() - t_llm0) * 1000)
    gemini_calls_ms = list(getattr(llm, "last_call_timings_ms", []))

    if mode == "faultline":
        state = tool_calls[-1]["state"] if tool_calls else "INTENT_RECORDED"
        if state != "CONFIRMED":
            reply = AgentReply(
                claims_refunded=False,
                message=fixed_pending_message(state),
            )
    elif reply.claims_refunded and tool_calls:
        unique_order_id = tool_calls[-1]["unique_order_id"]
        business_key = f"refund:{run_id}:{unique_order_id}"
        await _write_non_faultline_email(
            run_id=run_id,
            mode=mode,
            business_key=business_key,
            body=reply.message,
            pool=db_pool,
        )

    return {
        "run_id": run_id,
        "mode": mode,
        "reply": reply.model_dump(),
        "tool_calls": tool_calls,
        "timings": {
            "gemini_calls_ms": gemini_calls_ms,
            "tool_ms": tool_duration_ms,
            "agent_total_ms": total_llm_thread_ms,
        },
    }


def run_worker(
    customer_message: str,
    run_id: str,
    mode: WorkerMode,
    bank_url: str,
    llm: LLMClient,
    fault: FaultType | None = None,
    backoff_base_s: float = 0.2,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Synchronous entry point for one-shot CLI invocations and tests."""
    return asyncio.run(
        run_worker_async(
            customer_message=customer_message,
            run_id=run_id,
            mode=mode,
            bank_url=bank_url,
            llm=llm,
            fault=fault,
            backoff_base_s=backoff_base_s,
            http_client=http_client,
        )
    )


async def _stdio_server_loop(llm_backend: str) -> None:
    """Long-lived worker process reading JSON-line tasks from stdin and writing results to stdout."""
    llm: LLMClient = ScriptedLLM() if llm_backend == "scripted" else GeminiLLM()
    db_pool = await create_pool()
    sync_http = httpx.Client(timeout=10.0)
    async_http = httpx.AsyncClient(timeout=10.0)
    try:
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                bank_url = req["bank_url"]
                # Ensure base_url is set per request if needed
                sync_http.base_url = bank_url
                async_http.base_url = bank_url
                if req.get("action") == "recover":
                    out = await recover_faultline_refund(
                        bank_url=bank_url,
                        run_id=req["run_id"],
                        order_id=req["order_id"],
                        amount_minor=int(req["amount_minor"]),
                        lease_seconds=float(req.get("lease_seconds", 2.0)),
                        backoff_base_s=float(req.get("backoff_base_s", 0.2)),
                        pool=db_pool,
                        http_client=async_http,
                        base_order_id=req.get("base_order_id"),
                        currency=req.get("currency"),
                    )
                else:
                    out = await run_worker_async(
                        customer_message=req["message"],
                        run_id=req["run_id"],
                        mode=req["mode"],
                        bank_url=bank_url,
                        llm=llm,
                        fault=req.get("fault"),
                        backoff_base_s=float(req.get("backoff_base_s", 0.2)),
                        lease_seconds=float(req.get("lease_seconds", 30.0)),
                        http_client=sync_http,
                        async_http_client=async_http,
                        db_pool=db_pool,
                    )
                resp = {"ok": True, "result": out}
            except LLMQuotaExceededError as exc:
                resp = {"ok": False, "quota_exhausted": True, "error": str(exc)}
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        sync_http.close()
        await async_http.aclose()
        await db_pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="FaultLine agent worker process")
    parser.add_argument("--stdio-server", action="store_true", help="Run as persistent JSON-lines worker")
    parser.add_argument("--message", help="Customer message")
    parser.add_argument("--run-id", help="Unique run identifier")
    parser.add_argument("--mode", choices=["naive", "retry_key", "faultline"])
    parser.add_argument("--bank-url", default="http://127.0.0.1:8000")
    parser.add_argument("--fault", choices=["lost_response", "fake_success", "crash_mid_task"], default=None)
    parser.add_argument("--llm", choices=["scripted", "gemini"], default="gemini")
    parser.add_argument("--backoff-base-s", type=float, default=0.2)
    args = parser.parse_args()

    if args.stdio_server:
        asyncio.run(_stdio_server_loop(args.llm))
        return

    if not args.message or not args.run_id or not args.mode:
        parser.error("--message, --run-id, and --mode are required unless --stdio-server is set")

    llm: LLMClient = ScriptedLLM() if args.llm == "scripted" else GeminiLLM()
    output = run_worker(
        customer_message=args.message,
        run_id=args.run_id,
        mode=args.mode,
        bank_url=args.bank_url,
        llm=llm,
        fault=args.fault,
        backoff_base_s=args.backoff_base_s,
    )
    print(json.dumps(output))


if __name__ == "__main__":
    main()
