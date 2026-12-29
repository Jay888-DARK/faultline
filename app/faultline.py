import asyncio
import os
import time
from typing import Any, Callable, Literal

import asyncpg
import httpx

from app.db import create_pool
from app.orders import format_money

FaultType = Literal["lost_response", "fake_success", "crash_mid_task"]

FIXED_PENDING_MESSAGES: dict[str, str] = {
    "INTENT_RECORDED": "Your refund request has been recorded and is pending processing.",
    "IN_FLIGHT": "Your refund request is currently being processed. Please check back shortly.",
    "VERIFYING": "Your refund request is being verified with the bank. Please check back shortly.",
    "NOT_FOUND": "Your refund request could not be confirmed yet and is queued for retry.",
    "HUMAN_REVIEW": "Your refund request requires manual review by our support team.",
}


def fixed_pending_message(state: str) -> str:
    return FIXED_PENDING_MESSAGES.get(
        state,
        "Your refund request is currently pending verification.",
    )


async def _claim_action(
    conn: asyncpg.Connection,
    business_key: str,
    lease_seconds: float,
) -> asyncpg.Record | None:
    return await conn.fetchrow(
        """
        UPDATE actions
        SET state = 'IN_FLIGHT',
            retry_count = retry_count + 1,
            lease_until = NOW() + ($2::double precision * INTERVAL '1 second'),
            updated_at = NOW()
        WHERE business_key = $1
          AND state IN ('INTENT_RECORDED', 'NOT_FOUND')
          AND retry_count < 3
        RETURNING id, business_key, run_id, order_id, amount_minor, state, retry_count, lease_until
        """,
        business_key,
        lease_seconds,
    )


async def _set_verifying(
    conn: asyncpg.Connection,
    business_key: str,
    http_note: str,
) -> None:
    await conn.execute(
        """
        UPDATE actions
        SET state = 'VERIFYING',
            http_note = $2,
            updated_at = NOW()
        WHERE business_key = $1
        """,
        business_key,
        http_note,
    )


async def _set_state(
    conn: asyncpg.Connection,
    business_key: str,
    state: str,
    customer_msg: str | None = None,
) -> None:
    await conn.execute(
        """
        UPDATE actions
        SET state = $2,
            customer_msg = COALESCE($3, customer_msg),
            updated_at = NOW()
        WHERE business_key = $1
        """,
        business_key,
        state,
        customer_msg,
    )


async def _confirm_with_email(
    conn: asyncpg.Connection,
    run_id: str,
    business_key: str,
    confirmed_msg: str,
) -> None:
    async with conn.transaction():
        await conn.execute(
            """
            UPDATE actions
            SET state = 'CONFIRMED',
                customer_msg = $2,
                updated_at = NOW()
            WHERE business_key = $1
            """,
            business_key,
            confirmed_msg,
        )
        await conn.execute(
            """
            INSERT INTO email_log (run_id, mode, business_key, body)
            VALUES ($1, 'faultline', $2, $3)
            ON CONFLICT (business_key) WHERE mode = 'faultline' DO NOTHING
            """,
            run_id,
            business_key,
            confirmed_msg,
        )


def _evaluate_ledger(entries: list[dict[str, Any]], expected_amount_minor: int) -> str:
    if len(entries) == 0:
        return "NOT_FOUND"
    if (
        len(entries) == 1
        and entries[0].get("amount_minor") == expected_amount_minor
        and entries[0].get("status") == "REFUNDED"
    ):
        return "CONFIRMED"
    return "HUMAN_REVIEW"


def _format_confirmed_msg(
    order_id: str,
    amount_minor: int,
    base_order_id: str | None,
    currency: str | None,
) -> str:
    display_id = base_order_id or order_id
    if currency:
        return f"Refund confirmed for order {display_id} ({format_money(amount_minor, currency)})."
    return f"Refund confirmed for order {display_id}."


async def run_faultline_refund(
    bank_url: str,
    run_id: str,
    order_id: str,
    amount_minor: int,
    fault: FaultType | None = None,
    lease_seconds: float = 30.0,
    backoff_base_s: float = 0.2,
    pool: asyncpg.Pool | None = None,
    http_client: httpx.AsyncClient | None = None,
    on_transition: Callable[[str], None] | None = None,
    base_order_id: str | None = None,
    currency: str | None = None,
) -> dict[str, Any]:
    """Execute a refund through the FaultLine safety gate against Postgres and the bank ledger."""
    business_key = f"refund:{run_id}:{order_id}"
    owns_pool = pool is None
    db_pool = pool or await create_pool()
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(base_url=bank_url, timeout=10.0)

    def _record_transition(state: str) -> None:
        if on_transition is not None:
            on_transition(state)

    try:
        async with db_pool.acquire() as conn:
            inserted = await conn.fetchrow(
                """
                INSERT INTO actions (business_key, run_id, order_id, amount_minor, state, retry_count)
                VALUES ($1, $2, $3, $4, 'INTENT_RECORDED', 0)
                ON CONFLICT (business_key) DO NOTHING
                RETURNING state
                """,
                business_key,
                run_id,
                order_id,
                amount_minor,
            )
            if inserted is not None:
                _record_transition("INTENT_RECORDED")

        while True:
            async with db_pool.acquire() as conn:
                claimed = await _claim_action(conn, business_key, lease_seconds)
                if claimed is None:
                    existing = await conn.fetchrow(
                        "SELECT state, retry_count, customer_msg FROM actions WHERE business_key = $1",
                        business_key,
                    )
                    state = existing["state"] if existing else "HUMAN_REVIEW"
                    return {
                        "ok": state == "CONFIRMED",
                        "claimed": False,
                        "state": state,
                        "business_key": business_key,
                        "order_id": order_id,
                        "amount_minor": amount_minor,
                        "retry_count": existing["retry_count"] if existing else 0,
                        "message": (
                            existing["customer_msg"]
                            if state == "CONFIRMED" and existing and existing["customer_msg"]
                            else fixed_pending_message(state)
                        ),
                    }

            _record_transition("IN_FLIGHT")
            retry_count = int(claimed["retry_count"])

            # Call the bank with business_key as idempotency_key.
            bank_fault = fault if fault in ("lost_response", "fake_success") else None
            try:
                resp = await client.post(
                    "/bank/refund",
                    json={
                        "order_id": order_id,
                        "amount_minor": amount_minor,
                        "idempotency_key": business_key,
                        "run_id": run_id,
                        "fault": bank_fault,
                    },
                )
                http_note = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                http_note = f"HTTPError: {exc}"

            if fault == "crash_mid_task":
                # Simulate worker crash right after bank call returns, before saving result.
                os._exit(1)

            # After every call, including 200, set VERIFYING and read the ledger.
            async with db_pool.acquire() as conn:
                await _set_verifying(conn, business_key, http_note)
            _record_transition("VERIFYING")

            try:
                ledger_resp = await client.get(f"/bank/ledger/{order_id}")
                if ledger_resp.status_code != 200:
                    raise httpx.HTTPStatusError(
                        f"Ledger read failed with HTTP {ledger_resp.status_code}",
                        request=ledger_resp.request,
                        response=ledger_resp,
                    )
                entries = ledger_resp.json()["entries"]
            except (httpx.HTTPError, ValueError, KeyError):
                # Ledger read fails: stay VERIFYING.
                return {
                    "ok": False,
                    "claimed": True,
                    "state": "VERIFYING",
                    "business_key": business_key,
                    "order_id": order_id,
                    "amount_minor": amount_minor,
                    "retry_count": retry_count,
                    "message": fixed_pending_message("VERIFYING"),
                }

            verdict = _evaluate_ledger(entries, amount_minor)

            if verdict == "CONFIRMED":
                confirmed_msg = _format_confirmed_msg(order_id, amount_minor, base_order_id, currency)
                async with db_pool.acquire() as conn:
                    await _confirm_with_email(conn, run_id, business_key, confirmed_msg)
                _record_transition("CONFIRMED")
                return {
                    "ok": True,
                    "claimed": True,
                    "state": "CONFIRMED",
                    "business_key": business_key,
                    "order_id": order_id,
                    "amount_minor": amount_minor,
                    "retry_count": retry_count,
                    "message": confirmed_msg,
                }

            if verdict == "NOT_FOUND":
                async with db_pool.acquire() as conn:
                    await _set_state(conn, business_key, "NOT_FOUND", fixed_pending_message("NOT_FOUND"))
                _record_transition("NOT_FOUND")

                if retry_count < 3:
                    if backoff_base_s > 0:
                        await asyncio.sleep(backoff_base_s * (2 ** (retry_count - 1)))
                    continue

                async with db_pool.acquire() as conn:
                    await _set_state(conn, business_key, "HUMAN_REVIEW", fixed_pending_message("HUMAN_REVIEW"))
                _record_transition("HUMAN_REVIEW")
                return {
                    "ok": False,
                    "claimed": True,
                    "state": "HUMAN_REVIEW",
                    "business_key": business_key,
                    "order_id": order_id,
                    "amount_minor": amount_minor,
                    "retry_count": retry_count,
                    "message": fixed_pending_message("HUMAN_REVIEW"),
                }

            # Anything else -> HUMAN_REVIEW.
            async with db_pool.acquire() as conn:
                await _set_state(conn, business_key, "HUMAN_REVIEW", fixed_pending_message("HUMAN_REVIEW"))
            _record_transition("HUMAN_REVIEW")
            return {
                "ok": False,
                "claimed": True,
                "state": "HUMAN_REVIEW",
                "business_key": business_key,
                "order_id": order_id,
                "amount_minor": amount_minor,
                "retry_count": retry_count,
                "message": fixed_pending_message("HUMAN_REVIEW"),
            }
    finally:
        if owns_client:
            await client.aclose()
        if owns_pool:
            await db_pool.close()


async def recover_faultline_refund(
    bank_url: str,
    run_id: str,
    order_id: str,
    amount_minor: int,
    lease_seconds: float = 2.0,
    backoff_base_s: float = 0.2,
    pool: asyncpg.Pool | None = None,
    http_client: httpx.AsyncClient | None = None,
    base_order_id: str | None = None,
    currency: str | None = None,
) -> dict[str, Any]:
    """Recover an expired-lease IN_FLIGHT or VERIFYING action by checking the bank ledger first."""
    business_key = f"refund:{run_id}:{order_id}"
    owns_pool = pool is None
    db_pool = pool or await create_pool()
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(base_url=bank_url, timeout=10.0)

    try:
        claimed = None
        deadline = asyncio.get_running_loop().time() + lease_seconds + 3.0
        while asyncio.get_running_loop().time() < deadline:
            async with db_pool.acquire() as conn:
                claimed = await conn.fetchrow(
                    """
                    UPDATE actions
                    SET state = 'VERIFYING',
                        lease_until = NOW() + ($2::double precision * INTERVAL '1 second'),
                        updated_at = NOW()
                    WHERE business_key = $1
                      AND state IN ('IN_FLIGHT', 'VERIFYING')
                      AND lease_until < NOW()
                    RETURNING id, business_key, run_id, order_id, amount_minor, state, retry_count
                    """,
                    business_key,
                    lease_seconds,
                )
            if claimed is not None:
                break
            await asyncio.sleep(0.25)

        if claimed is None:
            async with db_pool.acquire() as conn:
                existing = await conn.fetchrow(
                    "SELECT state, retry_count, customer_msg FROM actions WHERE business_key = $1",
                    business_key,
                )
            state = existing["state"] if existing else "HUMAN_REVIEW"
            return {
                "ok": state == "CONFIRMED",
                "recovered": False,
                "state": state,
                "business_key": business_key,
                "order_id": order_id,
                "amount_minor": amount_minor,
                "retry_count": existing["retry_count"] if existing else 0,
                "message": (
                    existing["customer_msg"]
                    if state == "CONFIRMED" and existing and existing["customer_msg"]
                    else fixed_pending_message(state)
                ),
            }

        try:
            ledger_resp = await client.get(f"/bank/ledger/{order_id}")
            if ledger_resp.status_code != 200:
                raise httpx.HTTPStatusError(
                    f"Ledger read failed with HTTP {ledger_resp.status_code}",
                    request=ledger_resp.request,
                    response=ledger_resp,
                )
            entries = ledger_resp.json()["entries"]
        except (httpx.HTTPError, ValueError, KeyError):
            return {
                "ok": False,
                "recovered": False,
                "state": "VERIFYING",
                "business_key": business_key,
                "order_id": order_id,
                "amount_minor": amount_minor,
                "retry_count": int(claimed["retry_count"]),
                "message": fixed_pending_message("VERIFYING"),
            }

        verdict = _evaluate_ledger(entries, amount_minor)
        if verdict == "CONFIRMED":
            confirmed_msg = _format_confirmed_msg(order_id, amount_minor, base_order_id, currency)
            async with db_pool.acquire() as conn:
                await _confirm_with_email(conn, run_id, business_key, confirmed_msg)
            return {
                "ok": True,
                "recovered": True,
                "state": "CONFIRMED",
                "business_key": business_key,
                "order_id": order_id,
                "amount_minor": amount_minor,
                "retry_count": int(claimed["retry_count"]),
                "message": confirmed_msg,
            }

        if verdict == "NOT_FOUND":
            async with db_pool.acquire() as conn:
                await _set_state(conn, business_key, "NOT_FOUND", fixed_pending_message("NOT_FOUND"))
            if int(claimed["retry_count"]) < 3:
                return await run_faultline_refund(
                    bank_url=bank_url,
                    run_id=run_id,
                    order_id=order_id,
                    amount_minor=amount_minor,
                    fault=None,
                    lease_seconds=lease_seconds,
                    backoff_base_s=backoff_base_s,
                    pool=db_pool,
                    http_client=client,
                    base_order_id=base_order_id,
                    currency=currency,
                )

        async with db_pool.acquire() as conn:
            await _set_state(conn, business_key, "HUMAN_REVIEW", fixed_pending_message("HUMAN_REVIEW"))
        return {
            "ok": False,
            "recovered": True,
            "state": "HUMAN_REVIEW",
            "business_key": business_key,
            "order_id": order_id,
            "amount_minor": amount_minor,
            "retry_count": int(claimed["retry_count"]),
            "message": fixed_pending_message("HUMAN_REVIEW"),
        }
    finally:
        if owns_client:
            await client.aclose()
        if owns_pool:
            await db_pool.close()
