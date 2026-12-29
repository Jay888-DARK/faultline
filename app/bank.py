from datetime import datetime
from typing import Literal

import asyncpg
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/bank", tags=["bank"])

FaultType = Literal["lost_response", "fake_success"]


class RefundRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    amount_minor: int = Field(..., gt=0)
    idempotency_key: str | None = None
    run_id: str = "default"
    fault: FaultType | None = None


class LedgerEntry(BaseModel):
    id: int | None = None
    order_id: str
    idempotency_key: str | None
    amount_minor: int
    status: str
    created_at: datetime | None = None


class LedgerResponse(BaseModel):
    order_id: str
    entries: list[LedgerEntry]


def _row_to_entry(row: asyncpg.Record) -> LedgerEntry:
    return LedgerEntry(
        id=row["id"],
        order_id=row["order_id"],
        idempotency_key=row["idempotency_key"],
        amount_minor=row["amount_minor"],
        status=row["status"],
        created_at=row["created_at"],
    )


async def _insert_or_get_ledger_entry(
    conn: asyncpg.Connection,
    order_id: str,
    idempotency_key: str | None,
    amount_minor: int,
) -> LedgerEntry:
    if idempotency_key is not None:
        row = await conn.fetchrow(
            """
            INSERT INTO ledger (order_id, idempotency_key, amount_minor, status)
            VALUES ($1, $2, $3, 'REFUNDED')
            ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL
            DO NOTHING
            RETURNING id, order_id, idempotency_key, amount_minor, status, created_at
            """,
            order_id,
            idempotency_key,
            amount_minor,
        )
        if row is None:
            row = await conn.fetchrow(
                """
                SELECT id, order_id, idempotency_key, amount_minor, status, created_at
                FROM ledger
                WHERE idempotency_key = $1
                """,
                idempotency_key,
            )
        return _row_to_entry(row)

    row = await conn.fetchrow(
        """
        INSERT INTO ledger (order_id, idempotency_key, amount_minor, status)
        VALUES ($1, NULL, $2, 'REFUNDED')
        RETURNING id, order_id, idempotency_key, amount_minor, status, created_at
        """,
        order_id,
        amount_minor,
    )
    return _row_to_entry(row)


def _consume_fault_once(
    request: Request,
    run_id: str,
    order_id: str,
    fault: FaultType | None,
) -> FaultType | None:
    if fault is None:
        return None
    fired_by_run: dict[str, set[str]] = request.app.state.fired_faults
    fired = fired_by_run.setdefault(f"{run_id}:{order_id}", set())
    if fault in fired:
        return None
    fired.add(fault)
    return fault


@router.post("/refund", response_model=LedgerEntry)
async def create_refund(payload: RefundRequest, request: Request) -> LedgerEntry:
    active_fault = _consume_fault_once(request, payload.run_id, payload.order_id, payload.fault)

    if active_fault == "fake_success":
        # Simulate a bank that returns 200 OK without persisting anything to the ledger.
        return LedgerEntry(
            id=None,
            order_id=payload.order_id,
            idempotency_key=payload.idempotency_key,
            amount_minor=payload.amount_minor,
            status="REFUNDED",
            created_at=None,
        )

    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        entry = await _insert_or_get_ledger_entry(
            conn=conn,
            order_id=payload.order_id,
            idempotency_key=payload.idempotency_key,
            amount_minor=payload.amount_minor,
        )

    if active_fault == "lost_response":
        raise HTTPException(
            status_code=504,
            detail="Simulated lost_response: bank persisted refund but response timed out",
        )

    return entry


@router.get("/ledger/{order_id}", response_model=LedgerResponse)
async def get_ledger_by_order(order_id: str, request: Request) -> LedgerResponse:
    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, order_id, idempotency_key, amount_minor, status, created_at
            FROM ledger
            WHERE order_id = $1
            ORDER BY id ASC
            """,
            order_id,
        )
    return LedgerResponse(
        order_id=order_id,
        entries=[_row_to_entry(r) for r in rows],
    )
