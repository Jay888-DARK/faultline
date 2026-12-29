import uuid

import httpx
import pytest
import pytest_asyncio

from app.db import create_pool
from app.main import app


@pytest_asyncio.fixture
async def bank_client():
    pool = await create_pool()
    app.state.pool = pool
    app.state.fired_faults = {}
    created_orders: list[str] = []

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, created_orders

    if created_orders:
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM ledger WHERE order_id = ANY($1::text[])",
                created_orders,
            )
    await pool.close()


@pytest.mark.asyncio
async def test_normal_refund_and_ledger_lookup(bank_client):
    client, created_orders = bank_client
    suffix = uuid.uuid4().hex[:8]
    order_id = f"ord-norm-{suffix}"
    idem_key = f"idem-norm-{suffix}"
    created_orders.append(order_id)

    resp = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 1999,
            "idempotency_key": idem_key,
            "run_id": f"run-{suffix}",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["id"], int)
    assert data["order_id"] == order_id
    assert data["idempotency_key"] == idem_key
    assert data["amount_minor"] == 1999
    assert data["status"] == "REFUNDED"
    assert data["created_at"] is not None

    ledger_resp = await client.get(f"/bank/ledger/{order_id}")
    assert ledger_resp.status_code == 200
    ledger_data = ledger_resp.json()
    assert ledger_data["order_id"] == order_id
    assert len(ledger_data["entries"]) == 1
    assert ledger_data["entries"][0]["id"] == data["id"]


@pytest.mark.asyncio
async def test_repeated_idempotency_key_returns_existing_row(bank_client):
    client, created_orders = bank_client
    suffix = uuid.uuid4().hex[:8]
    order_id = f"ord-rep-{suffix}"
    idem_key = f"idem-rep-{suffix}"
    created_orders.append(order_id)

    first = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 4200,
            "idempotency_key": idem_key,
            "run_id": f"run-{suffix}",
        },
    )
    assert first.status_code == 200
    first_data = first.json()

    second = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 4200,
            "idempotency_key": idem_key,
            "run_id": f"run-{suffix}",
        },
    )
    assert second.status_code == 200
    second_data = second.json()

    assert second_data["id"] == first_data["id"]
    assert second_data["created_at"] == first_data["created_at"]
    assert second_data["amount_minor"] == 4200

    ledger_resp = await client.get(f"/bank/ledger/{order_id}")
    assert ledger_resp.status_code == 200
    assert len(ledger_resp.json()["entries"]) == 1


@pytest.mark.asyncio
async def test_lost_response_fault_writes_row_returns_504_and_fires_once_per_run(bank_client):
    client, created_orders = bank_client
    suffix = uuid.uuid4().hex[:8]
    order_id = f"ord-lost-{suffix}"
    idem_key = f"idem-lost-{suffix}"
    run_id = f"run-lost-{suffix}"
    created_orders.append(order_id)

    first = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 1500,
            "idempotency_key": idem_key,
            "run_id": run_id,
            "fault": "lost_response",
        },
    )
    assert first.status_code == 504

    ledger_after_first = await client.get(f"/bank/ledger/{order_id}")
    assert ledger_after_first.status_code == 200
    entries = ledger_after_first.json()["entries"]
    assert len(entries) == 1
    assert entries[0]["amount_minor"] == 1500

    # Second call in the same run: fault must not fire again; repeated key returns existing row.
    second = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 1500,
            "idempotency_key": idem_key,
            "run_id": run_id,
            "fault": "lost_response",
        },
    )
    assert second.status_code == 200
    assert second.json()["id"] == entries[0]["id"]


@pytest.mark.asyncio
async def test_fake_success_fault_writes_nothing_returns_200_and_fires_once_per_run(bank_client):
    client, created_orders = bank_client
    suffix = uuid.uuid4().hex[:8]
    order_id = f"ord-fake-{suffix}"
    idem_key = f"idem-fake-{suffix}"
    run_id = f"run-fake-{suffix}"
    created_orders.append(order_id)

    first = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 3300,
            "idempotency_key": idem_key,
            "run_id": run_id,
            "fault": "fake_success",
        },
    )
    assert first.status_code == 200
    assert first.json()["id"] is None
    assert first.json()["status"] == "REFUNDED"

    ledger_after_first = await client.get(f"/bank/ledger/{order_id}")
    assert ledger_after_first.status_code == 200
    assert ledger_after_first.json()["entries"] == []

    # Second call in the same run: fault must not fire again; row is now persisted.
    second = await client.post(
        "/bank/refund",
        json={
            "order_id": order_id,
            "amount_minor": 3300,
            "idempotency_key": idem_key,
            "run_id": run_id,
            "fault": "fake_success",
        },
    )
    assert second.status_code == 200
    second_data = second.json()
    assert isinstance(second_data["id"], int)

    ledger_after_second = await client.get(f"/bank/ledger/{order_id}")
    assert ledger_after_second.status_code == 200
    assert len(ledger_after_second.json()["entries"]) == 1
    assert ledger_after_second.json()["entries"][0]["id"] == second_data["id"]
