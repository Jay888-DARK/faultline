import asyncio
import json
import socket
import subprocess
import sys
import time
import uuid

import httpx
import pytest
import pytest_asyncio

from app.db import create_pool
from app.faultline import fixed_pending_message, run_faultline_refund
from app.orders import scoped_order_id


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def bank_server():
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/bank/ledger/healthcheck", timeout=1.0).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        proc.terminate()
        raise RuntimeError("Mock bank server failed to start")

    yield base_url

    proc.terminate()
    proc.wait(timeout=5)


@pytest_asyncio.fixture
async def db_cleanup():
    pool = await create_pool()
    created_orders: list[str] = []
    created_keys: list[str] = []
    yield pool, created_orders, created_keys
    async with pool.acquire() as conn:
        if created_keys:
            await conn.execute("DELETE FROM email_log WHERE business_key = ANY($1::text[])", created_keys)
            await conn.execute("DELETE FROM actions WHERE business_key = ANY($1::text[])", created_keys)
        if created_orders:
            await conn.execute("DELETE FROM ledger WHERE order_id = ANY($1::text[])", created_orders)
    await pool.close()


@pytest.mark.asyncio
async def test_faultline_normal_transitions(bank_server, db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-norm-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    transitions: list[str] = []
    res = await run_faultline_refund(
        bank_url=bank_server,
        run_id=run_id,
        order_id=order_id,
        amount_minor=4999,
        backoff_base_s=0.01,
        pool=pool,
        on_transition=transitions.append,
    )

    assert transitions == ["INTENT_RECORDED", "IN_FLIGHT", "VERIFYING", "CONFIRMED"]
    assert res["ok"] is True
    assert res["state"] == "CONFIRMED"

    async with pool.acquire() as conn:
        action = await conn.fetchrow("SELECT state, retry_count, lease_until FROM actions WHERE business_key = $1", business_key)
        emails = await conn.fetch("SELECT mode, body FROM email_log WHERE business_key = $1", business_key)
        ledger = await conn.fetch("SELECT amount_minor, status FROM ledger WHERE order_id = $1", order_id)

    assert action["state"] == "CONFIRMED"
    assert action["retry_count"] == 1
    assert action["lease_until"] is not None
    assert len(emails) == 1
    assert emails[0]["mode"] == "faultline"
    assert len(ledger) == 1
    assert ledger[0]["amount_minor"] == 4999


@pytest.mark.asyncio
async def test_faultline_lost_response_ends_with_1_row_and_1_email(bank_server, db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-lost-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    transitions: list[str] = []
    res = await run_faultline_refund(
        bank_url=bank_server,
        run_id=run_id,
        order_id=order_id,
        amount_minor=4999,
        fault="lost_response",
        backoff_base_s=0.01,
        pool=pool,
        on_transition=transitions.append,
    )

    assert transitions == ["INTENT_RECORDED", "IN_FLIGHT", "VERIFYING", "CONFIRMED"]
    assert res["ok"] is True
    assert res["state"] == "CONFIRMED"

    async with pool.acquire() as conn:
        ledger_count = await conn.fetchval("SELECT COUNT(*) FROM ledger WHERE order_id = $1", order_id)
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)
        http_note = await conn.fetchval("SELECT http_note FROM actions WHERE business_key = $1", business_key)

    assert ledger_count == 1
    assert email_count == 1
    assert http_note == "HTTP 504"


@pytest.mark.asyncio
async def test_faultline_fake_success_ends_with_1_row_and_1_email(bank_server, db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-fake-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    transitions: list[str] = []
    res = await run_faultline_refund(
        bank_url=bank_server,
        run_id=run_id,
        order_id=order_id,
        amount_minor=4999,
        fault="fake_success",
        backoff_base_s=0.01,
        pool=pool,
        on_transition=transitions.append,
    )

    assert transitions == [
        "INTENT_RECORDED",
        "IN_FLIGHT",
        "VERIFYING",
        "NOT_FOUND",
        "IN_FLIGHT",
        "VERIFYING",
        "CONFIRMED",
    ]
    assert res["ok"] is True
    assert res["state"] == "CONFIRMED"
    assert res["retry_count"] == 2

    async with pool.acquire() as conn:
        ledger_count = await conn.fetchval("SELECT COUNT(*) FROM ledger WHERE order_id = $1", order_id)
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)

    assert ledger_count == 1
    assert email_count == 1


@pytest.mark.asyncio
async def test_faultline_permanent_failure_ends_in_human_review(db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-perm-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/bank/refund":
            return httpx.Response(500, json={"detail": "permanent bank outage"})
        if request.method == "GET" and request.url.path == f"/bank/ledger/{order_id}":
            return httpx.Response(200, json={"order_id": order_id, "entries": []})
        return httpx.Response(404)

    transitions: list[str] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mock") as client:
        res = await run_faultline_refund(
            bank_url="http://mock",
            run_id=run_id,
            order_id=order_id,
            amount_minor=4999,
            backoff_base_s=0.0,
            pool=pool,
            http_client=client,
            on_transition=transitions.append,
        )

    assert transitions == [
        "INTENT_RECORDED",
        "IN_FLIGHT",
        "VERIFYING",
        "NOT_FOUND",
        "IN_FLIGHT",
        "VERIFYING",
        "NOT_FOUND",
        "IN_FLIGHT",
        "VERIFYING",
        "NOT_FOUND",
        "HUMAN_REVIEW",
    ]
    assert res["ok"] is False
    assert res["state"] == "HUMAN_REVIEW"
    assert res["retry_count"] == 3
    assert res["message"] == fixed_pending_message("HUMAN_REVIEW")

    async with pool.acquire() as conn:
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)
    assert email_count == 0


@pytest.mark.asyncio
async def test_faultline_mismatch_ends_in_human_review(db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-mis-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"status": "REFUNDED"})
        return httpx.Response(
            200,
            json={
                "order_id": order_id,
                "entries": [{"id": 1, "order_id": order_id, "amount_minor": 1234, "status": "REFUNDED"}],
            },
        )

    transitions: list[str] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mock") as client:
        res = await run_faultline_refund(
            bank_url="http://mock",
            run_id=run_id,
            order_id=order_id,
            amount_minor=4999,
            backoff_base_s=0.0,
            pool=pool,
            http_client=client,
            on_transition=transitions.append,
        )

    assert transitions == ["INTENT_RECORDED", "IN_FLIGHT", "VERIFYING", "HUMAN_REVIEW"]
    assert res["ok"] is False
    assert res["state"] == "HUMAN_REVIEW"
    assert res["message"] == fixed_pending_message("HUMAN_REVIEW")


@pytest.mark.asyncio
async def test_faultline_ledger_read_failure_stays_verifying(db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-lfail-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"status": "REFUNDED"})
        return httpx.Response(503, json={"detail": "ledger unavailable"})

    transitions: list[str] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mock") as client:
        res = await run_faultline_refund(
            bank_url="http://mock",
            run_id=run_id,
            order_id=order_id,
            amount_minor=4999,
            backoff_base_s=0.0,
            pool=pool,
            http_client=client,
            on_transition=transitions.append,
        )

    assert transitions == ["INTENT_RECORDED", "IN_FLIGHT", "VERIFYING"]
    assert res["ok"] is False
    assert res["state"] == "VERIFYING"
    assert res["message"] == fixed_pending_message("VERIFYING")

    async with pool.acquire() as conn:
        state = await conn.fetchval("SELECT state FROM actions WHERE business_key = $1", business_key)
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)
    assert state == "VERIFYING"
    assert email_count == 0


@pytest.mark.asyncio
async def test_faultline_concurrent_requests_produce_one_refund(bank_server, db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-conc-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    r1, r2 = await asyncio.gather(
        run_faultline_refund(
            bank_url=bank_server,
            run_id=run_id,
            order_id=order_id,
            amount_minor=4999,
            backoff_base_s=0.01,
            pool=pool,
        ),
        run_faultline_refund(
            bank_url=bank_server,
            run_id=run_id,
            order_id=order_id,
            amount_minor=4999,
            backoff_base_s=0.01,
            pool=pool,
        ),
    )

    claimed_count = int(r1["claimed"]) + int(r2["claimed"])
    assert claimed_count == 1

    async with pool.acquire() as conn:
        ledger_count = await conn.fetchval("SELECT COUNT(*) FROM ledger WHERE order_id = $1", order_id)
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)
        state = await conn.fetchval("SELECT state FROM actions WHERE business_key = $1", business_key)

    assert ledger_count == 1
    assert email_count == 1
    assert state == "CONFIRMED"


@pytest.mark.asyncio
async def test_worker_faultline_subprocess_confirmed_and_fixed_pending(bank_server, db_cleanup):
    pool, created_orders, created_keys = db_cleanup
    suffix = uuid.uuid4().hex[:8]
    run_id = f"fl-sub-{suffix}"
    order_id = scoped_order_id("ORD-1001", run_id, "faultline")
    business_key = f"refund:{run_id}:{order_id}"
    created_orders.append(order_id)
    created_keys.append(business_key)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.worker",
            "--message",
            "Please refund ORD-1001",
            "--run-id",
            run_id,
            "--mode",
            "faultline",
            "--bank-url",
            bank_server,
            "--fault",
            "fake_success",
            "--llm",
            "scripted",
            "--backoff-base-s",
            "0.02",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["reply"]["claims_refunded"] is True

    async with pool.acquire() as conn:
        ledger_count = await conn.fetchval("SELECT COUNT(*) FROM ledger WHERE order_id = $1", order_id)
        email_count = await conn.fetchval("SELECT COUNT(*) FROM email_log WHERE business_key = $1", business_key)
    assert ledger_count == 1
    assert email_count == 1
