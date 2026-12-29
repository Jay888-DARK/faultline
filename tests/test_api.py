import os
import socket
import subprocess
import sys
import time

import httpx
import pytest
import pytest_asyncio

from app.db import create_pool
from app.orders import scoped_order_id


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(extra_env: dict[str, str] | None = None):
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["FAULTLINE_LLM_BACKEND"] = "scripted"
    env["FAULTLINE_BACKOFF_S"] = "0.02"
    if extra_env:
        env.update(extra_env)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    deadline = time.time() + 30.0
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                return proc, base_url
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("API server failed to start")


@pytest_asyncio.fixture
async def run_cleanup():
    created_orders: list[str] = []
    created_keys: list[str] = []
    yield created_orders, created_keys
    if created_orders or created_keys:
        pool = await create_pool()
        try:
            async with pool.acquire() as conn:
                if created_keys:
                    await conn.execute("DELETE FROM email_log WHERE business_key = ANY($1::text[])", created_keys)
                    await conn.execute("DELETE FROM actions WHERE business_key = ANY($1::text[])", created_keys)
                if created_orders:
                    await conn.execute("DELETE FROM ledger WHERE order_id = ANY($1::text[])", created_orders)
        finally:
            await pool.close()


@pytest.mark.asyncio
async def test_health_index_and_run_all_modes(run_cleanup):
    created_orders, created_keys = run_cleanup
    proc, base_url = _start_server()
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            index = await client.get("/")
            assert index.status_code == 200
            assert "FaultLine" in index.text
            assert 'id="fault"' in index.text
            assert 'id="runBtn"' in index.text

            run_resp = await client.post(
                "/run",
                json={"fault": "lost_response", "mode": "all", "sample_index": 0},
            )
            assert run_resp.status_code == 200
            data = run_resp.json()
            run_id = data["run_id"]
            for mode in ("naive", "retry_key", "faultline"):
                oid = scoped_order_id("ORD-1001", run_id, mode)
                created_orders.append(oid)
                created_keys.append(f"refund:{run_id}:{oid}")

            results = data["results"]
            assert results["naive"]["ledger_row_count"] == 2
            assert results["naive"]["email_count"] == 1
            assert results["naive"]["reply"]["claims_refunded"] is True

            assert results["retry_key"]["ledger_row_count"] == 1
            assert results["retry_key"]["email_count"] == 1
            assert results["retry_key"]["reply"]["claims_refunded"] is True

            assert results["faultline"]["ledger_row_count"] == 1
            assert results["faultline"]["email_count"] == 1
            assert results["faultline"]["final_state"] == "CONFIRMED"
            assert results["faultline"]["reply"]["claims_refunded"] is True

            # Verify fake_success in mode="all" fires independently for all 3 modes.
            fake_resp = await client.post(
                "/run",
                json={"fault": "fake_success", "mode": "all", "sample_index": 0},
            )
            assert fake_resp.status_code == 200
            fake_data = fake_resp.json()
            fake_rid = fake_data["run_id"]
            for mode in ("naive", "retry_key", "faultline"):
                oid = scoped_order_id("ORD-1001", fake_rid, mode)
                created_orders.append(oid)
                created_keys.append(f"refund:{fake_rid}:{oid}")

            fake_results = fake_data["results"]
            assert fake_results["naive"]["ledger_row_count"] == 0
            assert fake_results["naive"]["email_count"] == 1
            assert fake_results["retry_key"]["ledger_row_count"] == 0
            assert fake_results["retry_key"]["email_count"] == 1
            assert fake_results["faultline"]["ledger_row_count"] == 1
            assert fake_results["faultline"]["email_count"] == 1
            assert fake_results["faultline"]["final_state"] == "CONFIRMED"

            # Verify SSE /run/stream emits started, progress, mode_result, and done.
            async with client.stream("GET", "/run/stream?fault=fake_success&mode=all&sample_index=0") as stream:
                assert stream.status_code == 200
                text = (await stream.aread()).decode("utf-8")
            assert "event: started" in text
            assert "event: progress" in text
            assert "event: mode_result" in text
            assert "event: done" in text
            for line in text.splitlines():
                if line.startswith("data: ") and '"modes"' in line:
                    import json as _json
                    s_rid = _json.loads(line[6:])["run_id"]
                    for mode in ("naive", "retry_key", "faultline"):
                        oid = scoped_order_id("ORD-1001", s_rid, mode)
                        created_orders.append(oid)
                        created_keys.append(f"refund:{s_rid}:{oid}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_rate_limit_and_daily_cap(run_cleanup):
    created_orders, created_keys = run_cleanup
    proc, base_url = _start_server({"RATE_LIMIT_PER_MIN": "10", "MAX_DAILY_LLM_CALLS": "4"})
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            # First call with mode="all" consumes 3 of 4 daily LLM calls.
            r1 = await client.post("/run", json={"fault": None, "mode": "all", "sample_index": 0})
            assert r1.status_code == 200
            rid1 = r1.json()["run_id"]
            for mode in ("naive", "retry_key", "faultline"):
                oid = scoped_order_id("ORD-1001", rid1, mode)
                created_orders.append(oid)
                created_keys.append(f"refund:{rid1}:{oid}")

            # Second call with mode="all" needs 3 (3+3 > 4) -> 429.
            r2 = await client.post("/run", json={"fault": None, "mode": "all", "sample_index": 0})
            assert r2.status_code == 429
            assert "Daily demo LLM call cap reached" in r2.json()["detail"]

            # Single mode="naive" needs 1 (3+1 == 4) -> 200.
            r3 = await client.post("/run", json={"fault": None, "mode": "naive", "sample_index": 0})
            assert r3.status_code == 200
            rid3 = r3.json()["run_id"]
            oid3 = scoped_order_id("ORD-1001", rid3, "naive")
            created_orders.append(oid3)

            # Next single mode="naive" exceeds 4 -> 429.
            r4 = await client.post("/run", json={"fault": None, "mode": "naive", "sample_index": 0})
            assert r4.status_code == 429
            assert "Daily demo LLM call cap reached" in r4.json()["detail"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_per_ip_rate_limit(run_cleanup):
    created_orders, created_keys = run_cleanup
    proc, base_url = _start_server({"RATE_LIMIT_PER_MIN": "1", "MAX_DAILY_LLM_CALLS": "50"})
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            r1 = await client.post(
                "/run",
                json={"fault": None, "mode": "naive", "sample_index": 0},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert r1.status_code == 200
            rid1 = r1.json()["run_id"]
            created_orders.append(scoped_order_id("ORD-1001", rid1, "naive"))

            r2 = await client.post(
                "/run",
                json={"fault": None, "mode": "naive", "sample_index": 0},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert r2.status_code == 429
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_crash_mid_task_recovery_and_surface(run_cleanup):
    created_orders, created_keys = run_cleanup
    proc, base_url = _start_server()
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            resp = await client.post(
                "/run",
                json={"fault": "crash_mid_task", "mode": "all", "sample_index": 0},
            )
            assert resp.status_code == 200
            data = resp.json()
            rid = data["run_id"]
            for mode in ("naive", "retry_key", "faultline"):
                oid = scoped_order_id("ORD-1001", rid, mode)
                created_orders.append(oid)
                created_keys.append(f"refund:{rid}:{oid}")

            results = data["results"]
            assert results["faultline"]["final_state"] == "CONFIRMED"
            assert results["faultline"]["reply"]["claims_refunded"] is True
            assert results["faultline"]["ledger_row_count"] == 1
            assert results["faultline"]["email_count"] == 1
            assert "ORD-1001" in results["faultline"]["reply"]["message"]
            assert "$49.99" in results["faultline"]["reply"]["message"]
            assert rid not in results["faultline"]["reply"]["message"]

            # Normal job queue reruns crashed naive and retry_key workers without repeating the fault:
            # naive writes a 2nd ledger row; retry_key returns the existing 1st row.
            assert results["naive"]["final_state"] == "CLAIMED_REFUNDED"
            assert results["naive"]["reply"]["claims_refunded"] is True
            assert results["naive"]["ledger_row_count"] == 2
            assert results["naive"]["email_count"] == 1

            assert results["retry_key"]["final_state"] == "CLAIMED_REFUNDED"
            assert results["retry_key"]["reply"]["claims_refunded"] is True
            assert results["retry_key"]["ledger_row_count"] == 1
            assert results["retry_key"]["email_count"] == 1

            # Verify API, mock bank, and respawned workers are still alive.
            assert (await client.get("/health")).status_code == 200
    finally:
        proc.terminate()
        proc.wait(timeout=5)
