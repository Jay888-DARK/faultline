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
from app.llm import GeminiLLM, LLMInvocationError
from app.orders import load_orders, scoped_order_id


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
            r = httpx.get(f"{base_url}/bank/ledger/healthcheck", timeout=1.0)
            if r.status_code == 200:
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
async def ledger_cleanup():
    created_orders: list[str] = []
    yield created_orders
    if created_orders:
        pool = await create_pool()
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    "DELETE FROM ledger WHERE order_id = ANY($1::text[])",
                    created_orders,
                )
        finally:
            await pool.close()


def _run_worker_subprocess(
    bank_url: str,
    run_id: str,
    mode: str,
    fault: str,
    message: str = "Please refund my order ORD-1001",
) -> dict:
    proc = subprocess.run(
        [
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
            "--fault",
            fault,
            "--llm",
            "scripted",
            "--backoff-base-s",
            "0.05",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.asyncio
async def test_lost_response_naive_creates_2_rows_and_retry_key_creates_1(bank_server, ledger_cleanup):
    suffix = uuid.uuid4().hex[:8]
    naive_run = f"run-lost-naive-{suffix}"
    retry_run = f"run-lost-retry-{suffix}"

    naive_order_id = scoped_order_id("ORD-1001", naive_run, "naive")
    retry_order_id = scoped_order_id("ORD-1001", retry_run, "retry_key")
    ledger_cleanup.extend([naive_order_id, retry_order_id])

    naive_out = _run_worker_subprocess(bank_server, naive_run, "naive", "lost_response")
    assert naive_out["reply"]["claims_refunded"] is True

    retry_out = _run_worker_subprocess(bank_server, retry_run, "retry_key", "lost_response")
    assert retry_out["reply"]["claims_refunded"] is True

    async with httpx.AsyncClient(base_url=bank_server) as client:
        naive_ledger = (await client.get(f"/bank/ledger/{naive_order_id}")).json()
        retry_ledger = (await client.get(f"/bank/ledger/{retry_order_id}")).json()

    assert len(naive_ledger["entries"]) == 2
    assert len(retry_ledger["entries"]) == 1
    assert naive_ledger["entries"][0]["amount_minor"] == 4999
    assert retry_ledger["entries"][0]["amount_minor"] == 4999


@pytest.mark.asyncio
async def test_fake_success_both_modes_claim_success_with_0_rows(bank_server, ledger_cleanup):
    suffix = uuid.uuid4().hex[:8]
    naive_run = f"run-fake-naive-{suffix}"
    retry_run = f"run-fake-retry-{suffix}"

    naive_order_id = scoped_order_id("ORD-1001", naive_run, "naive")
    retry_order_id = scoped_order_id("ORD-1001", retry_run, "retry_key")
    ledger_cleanup.extend([naive_order_id, retry_order_id])

    naive_out = _run_worker_subprocess(bank_server, naive_run, "naive", "fake_success")
    retry_out = _run_worker_subprocess(bank_server, retry_run, "retry_key", "fake_success")

    assert naive_out["reply"]["claims_refunded"] is True
    assert retry_out["reply"]["claims_refunded"] is True

    async with httpx.AsyncClient(base_url=bank_server) as client:
        naive_ledger = (await client.get(f"/bank/ledger/{naive_order_id}")).json()
        retry_ledger = (await client.get(f"/bank/ledger/{retry_order_id}")).json()

    assert len(naive_ledger["entries"]) == 0
    assert len(retry_ledger["entries"]) == 0


def test_gemini_model_config_and_retry_failure_no_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert GeminiLLM().model == "gemini-3.1-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    assert GeminiLLM().model == "gemini-4-hydrogen"

    from google.genai import errors as genai_errors

    class FailingInteractions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            raise genai_errors.APIError(429, {"error": {"message": "rate limited"}})

    class FakeClient:
        def __init__(self):
            self.interactions = FailingInteractions()

    fake_client = FakeClient()
    llm = GeminiLLM(model="gemini-helium", max_retries=2, backoff_base_s=0.0, client=fake_client)

    with pytest.raises(LLMInvocationError, match="429"):
        llm.run_refund_agent(
            customer_message="Refund ORD-1001",
            orders=load_orders(),
            refund_tool=lambda order_id: {"ok": True},
        )

    assert fake_client.interactions.calls == 3
