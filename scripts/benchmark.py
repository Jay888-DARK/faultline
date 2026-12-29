import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from app.db import create_pool
from app.orders import scoped_order_id

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "benchmark_results.json"
SUMMARY_PATH = ROOT / "data" / "benchmark_summary.json"

FAULTS: list[str | None] = [None, "lost_response", "fake_success", "crash_mid_task"]
MODES = ["naive", "retry_key", "faultline"]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def expected_gemini_calls(iterations: int) -> dict[str, int]:
    """Calculate expected real Gemini API calls for `iterations` per fault."""
    non_crash_per_iter = 2 + 2 + 1  # naive(2) + retry_key(2) + faultline(1)
    crash_per_iter = 3 + 3 + 1      # naive(1+2) + retry_key(1+2) + faultline(1+0)
    non_crash_total = 3 * iterations * non_crash_per_iter
    crash_total = 1 * iterations * crash_per_iter
    return {
        "iterations_per_fault": iterations,
        "non_crash_faults_calls": non_crash_total,
        "crash_mid_task_calls": crash_total,
        "total_expected_calls": non_crash_total + crash_total,
    }


def _start_local_server(llm_backend: str, backoff_s: float) -> tuple[subprocess.Popen, str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["FAULTLINE_LLM_BACKEND"] = llm_backend
    env["FAULTLINE_BACKOFF_S"] = str(backoff_s)
    env["RATE_LIMIT_PER_MIN"] = "10000"
    env["MAX_DAILY_LLM_CALLS"] = "10000"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        cwd=str(ROOT),
    )
    deadline = time.time() + 30.0
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                return proc, base_url
        except httpx.HTTPError:
            time.sleep(0.25)
    proc.terminate()
    raise RuntimeError(f"Server failed to start for backend={llm_backend}")


async def _cleanup_db(created_orders: list[str], created_keys: list[str]) -> None:
    if not created_orders and not created_keys:
        return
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


def _claim_matched(claims_refunded: bool, ledger_row_count: int) -> bool:
    return (claims_refunded and ledger_row_count == 1) or (not claims_refunded and ledger_row_count == 0)


def run_pass(llm_backend: str, iterations: int, backoff_s: float) -> list[dict[str, Any]]:
    proc, base_url = _start_local_server(llm_backend, backoff_s)
    records: list[dict[str, Any]] = []
    created_orders: list[str] = []
    created_keys: list[str] = []

    try:
        with httpx.Client(base_url=base_url, timeout=60.0) as client:
            for fault in FAULTS:
                fault_label = fault or "none"
                for it in range(1, iterations + 1):
                    t0 = time.monotonic()
                    try:
                        resp = client.post(
                            "/run",
                            json={"fault": fault, "mode": "all", "sample_index": 0},
                        )
                        wall_ms = int((time.monotonic() - t0) * 1000)
                        if resp.status_code != 200:
                            err_msg = f"HTTP {resp.status_code}: {resp.text}"
                            for mode in MODES:
                                records.append(
                                    {
                                        "backend": llm_backend,
                                        "fault": fault_label,
                                        "iteration": it,
                                        "mode": mode,
                                        "ledger_row_count": None,
                                        "email_count": None,
                                        "final_state": "HTTP_ERROR",
                                        "claims_refunded": None,
                                        "claim_matched_ledger": False,
                                        "duration_ms": wall_ms,
                                        "error": err_msg,
                                    }
                                )
                            print(f"[{llm_backend}] fault={fault_label} iter={it}/{iterations} ERROR: {err_msg}", flush=True)
                            continue

                        data = resp.json()
                        rid = data["run_id"]
                        for mode in MODES:
                            oid = scoped_order_id("ORD-1001", rid, mode)
                            created_orders.append(oid)
                            created_keys.append(f"refund:{rid}:{oid}")
                            r = data["results"][mode]
                            claimed = bool(r["reply"]["claims_refunded"])
                            rows = int(r["ledger_row_count"])
                            records.append(
                                {
                                    "backend": llm_backend,
                                    "fault": fault_label,
                                    "iteration": it,
                                    "mode": mode,
                                    "run_id": rid,
                                    "ledger_row_count": rows,
                                    "email_count": int(r["email_count"]),
                                    "final_state": r["final_state"],
                                    "claims_refunded": claimed,
                                    "claim_matched_ledger": _claim_matched(claimed, rows),
                                    "duration_ms": int(r["duration_ms"]),
                                    "error": None,
                                }
                            )
                        print(
                            f"[{llm_backend}] fault={fault_label} iter={it}/{iterations} OK ({data['total_duration_ms']} ms)",
                            flush=True,
                        )
                    except Exception as exc:
                        wall_ms = int((time.monotonic() - t0) * 1000)
                        for mode in MODES:
                            records.append(
                                {
                                    "backend": llm_backend,
                                    "fault": fault_label,
                                    "iteration": it,
                                    "mode": mode,
                                    "ledger_row_count": None,
                                    "email_count": None,
                                    "final_state": "EXCEPTION",
                                    "claims_refunded": None,
                                    "claim_matched_ledger": False,
                                    "duration_ms": wall_ms,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                        print(f"[{llm_backend}] fault={fault_label} iter={it}/{iterations} EXC: {exc}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        asyncio.run(_cleanup_db(created_orders, created_keys))

    return records


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(rec["fault"], rec["mode"])].append(rec)

    rows: list[dict[str, Any]] = []
    for fault in ("none", "lost_response", "fake_success", "crash_mid_task"):
        for mode in MODES:
            items = grouped.get((fault, mode), [])
            if not items:
                continue
            n = len(items)
            errors = [x for x in items if x["error"] is not None]
            ok_items = [x for x in items if x["error"] is None]
            matched = sum(1 for x in ok_items if x["claim_matched_ledger"])
            avg_rows = round(sum(x["ledger_row_count"] for x in ok_items) / len(ok_items), 2) if ok_items else None
            avg_emails = round(sum(x["email_count"] for x in ok_items) / len(ok_items), 2) if ok_items else None
            avg_ms = round(sum(x["duration_ms"] for x in items) / n)
            states = sorted({x["final_state"] for x in items})
            rows.append(
                {
                    "fault": fault,
                    "mode": mode,
                    "runs": n,
                    "errors": len(errors),
                    "matched_ledger": matched,
                    "avg_ledger_rows": avg_rows,
                    "avg_emails": avg_emails,
                    "avg_duration_ms": avg_ms,
                    "states": states,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="FaultLine benchmark runner")
    parser.add_argument("--scripted-iters", type=int, default=20)
    parser.add_argument("--gemini-iters", type=int, default=3)
    parser.add_argument("--skip-scripted", action="store_true")
    parser.add_argument("--skip-gemini", action="store_true")
    args = parser.parse_args()

    call_est = expected_gemini_calls(args.gemini_iters)
    print("Expected real Gemini calls:", json.dumps(call_est), flush=True)

    existing_raw: dict[str, Any] = {}
    if RAW_PATH.exists():
        existing_raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))

    if not args.skip_scripted:
        scripted_records = run_pass("scripted", args.scripted_iters, backoff_s=0.02)
    else:
        scripted_records = existing_raw.get("scripted", [])

    if not args.skip_gemini:
        gemini_records = run_pass("gemini", args.gemini_iters, backoff_s=0.2)
    else:
        gemini_records = existing_raw.get("gemini", [])

    raw_out = {
        "expected_gemini_calls": call_est,
        "scripted": scripted_records,
        "gemini": gemini_records,
    }
    RAW_PATH.write_text(json.dumps(raw_out, indent=2), encoding="utf-8")

    summary_out = {
        "expected_gemini_calls": call_est,
        "scripted_20x": summarize_records(scripted_records),
        "gemini_3x": summarize_records(gemini_records),
    }
    SUMMARY_PATH.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("Saved:", RAW_PATH, "and", SUMMARY_PATH, flush=True)


if __name__ == "__main__":
    main()
