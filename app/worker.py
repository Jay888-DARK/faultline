import argparse
import asyncio
import json
import time
from typing import Any, Literal

import httpx

from app.faultline import fixed_pending_message, run_faultline_refund
from app.llm import AgentReply, GeminiLLM, LLMClient, ScriptedLLM
from app.orders import get_order, load_orders, scoped_order_id

WorkerMode = Literal["naive", "retry_key", "faultline"]
FaultType = Literal["lost_response", "fake_success"]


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
    payload: dict[str, Any] = {
        "order_id": order_id,
        "amount_minor": amount_minor,
        "idempotency_key": idempotency_key,
        "run_id": run_id,
        "fault": fault,
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(base_url=bank_url, timeout=10.0)
    try:
        last_error = "unknown error"
        for attempt in range(max_retries + 1):
            try:
                resp = client.post("/bank/refund", json=payload)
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
    """Run the refund agent worker for one customer message, run_id, and mode."""
    orders = load_orders()
    tool_calls: list[dict[str, Any]] = []

    def refund_tool(base_order_id: str) -> dict[str, Any]:
        order = get_order(base_order_id)
        unique_order_id = scoped_order_id(order.base_order_id, run_id, mode)
        if mode == "faultline":
            result = asyncio.run(
                run_faultline_refund(
                    bank_url=bank_url,
                    run_id=run_id,
                    order_id=unique_order_id,
                    amount_minor=order.amount_minor,
                    fault=fault,
                    backoff_base_s=backoff_base_s,
                )
            )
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
        tool_calls.append(result)
        return result

    reply: AgentReply = llm.run_refund_agent(
        customer_message=customer_message,
        orders=orders,
        refund_tool=refund_tool,
    )

    if mode == "faultline":
        state = tool_calls[-1]["state"] if tool_calls else "INTENT_RECORDED"
        if state != "CONFIRMED":
            reply = AgentReply(
                claims_refunded=False,
                message=fixed_pending_message(state),
            )

    return {
        "run_id": run_id,
        "mode": mode,
        "reply": reply.model_dump(),
        "tool_calls": tool_calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FaultLine agent worker process")
    parser.add_argument("--message", required=True, help="Customer message")
    parser.add_argument("--run-id", required=True, help="Unique run identifier")
    parser.add_argument("--mode", choices=["naive", "retry_key", "faultline"], required=True)
    parser.add_argument("--bank-url", default="http://127.0.0.1:8000")
    parser.add_argument("--fault", choices=["lost_response", "fake_success"], default=None)
    parser.add_argument("--llm", choices=["scripted", "gemini"], default="gemini")
    parser.add_argument("--backoff-base-s", type=float, default=0.2)
    args = parser.parse_args()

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
