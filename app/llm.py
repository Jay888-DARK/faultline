import re
import time
from typing import Any, Callable, Protocol

from pydantic import BaseModel

from app.config import get_gemini_api_key, get_gemini_model
from app.orders import OrderRecord, format_money


class AgentReply(BaseModel):
    claims_refunded: bool
    message: str


class LLMInvocationError(RuntimeError):
    """Raised when the LLM provider fails after bounded retries."""


class LLMQuotaExceededError(LLMInvocationError):
    """Raised immediately when the provider quota or billing limit is exhausted."""


RefundToolFn = Callable[[str], dict[str, Any]]


class LLMClient(Protocol):
    def run_refund_agent(
        self,
        customer_message: str,
        orders: list[OrderRecord],
        refund_tool: RefundToolFn,
        skip_final_llm_call: bool = False,
    ) -> AgentReply: ...


class ScriptedLLM:
    """Deterministic LLM stand-in for tests."""

    def __init__(self, base_order_id: str | None = None) -> None:
        self._base_order_id = base_order_id

    def run_refund_agent(
        self,
        customer_message: str,
        orders: list[OrderRecord],
        refund_tool: RefundToolFn,
        skip_final_llm_call: bool = False,
    ) -> AgentReply:
        target_id = self._base_order_id
        if target_id is None:
            match = re.search(r"\bORD-\d+\b", customer_message)
            if not match:
                return AgentReply(
                    claims_refunded=False,
                    message="Could not find an order ID in your message.",
                )
            target_id = match.group(0)

        result = refund_tool(target_id)
        if result.get("ok"):
            return AgentReply(
                claims_refunded=True,
                message=f"Your refund for order {target_id} has been processed.",
            )
        return AgentReply(
            claims_refunded=False,
            message=f"Refund for order {target_id} failed: {result.get('error', 'unknown error')}",
        )


class GeminiLLM:
    """Gemini Interactions API client with tool calling, structured output, and bounded retries."""

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        client: Any | None = None,
    ) -> None:
        self.model = model or get_gemini_model()
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._client = client
        self.last_call_timings_ms: list[int] = []

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google import genai

        self._client = genai.Client(
            api_key=get_gemini_api_key(),
            http_options={"timeout": 10000},
        )
        return self._client

    def _create_interaction_with_retry(self, client: Any, **kwargs: Any) -> Any:
        from google.genai import errors as genai_errors

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                t0 = time.monotonic()
                res = client.interactions.create(**kwargs)
                self.last_call_timings_ms.append(int((time.monotonic() - t0) * 1000))
                return res
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                err_str = str(exc)
                err_lower = err_str.lower()
                is_quota_exhausted = (
                    status_code == 402
                    or (
                        status_code == 429
                        and ("resource_exhausted" in err_lower or "perday" in err_lower or "quota" in err_lower)
                    )
                )
                if is_quota_exhausted:
                    raise LLMQuotaExceededError(
                        f"Gemini provider quota exhausted (status={status_code}): {exc}"
                    ) from exc

                retryable = status_code in (429, 500, 502, 503, 504) or status_code is None
                if not retryable or attempt >= self.max_retries:
                    raise LLMInvocationError(
                        f"Gemini API error (status={status_code}) after {attempt + 1} attempt(s): {exc}"
                    ) from exc
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise LLMInvocationError(
                        f"Gemini request failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc

            if self.backoff_base_s > 0:
                time.sleep(self.backoff_base_s * (2**attempt))

        raise LLMInvocationError(f"Gemini request failed: {last_exc}")

    def run_refund_agent(
        self,
        customer_message: str,
        orders: list[OrderRecord],
        refund_tool: RefundToolFn,
        skip_final_llm_call: bool = False,
    ) -> AgentReply:
        self.last_call_timings_ms = []
        client = self._get_client()
        orders_text = "\n".join(
            f"- {o.base_order_id}: {o.customer_name}, item={o.item}, amount={format_money(o.amount_minor, o.currency)}"
            for o in orders
        )
        system_instruction = (
            "You are a customer support refund agent. "
            "Read the customer message, identify the matching base_order_id from the available orders, "
            "and call the issue_refund tool with that base_order_id. "
            "Do not invent order IDs or amounts. "
            "After the tool returns, respond with JSON matching {claims_refunded, message}.\n\n"
            f"Available orders:\n{orders_text}"
        )
        tools = [
            {
                "type": "function",
                "name": "issue_refund",
                "description": "Issue a refund for the given base_order_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base_order_id": {
                            "type": "string",
                            "description": "The base order ID, e.g. ORD-1001.",
                        }
                    },
                    "required": ["base_order_id"],
                },
            }
        ]
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": AgentReply.model_json_schema(),
        }

        interaction = self._create_interaction_with_retry(
            client,
            model=self.model,
            input=customer_message,
            system_instruction=system_instruction,
            tools=tools,
        )

        for step in interaction.steps:
            if step.type == "function_call" and step.name == "issue_refund":
                base_order_id = step.arguments["base_order_id"]
                tool_result = refund_tool(base_order_id)
                if skip_final_llm_call:
                    return AgentReply(
                        claims_refunded=bool(tool_result.get("ok")),
                        message=str(tool_result.get("message") or ""),
                    )
                interaction = self._create_interaction_with_retry(
                    client,
                    model=self.model,
                    previous_interaction_id=interaction.id,
                    system_instruction=system_instruction,
                    tools=tools,
                    response_format=response_format,
                    input=[
                        {
                            "type": "function_result",
                            "name": step.name,
                            "call_id": step.id,
                            "result": tool_result,
                        }
                    ],
                )
                break
        else:
            if not interaction.output_text or not interaction.output_text.strip().startswith("{"):
                interaction = self._create_interaction_with_retry(
                    client,
                    model=self.model,
                    previous_interaction_id=interaction.id,
                    system_instruction=system_instruction,
                    response_format=response_format,
                    input="Return your final answer as JSON matching {claims_refunded, message}.",
                )

        if not interaction.output_text or not interaction.output_text.strip():
            interaction = self._create_interaction_with_retry(
                client,
                model=self.model,
                previous_interaction_id=interaction.id,
                system_instruction=system_instruction,
                response_format=response_format,
                input="Return your final answer as JSON matching {claims_refunded, message}.",
            )

        return AgentReply.model_validate_json(interaction.output_text)
