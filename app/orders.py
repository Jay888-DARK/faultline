import json
from dataclasses import dataclass
from pathlib import Path

_ORDERS_PATH = Path(__file__).resolve().parent.parent / "data" / "orders.json"

_CURRENCY_SYMBOLS = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
}


@dataclass(frozen=True)
class OrderRecord:
    base_order_id: str
    customer_name: str
    item: str
    amount_minor: int
    currency: str


def format_money(amount_minor: int, currency: str) -> str:
    """Format integer minor units using the order's currency (never floats for math)."""
    major, minor = divmod(abs(amount_minor), 100)
    sign = "-" if amount_minor < 0 else ""
    symbol = _CURRENCY_SYMBOLS.get(currency.upper())
    if symbol:
        return f"{sign}{symbol}{major}.{minor:02d}"
    return f"{sign}{currency.upper()} {major}.{minor:02d}"


def load_orders(path: Path | None = None) -> list[OrderRecord]:
    target = path or _ORDERS_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [
        OrderRecord(
            base_order_id=item["base_order_id"],
            customer_name=item["customer_name"],
            item=item["item"],
            amount_minor=int(item["amount_minor"]),
            currency=item["currency"],
        )
        for item in raw
    ]


def get_order(base_order_id: str, path: Path | None = None) -> OrderRecord:
    for order in load_orders(path):
        if order.base_order_id == base_order_id:
            return order
    raise KeyError(f"Unknown base_order_id: {base_order_id}")


def scoped_order_id(base_order_id: str, run_id: str, mode: str) -> str:
    """Return a unique order_id per run and mode so ledger rows never mix."""
    return f"{base_order_id}-{run_id}-{mode}"
