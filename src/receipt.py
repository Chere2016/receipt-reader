"""What we extract from a receipt (the schema), and how text like "Rp 45.500" becomes a number.

The models fill in the Receipt schema with values copied as printed ("45,500"). Code, not the model,
turns them into numbers with amount(): small models often break thousands separators when they convert.
The CORD labels go through the same function, so a prediction and a label are compared the same way.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

# the totals we extract, with the CORD label each comes from: (part of the label, key)
TOTALS = {
    "subtotal": ("sub_total", "subtotal_price"),
    "tax": ("sub_total", "tax_price"),
    "service": ("sub_total", "service_price"),
    "discount": ("sub_total", "discount_price"),
    "total": ("total", "total_price"),
    "cash": ("total", "cashprice"),
    "change": ("total", "changeprice"),
    "card": ("total", "creditcardprice"),
}


class Item(BaseModel):
    """One line bought: as printed on the receipt."""

    name: str = Field(description="Item name as printed, e.g. 'EGG TART'")
    count: str | None = Field(
        default=None, description="Quantity as printed, e.g. '2' or '2x'; null if not shown"
    )
    price: str | None = Field(
        default=None, description="Line price as printed, e.g. '26,000'; null if not shown"
    )


class Receipt(BaseModel):
    """Everything we read from one receipt. A value not printed on the receipt is null."""

    items: list[Item] = Field(description="Every item bought, top to bottom")
    subtotal: str | None = Field(default=None, description="Subtotal before tax and service")
    tax: str | None = Field(default=None, description="Tax amount (PB1, PPN, VAT, tax)")
    service: str | None = Field(default=None, description="Service charge amount")
    discount: str | None = Field(default=None, description="Discount amount")
    total: str | None = Field(default=None, description="Total to pay (grand total)")
    cash: str | None = Field(default=None, description="Cash paid")
    change: str | None = Field(default=None, description="Change given back")
    card: str | None = Field(default=None, description="Amount paid by card")


def first(value):
    """A few labels hold a list of values ("100,000", "100,000"); the first one is the printed amount."""
    while isinstance(value, list):
        value = value[0] if value else None
    return value


def amount(text):
    """Text as printed -> whole number, or None. '45,500', '45.500', 'Rp 45.500' -> 45500; '12.00' -> 12."""
    text = first(text)
    if text is None:
        return None
    text = str(text).strip()
    text = re.sub(r"[.,]\d{2}$", "", text)  # cents at the end ('999999.99'): rupiah have no cents to compare
    digits = re.sub(r"\D", "", text)  # drop 'Rp', spaces, separators, minus signs, 'x'
    return int(digits) if digits else None


def name_key(text):
    """Item name for matching: capitals, letters and digits only, single spaces. 'Egg-Tart ' -> 'EGG TART'."""
    text = first(text) or ""
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", str(text).upper()).split())


def numbers(receipt):
    """A Receipt -> plain numbers for scoring: {'items': [(name, count, price)], 'total': 45500, ...}."""
    result = {field: amount(getattr(receipt, field)) for field in TOTALS}
    result["items"] = [(name_key(i.name), amount(i.count), amount(i.price)) for i in receipt.items]
    return result


def from_label(label):
    """A CORD label (gt_parse) -> Receipt, with values as printed, so it is scored like a prediction."""
    menu = label.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu  # one item is stored as a dict, not a list
    items = [
        Item(name=str(first(m.get("nm")) or ""), count=first(m.get("cnt")), price=first(m.get("price")))
        for m in menu
        if m.get("nm")  # a few entries are only a sub-line or a price without a name
    ]
    values = {}
    for field, (part, key) in TOTALS.items():
        section = label.get(part, {})
        value = first(section.get(key)) if isinstance(section, dict) else None
        values[field] = None if value is None else str(value)
    return Receipt(items=items, **values)


def load_split(data, split):
    """[(image path, label Receipt)] for one split, in file order."""
    folder = Path(data) / split
    return [
        (path, from_label(json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))))
        for path in sorted(folder.glob("*.jpg"))
    ]
