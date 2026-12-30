"""Three ways to turn a receipt photo into a Receipt (the schema in src/receipt.py), all with local models.

  ocr     OpenCV clean-up + Tesseract text (with layout) -> the model writes the JSON from the text only
  vision  the vision-language model looks at the photo and writes the JSON
  hybrid  the vision model gets the photo AND the OCR text, as a hint it may correct

All three use the same model, instructions and schema: they differ only in what the model sees.
(A first try used the text model qwen3:4b-instruct for "ocr": with the JSON schema enforced it kept
writing zeros after the total ("23.000000..."), never reached cash and change, and scored F1 0.32.)
 Ollama's `format=` makes the model's output
follow the JSON schema (constrained decoding: tokens that would break the schema can't be chosen), and
Pydantic checks it again. If the model still fails, the result is an empty Receipt with the error kept,
so one bad receipt doesn't stop a run of 100.
"""

import time
from dataclasses import dataclass

import httpx
import ollama
from pydantic import ValidationError

from src.ocr import read
from src.receipt import Receipt

MODEL = "qwen3-vl:4b-instruct"  # reads images and text
# same input, same output; room for image + OCR text; at most 1500 answer tokens (11 items need ~700),
# so a model that starts repeating itself stops instead of writing until the timeout
OPTIONS = {"temperature": 0, "num_ctx": 8192, "num_predict": 1500}
TIMEOUT_SECONDS = 180  # a call that takes longer counts as a failure instead of hanging the run
_client = ollama.Client(timeout=TIMEOUT_SECONDS)

INSTRUCTIONS = """You read shop and restaurant receipts and fill in a JSON form.
- items: every item bought, in order. name as printed; count = the quantity printed for that line (null if
  none); price = the price printed at the right of that line.
- Copy every amount exactly as printed, with its separators, e.g. "45,500" or "45.500". Do not calculate.
- Use null for anything not printed on the receipt. Never invent a value.
- Below the items, read EVERY amount line and put it in its field. The words printed vary:
  subtotal: SUBTOTAL, SUB TOTAL, SUB-TOTAL, TOTAL ITEM (the sum before tax and service). Only if such a
            line is printed: never copy the total into subtotal.
  tax:      TAX, PB1, PB 1, PPN, PAJAK, VAT (often "10%")
  service:  SERVICE, SERVICE CHARGE, SC
  discount: DISC, DISCOUNT, POTONGAN
  total:    TOTAL, GRAND TOTAL, TOTAL BAYAR (the final amount to pay)
  cash:     CASH, TUNAI, BAYAR
  change:   CHANGE, KEMBALI, KEMBALIAN
  card:     the AMOUNT on the line that names a card or e-money (DEBIT, CREDIT, CARD, BCA, VISA, MASTER,
            OVO, GOPAY), never the card's name. A card payment is not cash.
  A tax of 0 that is printed is "0", not null.
- Skip shop name, address, date, table number and payment notes."""


@dataclass
class Result:
    receipt: Receipt
    seconds: float
    error: str | None = None
    ocr_text: str | None = None


def ask(model, prompt, image=None):
    """One model call that must return a Receipt."""
    message = {"role": "user", "content": prompt}
    if image:
        message["images"] = [str(image)]  # Ollama sends the picture to the vision encoder
    reply = _client.chat(
        model=model,
        messages=[{"role": "system", "content": INSTRUCTIONS}, message],
        format=Receipt.model_json_schema(),
        options=OPTIONS,
    )
    return Receipt.model_validate_json(reply["message"]["content"])


def extract(path, method="vision"):
    """Read one receipt with one method. Never raises for a bad model answer: returns it as an error."""
    started = time.perf_counter()
    text = None
    try:
        if method in ("ocr", "hybrid"):
            text, _, _ = read(path)
        if method == "ocr":
            receipt = ask(MODEL, f"OCR text of the receipt (may contain reading errors):\n\n{text}")
        elif method == "vision":
            receipt = ask(MODEL, "Fill in the form for this receipt.", image=path)
        elif method == "hybrid":
            hint = f"Fill in the form for this receipt. OCR text, which may contain reading errors:\n\n{text}"
            receipt = ask(MODEL, hint, image=path)
        else:
            raise ValueError(f"unknown method {method!r}")
        error = None
    except (ValidationError, ValueError, ollama.ResponseError, httpx.TimeoutException) as problem:
        receipt, error = Receipt(items=[]), f"{type(problem).__name__}: {problem}"[:300]
    return Result(receipt, time.perf_counter() - started, error, text)


def unload(model):
    """Free the model's GPU memory now, instead of after Ollama's 5-minute idle time."""
    _client.generate(model=model, prompt="", keep_alive=0)
