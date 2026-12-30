"""The receipt reader as a web service.

  uv run uvicorn src.api:app --port 8000        then open http://127.0.0.1:8000/docs to try it

  POST /extract   upload a receipt photo -> the fields as printed, the same fields as numbers, and timing
  GET  /health    is the service up, and are the models available in Ollama?

Checks before any model runs: the file must be a JPEG or PNG that really opens as an image, and at most
10 MB. A bad upload gets a clear 4xx error instead of a crash; a model failure is a 502.
"""

import io
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import ollama
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src import extract as extraction
from src.receipt import Receipt, numbers

MAX_BYTES = 10 * 1024 * 1024
TYPES = {"image/jpeg": ".jpg", "image/png": ".png"}

app = FastAPI(title="Receipt reader", description="Receipt photo in, checked JSON out.", version="0.1.0")


class Amounts(BaseModel):
    """The same fields as whole numbers (rupiah), ready for a database or a spreadsheet."""

    items: list[tuple[str, int | None, int | None]]
    subtotal: int | None = None
    tax: int | None = None
    service: int | None = None
    discount: int | None = None
    total: int | None = None
    cash: int | None = None
    change: int | None = None
    card: int | None = None


class Extraction(BaseModel):
    method: str
    receipt: Receipt  # values as printed
    amounts: Amounts  # values as numbers
    seconds: float


@app.get("/health")
def health():
    """Up, plus whether Ollama has the model. Ollama not running is reported, not raised."""
    try:
        installed = {m.model for m in ollama.list().models}
    except (ConnectionError, ollama.ResponseError):  # Ollama not running or not answering
        return {"status": "degraded", "ollama": False}
    return {
        "status": "ok",
        "ollama": True,
        "model": extraction.MODEL,
        "installed": extraction.MODEL in installed,
    }


@app.post("/extract", response_model=Extraction)
async def extract(
    file: Annotated[UploadFile, File(description="A receipt photo, JPEG or PNG")],
    method: Annotated[
        Literal["vision", "hybrid", "ocr"], Query(description="Which pipeline to use")
    ] = "vision",
):
    if file.content_type not in TYPES:
        raise HTTPException(415, f"Send a JPEG or PNG image, not {file.content_type}.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 10 MB.")
    try:
        Image.open(io.BytesIO(data)).verify()  # really an image, not just a file named .jpg
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a readable image.") from None
    # the pipelines read from a path (Tesseract and Ollama both take files); delete it right after
    with tempfile.NamedTemporaryFile(suffix=TYPES[file.content_type]) as tmp:
        tmp.write(data)
        tmp.flush()
        result = extraction.extract(Path(tmp.name), method)
    if result.error:
        raise HTTPException(502, f"The model could not read this receipt: {result.error}")
    values = numbers(result.receipt)
    return Extraction(
        method=method, receipt=result.receipt, amounts=Amounts(**values), seconds=round(result.seconds, 2)
    )
