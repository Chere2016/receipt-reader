# Receipt reader: photo in, checked JSON out

A service that reads a photo of a shop or restaurant receipt and returns its items and totals as validated
JSON, ready for an expense app or a spreadsheet. It runs fully locally on a laptop GPU (8 GB) with a 4B
vision-language model, and every design choice is measured field by field on 100 labelled receipts that were
held back until the end.

```text
POST /extract  (receipt.jpg)
-> {"items": [["TRAD KY TOAST CARTE", null, 28182]], "subtotal": 28182, "tax": 2818, "total": 31000, "cash": 31000, ...}
```

## Results

Test set: 100 receipts from CORD-v2, run once after all choices were fixed on a separate validation set.
The same model (Qwen3-VL 4B) in all three methods; only its input differs.

| Method | The model sees | Overall F1 | Items F1 | Total | Tax | Cash | Fully correct receipts | Seconds |
|---|---|---|---|---|---|---|---|---|
| OCR | Tesseract text from the cleaned photo | 0.41 | 0.41 | 0.32 | 0.29 | 0.30 | 4% | 2.8 |
| **Vision** | **the photo** | **0.90** | **0.86** | **0.97** | **0.98** | **0.97** | **42%** | 4.9 |
| Hybrid | the photo and the OCR text | 0.87 | 0.83 | 0.94 | 0.93 | 0.91 | 33% | 5.5 |

Validation F1 for the vision method was 0.89, test 0.90: the tuning did not overfit.

![Test results](outputs/test_results.png)

**What I learned**
- **OCR was the bottleneck, not the language model.** On these phone photos Tesseract gets only about half of
  the amounts into its text (measured without any model), so the OCR method can't do better than that. The
  vision model reads the photo directly and finds 97% of totals.
- **Adding OCR text to the photo made things worse** (0.87 vs 0.90): the noisy text misleads the model more
  than it helps, and costs time.
- **The instructions mattered as much as the model.** Tax went from 0.15 to 0.94 on validation once the prompt
  listed the words actually printed on Indonesian receipts ("PB1", "PPN"; "TUNAI" = cash, "KEMBALI" = change).
  One version broke card amounts (0.07): listing card names made the model copy the name instead of the amount.
  Four versions were compared on validation; the best one was kept.
- **A smaller text model looped.** The first OCR method used Qwen3 4B (text only): with the JSON schema enforced
  it kept writing zeros ("23.000000...") and never reached cash and change (F1 0.32). One model for all three
  methods fixed it and made the comparison fair.

## How it works

```mermaid
flowchart LR
    P[Receipt photo] --> V{Method}
    V -- vision --> M
    V -- ocr / hybrid --> C[OpenCV<br/>grey, crop to the paper] --> T[Tesseract OCR<br/>words + boxes] --> L[Rebuild lines<br/>name ... price] --> M
    M[Qwen3-VL 4B via Ollama<br/>JSON schema enforced] --> J[Values as printed<br/>'Rp 45.500']
    J --> Y[Pydantic check] --> N[Code turns text into numbers<br/>45500] --> A[JSON answer]
```

- **Vision-language model (VLM):** a language model with an image encoder, so it can read a photo directly.
  Qwen3-VL 4B runs locally through Ollama in about 4 GB of GPU memory.
- **Constrained JSON:** the JSON schema from the Pydantic model is given to Ollama, which only lets the model
  write tokens that keep the output valid against it. Pydantic checks the result again.
- **Values are copied as printed, and code converts them.** Rupiah amounts are written "45,500", "45.500" or
  "Rp 45.500"; asking a 4B model to convert them invites mistakes, so `amount()` does it the same way for
  predictions and labels.
- **OCR and layout:** OpenCV makes the photo grey and crops it to the paper; Tesseract returns every word with
  its box and line, and the lines are rebuilt with their spacing so an item name and its price stay on one line.

![OCR steps](outputs/ocr_steps.jpg)
*Left: photo. Middle: grey and cropped, with Tesseract's word boxes. Right: all clean-up steps (deskew,
upscale, adaptive threshold): it removes the shadow, but on the validation set these steps broke thin digits
and found fewer amounts, so only grey + crop is used. Receipt image from CORD-v2 (Clova AI, CC BY 4.0); shop names
and addresses are blurred in the dataset.*

## How it is measured

- **Data:** [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Clova AI, CC BY 4.0): photos of
  real Indonesian receipts with labelled items and totals. 100 validation receipts to build and tune, 100 test
  receipts run once at the end.
- **Fields:** 8 totals (subtotal, tax, service, discount, total, cash, change, card), each right only if the
  number is exactly equal. A value for a field the receipt does not print counts as an error (invented).
- **Items:** right if the name is close (fuzzy ratio >= 80, so "PIZZA T0AST" still matches) and the price is
  exactly equal; each label item can be matched once. Quantities are not scored.
- **F1** combines precision (of the values given, how many are right) and recall (of the values on the
  receipt, how many were found). **Fully correct** = every value right and nothing invented.
- Full report with the OCR study, the prompt versions and the failures: [notebooks/report.ipynb](notebooks/report.ipynb).

## Running safely on a laptop

The evaluation runs 300 model calls per split. Three problems showed up and are handled in code:
- **Endless answers:** a model stuck repeating "0000..." is stopped after 1,500 tokens, and every call has a
  3-minute timeout; such a receipt is scored as a failure, not retried forever.
- **A slow memory leak:** the Ollama model process grew by about 50 MB per request (1.5 GB to 2.2 GB in 15
  receipts). The evaluation measures it and restarts the model above 2 GB; results don't change (temperature 0).
- **Interruptions:** every receipt is saved as soon as it is read, and a run resumes where it stopped. Before
  each receipt free RAM is checked (stop cleanly below 1 GB), and free GPU memory before a model loads.

## Project layout

| Path | What it does |
|---|---|
| [get_data.py](get_data.py) | downloads the CORD validation and test receipts |
| [src/receipt.py](src/receipt.py) | the schema, `amount()` for printed numbers, CORD labels to the schema |
| [src/scoring.py](src/scoring.py) | field and item matching, precision, recall, F1 |
| [src/ocr.py](src/ocr.py) | OpenCV clean-up steps, Tesseract words and boxes, line rebuilding |
| [src/ocr_check.py](src/ocr_check.py) | which clean-up steps help OCR (no model needed) |
| [src/extract.py](src/extract.py) | the three methods and the instructions |
| [src/evaluate.py](src/evaluate.py) | runs a split, with resume and memory and GPU guards |
| [src/api.py](src/api.py) | FastAPI service: `POST /extract`, `GET /health` |
| [tests/](tests) | 24 tests: number parsing, labels, scoring, the API with a fake model; run in CI |

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), Tesseract
(`sudo apt install tesseract-ocr`) and an NVIDIA GPU with about 6 GB free (it also runs on CPU, slowly).

```bash
uv sync                                       # install the dependencies
ollama pull qwen3-vl:4b-instruct              # the model (3.3 GB)
uv run python get_data.py                     # 200 receipts (~0.5 GB) into data/
uv run uvicorn src.api:app --port 8000        # then open http://127.0.0.1:8000/docs and upload a photo

uv run python -m src.ocr_check                # OCR study on validation (~10 min, CPU)
uv run python -m src.evaluate validation      # three methods on validation (~25 min)
uv run python -m src.evaluate test            # the reported numbers
uv run pytest                                 # tests
```

The API checks every upload before a model runs: JPEG or PNG only (415 otherwise), at most 10 MB (413), and it
must really open as an image (400). A model failure returns 502 with the reason.

## Limitations and next steps

**Limitations**
- **One kind of document.** CORD has receipts from Indonesian shops and restaurants only; other countries,
  languages, invoices or forms would need new labelled data to measure.
- **Subtotal copied from the total.** On 32 of 100 test receipts with no subtotal line, the model copied the
  total into subtotal; this is the main reason only 42% of receipts are fully correct. Code can't drop it
  safely, because some receipts do print a subtotal equal to the total.
- **Extra items.** Option lines ("- Sedang"), tax lines and member discounts are sometimes listed as items
  (57 extra items against 233 right on test). Quantities are not scored.
- **Small test set.** 100 receipts: one receipt is one point of "fully correct"; differences of 2 or 3 points
  are noise. The instructions were tuned on 100 validation receipts.
- **Speed.** About 5 seconds per receipt on a laptop GPU, one at a time; no batching or queue.
- **No container or live demo.** It needs a GPU and Ollama; hosting would need a GPU server.

**Next steps**
- Check the numbers in code: items should add up to the subtotal, subtotal + tax + service to the total, and
  cash minus total to the change. A mismatch can flag a receipt for review or trigger a second read.
- Fine-tune the model with LoRA on the 800 CORD training receipts, as in my LoRA lab, and compare with the prompt.
- Return a confidence per field, so an app can ask the user to confirm uncertain values.
- A Dockerfile with Ollama as a second service, and a small upload page.
