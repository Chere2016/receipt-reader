"""Which clean-up steps and Tesseract page mode give the best OCR? Measured without any language model.

OCR recall: the share of the label's values that appear in the OCR text.
  amount  found if its digits appear as one number in the text ("45,500" -> a token reading 45500)
  name    found if some text line contains it closely (fuzzy partial ratio >= 80)
A value the OCR misses can't be extracted afterwards, so this is a ceiling for the OCR + text model pipeline.

  uv run python -m src.ocr_check        (validation receipts only; ~10 minutes)
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor

import cv2
from rapidfuzz import fuzz

from src.ocr import layout_text, preprocess, words
from src.receipt import TOTALS, amount, name_key, numbers

DATA = "data"
RESULTS = "outputs/results"
CONFIGS = {  # name: (clean-up steps, Tesseract page mode)
    "raw photo, psm 6": ([], 6),
    "gray, psm 6": (["gray"], 6),
    "+ crop, psm 6": (["gray", "crop"], 6),
    "+ deskew, psm 6": (["gray", "crop", "deskew"], 6),
    "+ upscale, psm 6": (["gray", "crop", "deskew", "upscale"], 6),
    "+ threshold, psm 6": (["gray", "crop", "deskew", "upscale", "threshold"], 6),
    "all steps, psm 4": (["gray", "crop", "deskew", "upscale", "threshold"], 4),
    "all steps, psm 11": (["gray", "crop", "deskew", "upscale", "threshold"], 11),
}


def recall(text, label):
    """(amounts found, amounts in label, names found, names in label) for one receipt."""
    tokens = {amount(t) for t in re.findall(r"\d[\d.,]*", text)}  # every number in the OCR text
    values = numbers(label)
    wanted = [values[f] for f in TOTALS if values[f] is not None] + [p for _, _, p in values["items"] if p]
    lines = [name_key(line) for line in text.splitlines()]
    names = [n for n, _, _ in values["items"] if n]
    found_names = sum(any(fuzz.partial_ratio(n, line) >= 80 for line in lines) for n in names)
    return sum(v in tokens for v in wanted), len(wanted), found_names, len(names)


def run(job):
    """OCR one receipt with one config (in a worker process)."""
    path, label_json, steps, psm = job
    from src.receipt import Receipt

    clean = preprocess(cv2.imread(path), steps)
    found = words(clean, psm)
    return recall(layout_text(found, clean.shape[1]), Receipt.model_validate_json(label_json))


def main():
    from src.receipt import load_split

    receipts = load_split(DATA, "validation")
    summary = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, (steps, psm) in CONFIGS.items():
            jobs = [(str(path), label.model_dump_json(), steps, psm) for path, label in receipts]
            totals = [sum(x) for x in zip(*pool.map(run, jobs))]
            summary[name] = {
                "amounts": round(totals[0] / totals[1], 3),
                "names": round(totals[2] / totals[3], 3),
            }
            print(
                f"{name:22} amounts {summary[name]['amounts']:.3f}  names {summary[name]['names']:.3f}",
                flush=True,
            )
    with open(f"{RESULTS}/ocr_check.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
