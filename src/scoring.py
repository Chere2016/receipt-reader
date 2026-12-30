"""Field-level scores: how many values of a predicted receipt match the label.

  totals   each of the 8 totals (subtotal, tax, ..., total, cash, change, card) is one field. A field the
           label has: correct if the predicted number is equal (true positive), else a miss. A field the
           label lacks but the model filled in: a false positive (the model invented a value).
  items    a predicted item matches a label item when the names are similar (fuzzy ratio >= 80, so an OCR
           typo like "PIZZA T0AST" still matches) and the price is exactly equal. Each label item can be
           matched once.

From those counts: precision (of the values the model gave, how many are right), recall (of the values on
the receipt, how many were found) and F1 (their balance), the usual measure for this kind of extraction.
"""

from dataclasses import dataclass

from rapidfuzz import fuzz

from src.receipt import TOTALS, numbers

NAME_SIMILARITY = 80  # 0-100; below this two names are different items


@dataclass
class Counts:
    """True positives, false positives, false negatives. Adding two Counts adds the numbers."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other):
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    def f1(self):
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def field_counts(predicted, label, field):
    """Counts for one total field (numbers already parsed)."""
    p, t = predicted[field], label[field]
    if t is None:
        return Counts(fp=int(p is not None))  # invented a value the receipt doesn't have
    if p == t:
        return Counts(tp=1)
    return Counts(fn=1, fp=int(p is not None))  # missed, and a wrong value given counts against precision too


def item_counts(predicted_items, label_items):
    """Greedy matching: each predicted item takes the most similar unmatched label item with the same price."""
    left = list(label_items)
    tp = 0
    for name, _count, price in predicted_items:
        options = [(fuzz.ratio(name, n), k) for k, (n, _c, p) in enumerate(left) if p == price]
        best = max(options, default=(0, None))
        if best[0] >= NAME_SIMILARITY:
            tp += 1
            left.pop(best[1])
    return Counts(tp=tp, fp=len(predicted_items) - tp, fn=len(left))


def score(predicted, label):
    """Scores for one receipt (both are Receipt objects): per-field correctness and the counts."""
    p, t = numbers(predicted), numbers(label)
    result = {
        "fields": {f: field_counts(p, t, f) for f in TOTALS},
        "items": item_counts(p["items"], t["items"]),
    }
    counts = sum(result["fields"].values(), Counts()) + result["items"]
    result["all"] = counts
    result["exact"] = counts.fp == 0 and counts.fn == 0  # every value right, nothing invented
    return result


def summarise(scores):
    """Means over many receipts: overall F1, items F1, totals F1, exact receipts, and accuracy per field."""
    fields = sum((sum(s["fields"].values(), Counts()) for s in scores), Counts())
    items = sum((s["items"] for s in scores), Counts())
    summary = {
        "f1": (fields + items).f1(),
        "items_f1": items.f1(),
        "totals_f1": fields.f1(),
        "exact": sum(s["exact"] for s in scores) / len(scores),
    }
    for field in TOTALS:  # accuracy on the receipts that print this field
        present = [s["fields"][field] for s in scores if s["fields"][field].tp + s["fields"][field].fn]
        summary[f"{field}_acc"] = sum(c.tp for c in present) / len(present) if present else None
        summary[f"{field}_n"] = len(present)
    return summary
