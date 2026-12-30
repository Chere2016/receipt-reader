"""Tests for turning printed text into numbers, reading CORD labels, and the field scores."""

import pytest

from src.receipt import Item, Receipt, amount, from_label, name_key
from src.scoring import score, summarise


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("45,500", 45500),
        ("45.500", 45500),
        ("Rp 45.500", 45500),
        ("Rp. 1.213.000", 1213000),
        ("999999.99", 999999),  # cents are dropped
        ("12.00", 12),
        ("2x", 2),
        ("-5,000", 5000),  # discounts: the sign is not compared
        (["100,000", "100,000"], 100000),  # a label with a list: the first value
        ("", None),
        (None, None),
        ("free", None),
    ],
)
def test_amount(text, expected):
    assert amount(text) == expected


def test_name_key_ignores_case_and_punctuation():
    assert name_key(" Egg-Tart ") == "EGG TART" == name_key("EGG  TART.")


def test_from_label_handles_one_item_as_a_dict_and_list_values():
    label = {
        "menu": {"nm": "EGG TART", "cnt": "1", "price": "13,000"},  # one item: CORD stores a dict
        "sub_total": {"subtotal_price": ["13,000", "13,000"], "tax_price": "1,300"},
        "total": {"total_price": "14,300"},
    }
    receipt = from_label(label)
    assert receipt.items == [Item(name="EGG TART", count="1", price="13,000")]
    assert receipt.subtotal == "13,000" and receipt.tax == "1,300" and receipt.total == "14,300"
    assert receipt.cash is None


LABEL = Receipt(
    items=[
        Item(name="REAL GANACHE", count="1", price="16,500"),
        Item(name="EGG TART", count="1", price="13,000"),
    ],
    total="29,500",
    cash="50,000",
    change="20,500",
)


def test_a_perfect_prediction_scores_one():
    result = score(LABEL, LABEL)
    assert result["exact"] and result["all"].f1() == 1.0


def test_different_formatting_and_an_ocr_typo_still_match():
    predicted = Receipt(
        items=[Item(name="REAL GANACHF", price="16.500"), Item(name="Egg Tart", price="Rp 13.000")],
        total="29.500",
        cash="50.000",
        change="20.500",
    )
    assert score(predicted, LABEL)["exact"]


def test_a_wrong_price_an_invented_field_and_a_missing_field():
    predicted = Receipt(
        items=[
            Item(name="REAL GANACHE", price="16,000"),
            Item(name="EGG TART", price="13,000"),
        ],  # 1 wrong price
        total="29,500",
        tax="2,950",  # the receipt has no tax: invented
        cash="50,000",  # change is missing
    )
    result = score(predicted, LABEL)
    assert result["items"].tp == 1 and result["items"].fp == 1 and result["items"].fn == 1
    assert result["fields"]["tax"].fp == 1 and result["fields"]["change"].fn == 1
    assert result["fields"]["total"].tp == 1 and not result["exact"]


def test_each_label_item_is_matched_only_once():
    predicted = Receipt(items=[Item(name="EGG TART", price="13,000")] * 2)
    label = Receipt(items=[Item(name="EGG TART", price="13,000")])
    counts = score(predicted, label)["items"]
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 0)


def test_summary_per_field_accuracy_counts_only_receipts_with_that_field():
    no_cash = LABEL.model_copy(update={"cash": None, "change": None})
    summary = summarise([score(LABEL, LABEL), score(no_cash, no_cash)])
    assert summary["cash_n"] == 1 and summary["cash_acc"] == 1.0
    assert summary["total_n"] == 2 and summary["exact"] == 1.0
    assert summary["tax_acc"] is None  # no receipt prints a tax
