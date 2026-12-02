"""Checks the pipeline runs before every deployment. If any test fails, nothing is deployed.

The behavior tests use the six descriptions from the Week 5 capstone report (Part 7), so a new
model or code change that breaks a known-good answer is caught before it reaches the endpoint.
"""
import json

import pytest

import serve

client = serve.app.test_client()


def post(payload):
    r = client.post("/invocations", data=json.dumps(payload), content_type="application/json")
    return r, (r.get_json() if r.is_json else None)


# ---- preprocessing must match training exactly ----------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("SQ *STARBUCKS #4412 SEATTLE WA", "sq starbucks seattle wa"),
    ("IRS TREAS 310 TAX REF", "irs treas tax ref"),
    ("Barnes & Noble", "barnes & noble"),
    ("  POS_DEBIT  ", "pos debit"),
])
def test_clean_text_matches_training(raw, expected):
    assert serve.clean_text(raw) == expected


# ---- the container contract SageMaker relies on ---------------------------------------------
def test_ping_returns_200():
    assert client.get("/ping").status_code == 200


def test_single_and_batch_requests():
    r, body = post({"text": "SQ *STARBUCKS #4412 SEATTLE WA"})
    assert r.status_code == 200 and len(body["predictions"]) == 1
    r, body = post({"instances": ["DOLLAR TREE #2231 AUSTIN TX", "IRS TREAS 310 TAX REF"]})
    assert r.status_code == 200 and len(body["predictions"]) == 2


def test_plain_text_lines():
    r = client.post("/invocations", data="STARBUCKS\nIRS TREAS 310 TAX REF\n", content_type="text/plain")
    assert r.status_code == 200 and len(r.get_json()["predictions"]) == 2


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"instances": []}, {"instances": [123]}])
def test_bad_requests_get_400(payload):
    r, _ = post(payload)
    assert r.status_code == 400


def test_batch_limit():
    r, _ = post({"instances": ["starbucks"] * (serve.MAX_BATCH + 1)})
    assert r.status_code == 400


def test_response_shape():
    _, body = post({"text": "SQ *STARBUCKS #4412 SEATTLE WA"})
    p = body["predictions"][0]
    assert set(p) == {"input", "category", "confidence", "needs_review", "top_words"}
    assert 0.0 <= p["confidence"] <= 1.0
    assert all(not w["word"].startswith(("word__", "char__")) for w in p["top_words"])


# ---- model behavior gate: known answers from the Week 5 report -------------------------------
@pytest.mark.parametrize("text, category", [
    ("SQ *STARBUCKS #4412 SEATTLE WA", "Food & Dining"),
    ("DOLLAR TREE #2231 AUSTIN TX", "Shopping & Retail"),
    ("IRS TREAS 310 TAX REF", "Government & Legal"),
    ("CHKCARD STRBUCKS 4412", "Food & Dining"),          # misspelled: char features must still work
])
def test_known_merchants_are_auto_filed(text, category):
    _, body = post({"text": text})
    p = body["predictions"][0]
    assert p["category"] == category
    assert p["needs_review"] is False


@pytest.mark.parametrize("text", ["ZXQ 99381 UNKNOWN", "WALGREENS #8780"])
def test_uncertain_inputs_go_to_review(text):
    _, body = post({"text": text})
    assert body["predictions"][0]["needs_review"] is True
