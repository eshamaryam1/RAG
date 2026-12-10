"""Fast unit tests (no Docker needed): chunking, cleaning, metric math, redaction.

    pip install -r tests/requirements.txt && pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "services" / "ingestion"), str(ROOT / "services" / "common"), str(ROOT / "evaluation")]

from app.chunker import chunk_document, count_tokens, is_heading  # noqa: E402
from app.parser import Page, clean_pages  # noqa: E402
from llm_judge import average_precision, cosine  # noqa: E402
from ragcommon.logging import redact  # noqa: E402

TEXT = "\n".join(
    ["GENERAL EXCLUSIONS"] + [f"Clause {i}. The Company shall not be liable for loss number {i} arising from cause {i}." for i in range(60)]
    + ["", "CLAIMS PROCEDURE"] + [f"Step {i}: the insured must submit document {i} within 14 days." for i in range(40)]
)


def pages() -> list[Page]:
    half = len(TEXT) // 2
    return [Page(1, TEXT[:half], False), Page(2, TEXT[half:], False)]


def test_headings():
    assert is_heading("GENERAL EXCLUSIONS")
    assert is_heading("Section II - Third Party Liability")
    assert not is_heading("The Company shall not be liable for any loss.")


def test_chunks_respect_token_budget():
    for size in (128, 256, 512):
        chunks = chunk_document(pages(), "Motor Insurance Policy", size, 0.1)
        assert chunks, size
        assert all(count_tokens(c.text) <= size + 8 for c in chunks), size  # header slack


def test_overlap_increases_chunk_count():
    n0 = len(chunk_document(pages(), "T", 128, 0.0))
    n20 = len(chunk_document(pages(), "T", 128, 0.2))
    assert n20 >= n0


def test_sections_and_pages_tracked():
    chunks = chunk_document(pages(), "Motor Insurance Policy", 128, 0.1)
    assert chunks[0].section and "Exclusions" in chunks[0].section
    assert any(c.section and "Claims" in c.section for c in chunks)
    assert {c.page for c in chunks} <= {1, 2}
    assert chunks[0].text.startswith("[Motor Insurance Policy | ")


def test_clean_removes_running_headers():
    ps = [Page(i, f"UBL INSURERS LIMITED\nBody text of page {i} with content.\n{i}", False) for i in range(1, 6)]
    cleaned = clean_pages(ps)
    assert all("UBL INSURERS LIMITED" not in p.text for p in cleaned)
    assert all("Body text" in p.text for p in cleaned)


def test_metric_math():
    assert average_precision([1, 1, 0]) == 1.0
    assert abs(average_precision([0, 1]) - 0.5) < 1e-9
    assert average_precision([0, 0]) == 0.0
    assert abs(cosine([1, 0], [1, 0]) - 1) < 1e-9


def test_redaction():
    s = redact("calling with key gsk_ABCDEFGHIJKLMNOPQRSTUV and Authorization: Bearer abcdefghijklmnop")
    assert "ABCDEFGHIJ" not in s and "abcdefghijklmnop" not in s


def test_ocr_noise_and_surrogates_removed():
    ocr_text = "=\n« . . :\nes i ©\nWarranted that the building is built of fire proof walls.\n" \
               "a b c d e f g h ij kl"
    out = clean_pages([Page(1, ocr_text, True)])[0].text
    assert "Warranted that the building" in out
    assert "©" not in out and "a b c d e f" not in out
    # lone UTF-16 surrogates from broken PDF font maps must not survive (they break UTF-8 writes)
    text = clean_pages([Page(1, "Delay benefit \ud83d applies after 2 hours of delay.", False)])[0].text
    text.encode("utf-8")
    assert "Delay benefit" in text
