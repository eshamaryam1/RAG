"""Document loading, OCR fallback and text cleaning.

Three of the five UBL policy wordings (Home, Motor, Personal Accident) are scanned images
with no text layer, so pages whose extracted text is (near) empty are rendered at 300 DPI
and OCR'd with Tesseract. Parsed pages are cached by document hash so re-indexing with
different chunking parameters never repeats OCR.
"""
from __future__ import annotations

import json
import os
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 80
OCR_DPI = 300


class ParseError(Exception):
    """Permanent failure: the document cannot be parsed (corrupt, empty, unsupported)."""


@dataclass
class Page:
    number: int          # 1-based
    text: str
    ocr: bool


def _ocr_page(pdf, index: int) -> str:
    import pytesseract

    page = pdf[index]
    image = page.render(scale=OCR_DPI / 72).to_pil().convert("L")
    return pytesseract.image_to_string(image, lang="eng", config="--psm 4")


def _load_pdf(path: Path) -> list[Page]:
    import pypdfium2 as pdfium
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        n_pages = len(reader.pages)
    except (PdfReadError, ValueError, OSError, Exception) as exc:  # pypdf raises many types
        raise ParseError(f"unreadable PDF: {type(exc).__name__}: {exc}") from exc
    if n_pages == 0:
        raise ParseError("PDF has no pages")

    pdf = None
    pages: list[Page] = []
    for i in range(n_pages):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            text = ""
        ocr = False
        if len(text.strip()) < MIN_TEXT_CHARS:
            if pdf is None:
                pdf = pdfium.PdfDocument(str(path))
            text = _ocr_page(pdf, i)
            ocr = True
        pages.append(Page(number=i + 1, text=text, ocr=ocr))
    return pages


def load_document(path: Path, cache_dir: Path, sha: str) -> list[Page]:
    cache_file = cache_dir / f"{sha}.json"
    if cache_file.exists():
        try:
            # re-apply cleaning so improvements to the cleaner reach cached (already OCR'd) documents
            return clean_pages([Page(**p) for p in json.loads(cache_file.read_text(encoding="utf-8"))])
        except (ValueError, TypeError):
            log.warning("corrupt parse cache entry ignored", extra={"cache_file": cache_file.name})
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = _load_pdf(path)
    elif suffix in {".txt", ".md"}:
        try:
            pages = [Page(number=1, text=path.read_text(encoding="utf-8"), ocr=False)]
        except UnicodeDecodeError as exc:
            raise ParseError(f"text file is not valid UTF-8: {exc}") from exc
    else:
        raise ParseError(f"unsupported file type {suffix}")
    pages = clean_pages(pages)
    if sum(len(p.text) for p in pages) < 200:
        raise ParseError("document contains no extractable text")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")   # atomic write: never leave a partial file
    tmp.write_text(json.dumps([asdict(p) for p in pages], ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, cache_file)
    return pages


# ----------------------------------------------------------------------------- cleaning
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,3}\s*(of\s*\d{1,3})?\s*$", re.I)
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "’": "'", "‘": "'", "“": '"', "”": '"',
              "–": "-", "—": "-", " ": " ", "•": "-", "": "-", "●": "-"}


def _normalise(text: str) -> str:
    # pypdf can emit lone UTF-16 surrogates for broken font maps; drop them.
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    for a, b in _LIGATURES.items():
        text = text.replace(a, b)
    text = re.sub(r"[^\S\n]+", " ", text)              # collapse spaces, keep newlines
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate across line breaks
    text = re.sub(r"[|_]{3,}", " ", text)                 # OCR table rules / underscores
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ocr_noise(line: str) -> bool:
    """Heuristic for OCR garbage from stamps, logos and signatures: mostly 1-2 letter
    fragments or mostly symbols. Real policy text rarely looks like that."""
    s = line.strip()
    if len(s) <= 2:
        return bool(s) and not s.isalnum()
    tokens = s.split()
    # no token with 3+ letters/digits: stray fragments such as "es i ©" or ". . :"
    if not any(sum(ch.isalnum() for ch in t) >= 3 for t in tokens):
        return True
    symbols = sum(1 for c in s if not (c.isalnum() or c.isspace()))
    if symbols / len(s) > 0.4:
        return True
    if len(tokens) >= 6:
        short = sum(1 for t in tokens if len(t.strip(".,;:()'\"")) <= 2)
        return short / len(tokens) > 0.55
    return False


def clean_pages(pages: list[Page]) -> list[Page]:
    """Normalise text and drop running headers/footers that repeat on most pages."""
    normed = [_normalise(p.text) for p in pages]
    line_counts: Counter[str] = Counter()
    for t in normed:
        line_counts.update({ln.strip().lower() for ln in t.splitlines() if 0 < len(ln.strip()) < 80})
    threshold = max(3, int(len(pages) * 0.6))
    boilerplate = {ln for ln, c in line_counts.items() if c >= threshold} if len(pages) >= 4 else set()
    out = []
    for p, t in zip(pages, normed):
        lines = [ln for ln in t.splitlines()
                 if ln.strip().lower() not in boilerplate and not _PAGE_NUM.match(ln)
                 and not (p.ocr and _ocr_noise(ln))]
        out.append(Page(number=p.number, text="\n".join(lines).strip(), ocr=p.ocr))
    return out
