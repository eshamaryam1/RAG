"""Section-aware, token-budgeted chunking.

Chunk size and overlap are measured in tokens of the *embedding model's* tokenizer, so a
"512-token chunk" means the same thing to the chunker and to the embedder. Text is split
into paragraph units (headings start new sections), long paragraphs are split on sentence
boundaries, and units are packed greedily up to the budget. Overlap is carried as whole
trailing units (~overlap fraction of the budget) so sentences are never cut mid-way.

Each chunk is prefixed with a short contextual header (policy + section) which improves
retrieval for queries like "home insurance exclusions" whose wording rarely repeats the
policy name inside the clause itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .parser import Page

_HEADING_PATTERNS = [
    re.compile(r"^(section|part|chapter|schedule|annexure|appendix)\s+([ivxlc]+|\d+|[a-z])\b.*$", re.I),
    re.compile(r"^(general\s+)?(exclusions?|conditions?|definitions?|claims?(\s+procedure)?|"
               r"coverage|cover|benefits?|operative\s+clause|limits?\s+of\s+liability|"
               r"table\s+of\s+benefits|eligibility)\b[\s:\-]*$", re.I),
]


def is_heading(line: str) -> bool:
    s = line.strip().strip(":").strip()
    if not (3 <= len(s) <= 90) or s.endswith((".", ",", ";")):
        return False
    if any(p.match(s) for p in _HEADING_PATTERNS):
        return True
    letters = [c for c in s if c.isalpha()]
    words = s.split()
    return len(letters) >= 4 and len(words) <= 10 and sum(c.isupper() for c in letters) / len(letters) > 0.85


@dataclass
class Unit:
    text: str
    page: int
    section: str | None
    tokens: int


@dataclass
class Chunk:
    text: str
    page: int
    page_end: int
    section: str | None
    tokens: int
    index: int


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer

    import os
    path = os.getenv("TOKENIZER_PATH", "/models/tokenizer.json")
    if os.path.exists(path):
        return Tokenizer.from_file(path)
    return Tokenizer.from_pretrained(os.getenv("TOKENIZER_NAME", "BAAI/bge-small-en-v1.5"))


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


_SENT_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"'\d-])")


def _split_long(text: str, budget: int) -> list[str]:
    """Split an over-long paragraph into sentence groups under the budget; hard-wrap as last resort."""
    pieces, cur = [], ""
    for sent in _SENT_SPLIT.split(text):
        cand = f"{cur} {sent}".strip()
        if cur and count_tokens(cand) > budget:
            pieces.append(cur)
            cur = sent
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    out = []
    for p in pieces:
        if count_tokens(p) <= budget:
            out.append(p)
            continue
        words, buf = p.split(), []
        for w in words:
            buf.append(w)
            if count_tokens(" ".join(buf)) >= budget:
                out.append(" ".join(buf))
                buf = []
        if buf:
            out.append(" ".join(buf))
    return out


def to_units(pages: list[Page], budget: int) -> list[Unit]:
    units: list[Unit] = []
    section: str | None = None
    for page in pages:
        para: list[str] = []

        def flush() -> None:
            if not para:
                return
            text = re.sub(r"\s+", " ", " ".join(para)).strip()
            para.clear()
            if len(text) < 3:
                return
            for piece in _split_long(text, budget) if count_tokens(text) > budget else [text]:
                units.append(Unit(piece, page.number, section, count_tokens(piece)))

        for line in page.text.splitlines():
            if not line.strip():
                flush()
            elif is_heading(line):
                flush()
                section = re.sub(r"\s+", " ", line.strip().strip(":"))[:90].title()
                units.append(Unit(line.strip(), page.number, section, count_tokens(line)))
            else:
                para.append(line.strip())
        flush()
    return units


def chunk_document(pages: list[Page], doc_title: str, chunk_size: int, overlap: float) -> list[Chunk]:
    header_budget = 24
    budget = max(32, chunk_size - header_budget)
    overlap_tokens = int(chunk_size * overlap)
    units = to_units(pages, budget)

    chunks: list[Chunk] = []
    cur: list[Unit] = []
    cur_tokens = 0

    def emit() -> None:
        if not cur:
            return
        section = next((u.section for u in cur if u.section), None)
        header = f"[{doc_title}" + (f" | {section}" if section else "") + "]"
        body = "\n".join(u.text for u in cur)
        chunks.append(Chunk(text=f"{header}\n{body}", page=cur[0].page, page_end=cur[-1].page,
                            section=section, tokens=cur_tokens, index=len(chunks)))

    for unit in units:
        if cur and cur_tokens + unit.tokens > budget:
            emit()
            # carry trailing units as overlap
            carry: list[Unit] = []
            carried = 0
            for u in reversed(cur):
                if carried + u.tokens > overlap_tokens:
                    break
                carry.insert(0, u)
                carried += u.tokens
            if carried + unit.tokens > budget:  # never let overlap push a chunk past the budget
                carry, carried = [], 0
            cur, cur_tokens = carry, carried
        cur.append(unit)
        cur_tokens += unit.tokens
    emit()
    return chunks
