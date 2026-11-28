"""Heading-aware, non-overlapping paragraph packing.

Design constraints (see ARCHITECTURE.md §2.1):
* every chunk belongs to exactly one section of one document;
* chunks never overlap, so each passage has exactly one chunk id;
* chunk length is bounded by ``max_words``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_UNDERLINE = re.compile(r"^([*=\-~^\"+#])\1{2,}\s*$")


@dataclass
class Block:
    """A paragraph with the section heading it falls under."""
    section: str
    text: str


_TABLE_RULE = re.compile(r"^\s*[+|][-=+|: ]*[+|]\s*$")


def strip_table_rules(text: str) -> str:
    """Drop ASCII-table border lines (``+----+----+``, ``|====|``).

    They carry no content but cost hundreds of subword tokens, which pushes
    real text past the encoders' max sequence length. Cell rows are kept.
    Heading underlines (``-----``) never start with ``+``/``|`` and are unaffected.
    """
    return "\n".join(l for l in text.splitlines() if not _TABLE_RULE.match(l))


def split_paragraphs(text: str) -> list[str]:
    return [p.strip("\n") for p in re.split(r"\n[ \t]*\n", text) if p.strip()]


def heading_of(paragraph: str) -> str | None:
    """Return the heading text if ``paragraph`` is a reST/pydoc style heading.

    Recognises ``Title\\n*****`` (and an optional overline).
    """
    lines = [l for l in paragraph.splitlines() if l.strip()]
    if len(lines) == 2 and _UNDERLINE.match(lines[1]) and not _UNDERLINE.match(lines[0]):
        return lines[0].strip()
    if len(lines) == 3 and _UNDERLINE.match(lines[0]) and _UNDERLINE.match(lines[2]):
        return lines[1].strip()
    return None


def to_blocks(text: str, default_section: str) -> list[Block]:
    blocks: list[Block] = []
    section = default_section
    for para in split_paragraphs(strip_table_rules(text)):
        h = heading_of(para)
        if h is not None:
            section = h
            blocks.append(Block(section=section, text=""))  # section-start marker
        else:
            blocks.append(Block(section=section, text=para))
    return blocks


def _split_oversized(paragraph: str, max_words: int) -> list[str]:
    """Split a paragraph longer than max_words on line boundaries."""
    pieces, cur, cur_n = [], [], 0
    for line in paragraph.splitlines():
        n = len(line.split())
        if cur and cur_n + n > max_words:
            pieces.append("\n".join(cur))
            cur, cur_n = [], 0
        cur.append(line)
        cur_n += n
    if cur:
        pieces.append("\n".join(cur))
    return pieces


def pack_blocks(blocks: list[Block], max_words: int, min_words: int) -> list[tuple[str, str]]:
    """Pack blocks into (section_title, text) chunks.

    A new chunk is started at each section marker and whenever adding the next
    paragraph would exceed ``max_words``. Chunks shorter than ``min_words`` are
    merged into the following chunk of the same document if the result still
    fits in ``max_words``.
    """
    if max_words <= 0 or min_words < 0:
        raise ValueError("max_words must be > 0 and min_words >= 0")
    raw: list[tuple[str, list[str]]] = []
    cur_section, cur, cur_n = None, [], 0

    def flush():
        nonlocal cur, cur_n
        if cur:
            raw.append((cur_section, cur))
        cur, cur_n = [], 0

    for b in blocks:
        if not b.text:  # section marker
            flush()
            cur_section = b.section
            continue
        cur_section = cur_section or b.section
        for piece in ([b.text] if len(b.text.split()) <= max_words
                      else _split_oversized(b.text, max_words)):
            n = len(piece.split())
            if cur and cur_n + n > max_words:
                flush()
            cur.append(piece)
            cur_n += n
    flush()

    merged: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(raw):
        sec, paras = raw[i]
        n = sum(len(p.split()) for p in paras)
        if n < min_words and i + 1 < len(raw):
            nsec, nparas = raw[i + 1]
            if n + sum(len(p.split()) for p in nparas) <= max_words:
                title = sec if sec == nsec else f"{sec} / {nsec}"
                raw[i + 1] = (title, paras + nparas)
                i += 1
                continue
        merged.append((sec, paras))
        i += 1
    # Backward pass: an undersized chunk that could not merge forward joins the
    # previous chunk, tolerating up to ``max_words + min_words`` words.
    final: list[tuple[str, list[str]]] = []
    for sec, paras in merged:
        n = sum(len(p.split()) for p in paras)
        if final and n < min_words:
            psec, pparas = final[-1]
            if sum(len(p.split()) for p in pparas) + n <= max_words + min_words:
                final[-1] = (psec if psec == sec else f"{psec} / {sec}", pparas + paras)
                continue
        final.append((sec, paras))
    return [(sec, "\n\n".join(paras)) for sec, paras in final]
