"""Structure-aware chunking for policy documents.

Why not a fixed-size splitter?
------------------------------
HR policy is *tabular and hierarchical*. A naive 512-token recursive splitter
does two damaging things to this corpus:

* it severs a table row from its header, so ``| 3-5 days | 7 calendar days |``
  retrieves with no idea that column 2 is "minimum advance notice"; and
* it drops the heading path, so a chunk about "26 weeks" no longer knows it
  belongs to *Maternity Leave* rather than *Notice Period*.

Strategy implemented here
-------------------------
1. **Split on heading boundaries** (H2/H3) — the document's own semantics.
2. **Breadcrumb prefix**: every chunk is prefixed with its heading path, e.g.
   ``[§2.1 Leave Policy > Maternity Leave]``. This is cheap (~12 tokens) and
   lifts lexical *and* dense recall because the discriminating noun is now
   inside the embedded text.
3. **Table-aware overflow split**: if a section exceeds the target size, split
   on paragraph/row boundaries and **repeat the table header** in each piece.
4. **Small-to-big**: children are what we embed; the parent section is what we
   can expand to at synthesis time when the budget allows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from ..llm import count_tokens


@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    breadcrumb: str
    text: str
    parent_id: str
    tokens: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        return f"[{self.breadcrumb}]\n{self.text}"


_H = re.compile(r"^(#{1,4})\s+(.*)$")
_SEC = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$")


def _sections(md: str) -> Iterable[tuple[str, str, str]]:
    """Yield (section_id, breadcrumb, body) walking the heading tree."""
    path: list[tuple[int, str]] = []
    sec_id = "0"
    buf: list[str] = []
    breadcrumb = "Preamble"
    for line in md.splitlines():
        m = _H.match(line)
        if not m:
            buf.append(line)
            continue
        if buf and "".join(buf).strip():
            yield sec_id, breadcrumb, "\n".join(buf).strip()
        buf = []
        level, title = len(m.group(1)), m.group(2).strip()
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        sm = _SEC.match(title)
        sec_id = sm.group(1) if sm else sec_id
        breadcrumb = "§" + sec_id + " " + " > ".join(
            _SEC.sub(r"\2", t) for _, t in path[1:]) if len(path) > 1 else title
    if buf and "".join(buf).strip():
        yield sec_id, breadcrumb, "\n".join(buf).strip()


def _table_header(block: str) -> str | None:
    lines = [ln for ln in block.splitlines() if ln.strip().startswith("|")]
    if len(lines) >= 2 and set(lines[1].replace("|", "").strip()) <= set("-: "):
        return "\n".join(lines[:2])
    return None


def _split_oversized(body: str, target: int, overlap: int) -> list[str]:
    header = _table_header(body)
    units = [u for u in re.split(r"\n(?=\|)|\n\s*\n", body) if u.strip()]
    out: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for u in units:
        ut = count_tokens(u)
        if cur and cur_tok + ut > target:
            out.append("\n".join(cur))
            tail = cur[-1] if overlap and cur else ""
            cur = ([header] if header and u.strip().startswith("|") else [])
            if tail and not u.strip().startswith("|"):
                cur.append(tail)
            cur_tok = count_tokens("\n".join(cur))
        cur.append(u)
        cur_tok += ut
    if cur:
        out.append("\n".join(cur))
    return out


def chunk_markdown(md: str, doc_id: str, target_tokens: int = 220,
                   overlap_tokens: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, (sec_id, breadcrumb, body) in enumerate(_sections(md)):
        parent_id = f"{doc_id}::sec{i}"
        pieces = ([body] if count_tokens(body) <= target_tokens
                  else _split_oversized(body, target_tokens, overlap_tokens))
        for j, piece in enumerate(pieces):
            chunks.append(Chunk(
                chunk_id=f"{parent_id}::c{j}",
                section_id=sec_id,
                breadcrumb=breadcrumb,
                text=piece.strip(),
                parent_id=parent_id,
                tokens=count_tokens(piece),
                meta={"doc_id": doc_id, "parent_text": body, "has_table": "|" in piece},
            ))
    return chunks
