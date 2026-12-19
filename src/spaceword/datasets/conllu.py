"""Minimal CoNLL-U reader (no external dependency).

UD Vietnamese treebanks (VTB, TueCL) store a multi-syllable word as ONE token whose
FORM contains literal spaces, e.g. ``2<TAB>bắt chuyện<TAB>bắt chuyện<TAB>VERB ...``.
Multiword-token ranges ("1-2") and empty nodes ("1.1") are skipped: only syntactic
words are returned. All text is NFC-normalized on read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..text_norm import normalize


@dataclass(frozen=True)
class Token:
    id: int
    form: str
    lemma: str
    upos: str
    xpos: str
    head: int | None
    deprel: str


@dataclass(frozen=True)
class Sentence:
    sent_id: str
    text: str
    tokens: tuple[Token, ...]
    source: str = ""  # file name, for provenance
    meta: dict[str, str] = field(default_factory=dict, compare=False, hash=False)


def _parse_token(cols: list[str]) -> Token:
    head = None if cols[6] == "_" else int(cols[6])
    return Token(
        id=int(cols[0]),
        form=normalize(cols[1]),
        lemma=normalize(cols[2]),
        upos=cols[3],
        xpos=cols[4],
        head=head,
        deprel=cols[7],
    )


def read_conllu(path: str | Path) -> Iterator[Sentence]:
    """Yield the sentences of one CoNLL-U file."""
    path = Path(path)
    meta: dict[str, str] = {}
    tokens: list[Token] = []
    n = 0

    def flush() -> Sentence:
        nonlocal n
        n += 1
        sent_id = meta.get("sent_id", f"{path.stem}-{n}")
        text = meta.get("text", " ".join(t.form for t in tokens))
        return Sentence(sent_id, normalize(text), tuple(tokens), path.name, dict(meta))

    with path.open(encoding="utf-8-sig") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                if tokens:
                    yield flush()
                meta, tokens = {}, []
                continue
            if line.startswith("#"):
                key, sep, value = line[1:].partition("=")
                if sep:  # "# text =Thanh ..." (VTB has no space after '=')
                    meta[key.strip()] = value.strip()
                continue
            cols = line.split("\t")
            if len(cols) != 10:
                raise ValueError(f"{path}:{lineno}: expected 10 columns, got {len(cols)}")
            if "-" in cols[0] or "." in cols[0]:
                continue  # multiword-token range or empty node
            tokens.append(_parse_token(cols))
    if tokens:
        yield flush()


def read_many(paths: list[str | Path]) -> list[Sentence]:
    """Read several files; sentence ids must be unique across them."""
    sentences = [s for p in paths for s in read_conllu(p)]
    seen: set[str] = set()
    for s in sentences:
        key = f"{s.source}:{s.sent_id}"
        if key in seen:
            raise ValueError(f"duplicate sentence id {key}")
        seen.add(key)
    return sentences
