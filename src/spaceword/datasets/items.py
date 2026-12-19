"""Experimental items: target words and their controls, with left context.

An `Item` is one string the model may (or may not) compose into a word:

* ``word``            a real multi-syllable word of the treebank, e.g. "học sinh";
* ``cross_boundary``  two adjacent one-syllable words, "A B", whose concatenation is
                      not a word anywhere in the lexicon: the same surface shape
                      (two syllables, one space) without a word behind it;
* ``nonword``         (English tool check) a positional shuffle of subword pieces,
                      after Kaplan et al. (2025), see `nonwords.py`.

The model input for an item is built by `build_view`; tokenization happens later,
per model (`spaceword.tokenization`).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..text_norm import is_vietnamese_syllable, syllables
from .conllu import Sentence

# Punctuation, symbols, numerals, proper nouns and foreign/unknown tokens are not
# candidates (as in Gren et al. 2026): they are often copied verbatim, which
# would make "reconstruction" trivial.
DEFAULT_EXCLUDED_UPOS = frozenset({"PUNCT", "SYM", "NUM", "PROPN", "X"})

VIEWS = ("context", "isolated", "isolated_last")


@dataclass(frozen=True)
class Item:
    item_id: str
    condition: str  # "word" | "cross_boundary" | "nonword"
    target: str  # what a successful readout reproduces, e.g. "học sinh"
    units: tuple[str, ...]  # syllables (vi) or (word,) (en)
    left_context: str  # text before the target, "" if none
    cluster: str  # "<file>:<sent_id>", the resampling unit for the bootstrap
    upos: str  # UPOS of the word; "A+B" for a cross-boundary pair
    position: int  # 0-based index of the target's first token in the sentence
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def _cluster(s: Sentence) -> str:
    return f"{s.source}:{s.sent_id}"


def _left_context(s: Sentence, i: int, max_tokens: int | None) -> str:
    start = 0 if max_tokens is None else max(0, i - max_tokens)
    return " ".join(t.form for t in s.tokens[start:i])


def build_lexicon(sentences: Iterable[Sentence], extra: Iterable[str] = ()) -> set[str]:
    """Lower-cased multi-syllable word forms of the corpus (plus `extra`)."""
    lex = {t.form.lower() for s in sentences for t in s.tokens if " " in t.form}
    lex.update(w.lower() for w in extra)
    return lex


def syllable_counts(sentences: Iterable[Sentence]) -> Counter[str]:
    """Frequency of each lower-cased syllable, over all tokens."""
    c: Counter[str] = Counter()
    for s in sentences:
        for t in s.tokens:
            c.update(x.lower() for x in syllables(t.form))
    return c


def _dedupe_and_cap(
    items: list[Item], *, unique: bool, max_per_sentence: int | None, max_items: int | None, seed: int
) -> list[Item]:
    """Random order (seeded), then keep the first occurrence of each target / sentence cap."""
    items = items[:]
    random.Random(seed).shuffle(items)
    seen: set[str] = set()
    per_sent: Counter[str] = Counter()
    kept = []
    for it in items:
        key = it.target.lower()
        if unique and key in seen:
            continue
        if max_per_sentence is not None and per_sent[it.cluster] >= max_per_sentence:
            continue
        seen.add(key)
        per_sent[it.cluster] += 1
        kept.append(it)
        if max_items is not None and len(kept) >= max_items:
            break
    return kept


def vietnamese_word_items(
    sentences: list[Sentence],
    *,
    n_syllables: int = 2,
    excluded_upos: frozenset[str] = DEFAULT_EXCLUDED_UPOS,
    min_position: int = 3,
    max_context_tokens: int | None = None,
    unique: bool = True,
    max_per_sentence: int | None = 2,
    max_items: int | None = None,
    seed: int = 0,
) -> list[Item]:
    """Real words of exactly `n_syllables` native syllables, each with its left context."""
    counts = syllable_counts(sentences)
    word_counts = Counter(t.form.lower() for s in sentences for t in s.tokens)
    out = []
    for s in sentences:
        for i, tok in enumerate(s.tokens):
            syls = syllables(tok.form)
            if (
                len(syls) != n_syllables
                or i < min_position
                or tok.upos in excluded_upos
                or not all(is_vietnamese_syllable(x) for x in syls)
            ):
                continue
            out.append(
                Item(
                    item_id=f"w|{_cluster(s)}|{i}",
                    condition="word",
                    target=tok.form,
                    units=syls,
                    left_context=_left_context(s, i, max_context_tokens),
                    cluster=_cluster(s),
                    upos=tok.upos,
                    position=i,
                    meta={
                        "syllable_freq": [counts[x.lower()] for x in syls],
                        "target_freq": word_counts[tok.form.lower()],
                        "xpos": tok.xpos,
                    },
                )
            )
    return _dedupe_and_cap(out, unique=unique, max_per_sentence=max_per_sentence, max_items=max_items, seed=seed)


def cross_boundary_items(
    sentences: list[Sentence],
    lexicon: set[str],
    *,
    excluded_upos: frozenset[str] = DEFAULT_EXCLUDED_UPOS,
    min_position: int = 3,
    max_context_tokens: int | None = None,
    unique: bool = True,
    max_per_sentence: int | None = 2,
    max_items: int | None = None,
    seed: int = 0,
) -> list[Item]:
    """Pairs "A B" of adjacent one-syllable words such that "A B" is not in `lexicon`."""
    counts = syllable_counts(sentences)
    pair_counts: Counter[str] = Counter()
    for s in sentences:
        for a, b in zip(s.tokens, s.tokens[1:]):
            pair_counts[f"{a.form} {b.form}".lower()] += 1
    out = []
    for s in sentences:
        for i in range(min_position, len(s.tokens) - 1):
            a, b = s.tokens[i], s.tokens[i + 1]
            if a.upos in excluded_upos or b.upos in excluded_upos:
                continue
            if not (is_vietnamese_syllable(a.form) and is_vietnamese_syllable(b.form)):
                continue
            target = f"{a.form} {b.form}"
            if target.lower() in lexicon:
                continue
            out.append(
                Item(
                    item_id=f"x|{_cluster(s)}|{i}",
                    condition="cross_boundary",
                    target=target,
                    units=(a.form, b.form),
                    left_context=_left_context(s, i, max_context_tokens),
                    cluster=_cluster(s),
                    upos=f"{a.upos}+{b.upos}",
                    position=i,
                    meta={
                        "syllable_freq": [counts[a.form.lower()], counts[b.form.lower()]],
                        "target_freq": pair_counts[target.lower()],
                        "deprel_pair": [a.deprel, b.deprel],
                        # True if B is A's syntactic head or dependent: such pairs are
                        # phrases ("ăn cơm"), others may be unrelated neighbours.
                        "syntactically_linked": a.head == b.id or b.head == a.id,
                    },
                )
            )
    return _dedupe_and_cap(out, unique=unique, max_per_sentence=max_per_sentence, max_items=max_items, seed=seed)


def english_word_items(
    sentences: list[Sentence],
    *,
    excluded_upos: frozenset[str] = DEFAULT_EXCLUDED_UPOS,
    min_position: int = 3,
    min_chars: int = 4,
    max_context_tokens: int | None = None,
    unique: bool = True,
    max_per_sentence: int | None = 2,
    max_items: int | None = None,
    seed: int = 0,
) -> list[Item]:
    """Alphabetic English words (any tokenization; multi-token filtering is per model)."""
    out = []
    for s in sentences:
        for i, tok in enumerate(s.tokens):
            w = tok.form
            if i < min_position or tok.upos in excluded_upos or not w.isalpha() or len(w) < min_chars:
                continue
            out.append(
                Item(
                    item_id=f"w|{_cluster(s)}|{i}",
                    condition="word",
                    target=w,
                    units=(w,),
                    left_context=_left_context(s, i, max_context_tokens),
                    cluster=_cluster(s),
                    upos=tok.upos,
                    position=i,
                )
            )
    # Multi-token filtering happens after tokenization, so do not cap here.
    return _dedupe_and_cap(out, unique=unique, max_per_sentence=max_per_sentence, max_items=None, seed=seed)


def build_view(item: Item, view: str, isolated_prefix: str = " ") -> tuple[str, list[tuple[int, int]]]:
    """The model input for `item` under `view`, and the character span of each unit in it.

    * ``context``       left context + " " + target  (the main condition);
    * ``isolated``      prefix + target, no context  (Kaplan et al.'s code setting);
    * ``isolated_last`` prefix + last unit only      (prior baseline: how often the
                        readout of "sinh" alone already yields "học sinh").

    `isolated_prefix` defaults to a space so that the target's first token is the
    same as inside a sentence for byte-level BPE tokenizers (" học", not "học").
    """
    if view == "context":
        prefix = item.left_context + " " if item.left_context else ""
        units = item.units
    elif view == "isolated":
        prefix, units = isolated_prefix, item.units
    elif view == "isolated_last":
        prefix, units = isolated_prefix, item.units[-1:]
    else:
        raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")
    spans, pos = [], len(prefix)
    for k, u in enumerate(units):
        if k:
            pos += 1  # the space between units
        spans.append((pos, pos + len(u)))
        pos += len(u)
    text = prefix + " ".join(units)
    assert all(text[a:b] == u for (a, b), u in zip(spans, units))
    return text, spans


def save_items(items: Iterable[Item], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def load_items(path: str | Path) -> list[Item]:
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [Item(**{**r, "units": tuple(r["units"])}) for r in rows]
