"""Map units (syllables / words) to model tokens, and per-model tokenization statistics.

Alignment uses the fast tokenizer's ``offset_mapping``: a token belongs to a unit if
its character span overlaps the unit's span. This is robust to the two quirks of
byte-level BPE (Qwen, Llama-3): a token may carry the preceding space (" học"),
and one Vietnamese letter (2-3 UTF-8 bytes) may be split across tokens, in which
case several tokens report the same character.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass

from .datasets.items import Item, build_view
from .text_norm import is_vietnamese_syllable, tone_of


@dataclass(frozen=True)
class Encoded:
    """One item under one view, tokenized by one tokenizer."""

    item_id: str
    view: str
    text: str
    input_ids: list[int]
    unit_tokens: list[list[int]]  # token indices of each unit, in order
    last_index: int  # index of the target's last token: where hidden states are read
    crosses_unit_boundary: bool  # some token covers characters of two units
    single_token_target: bool  # the whole target is one token: nothing to compose

    @property
    def tokens_per_unit(self) -> list[int]:
        return [len(t) for t in self.unit_tokens]


def align(offsets: list[tuple[int, int]], spans: list[tuple[int, int]], text: str) -> list[list[int]]:
    """Token indices overlapping each character span (ignoring whitespace-only overlap)."""
    out: list[list[int]] = []
    for a, b in spans:
        idx = []
        for i, (s, e) in enumerate(offsets):
            if e <= s:  # special token (0, 0)
                continue
            lo, hi = max(a, s), min(b, e)
            if lo < hi and text[lo:hi].strip():
                idx.append(i)
        if not idx:
            raise ValueError(f"no token covers span {(a, b)} = {text[a:b]!r}")
        out.append(idx)
    return out


def encode_item(tokenizer, item: Item, view: str, *, isolated_prefix: str = " ", add_special_tokens: bool = True) -> Encoded:
    text, spans = build_view(item, view, isolated_prefix)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    unit_tokens = align(offsets, spans, text)
    flat = [i for toks in unit_tokens for i in toks]
    crosses = len(flat) != len(set(flat))
    first, last = unit_tokens[0][0], unit_tokens[-1][-1]
    # Tokens inside the target span that belong to no unit may only be whitespace
    # (e.g. a lone "▁" piece of a SentencePiece tokenizer).
    for i in set(range(first, last + 1)) - set(flat):
        s, e = offsets[i]
        if text[s:e].strip():
            raise ValueError(f"token {i} of {item.item_id} lies inside the target but in no unit")
    return Encoded(
        item_id=item.item_id,
        view=view,
        text=text,
        input_ids=list(enc["input_ids"]),
        unit_tokens=unit_tokens,
        last_index=last,
        crosses_unit_boundary=crosses,
        single_token_target=first == last,
    )


def piece_strings(tokenizer, enc: Encoded) -> list[str]:
    """Decoded string of each target token, e.g. [" h", "ọc", " sinh"] (for nonword shuffling).

    Byte-level tokens that hold part of a multi-byte letter decode to U+FFFD; such
    pieces are returned as they are, and callers should drop items containing them.
    """
    ids = enc.input_ids[enc.unit_tokens[0][0] : enc.last_index + 1]
    return [tokenizer.decode([i]) for i in ids]


def syllable_token_report(tokenizer, items: list[Item], view: str = "context") -> dict:
    """Tokens per syllable for one tokenizer: overall, by tone, by condition (for RQ3).

    Counts each syllable occurrence of the given items under `view`. Syllables
    shared by two tokens (cross-boundary merges) are reported separately.
    """
    per_syll: list[int] = []
    by_tone: dict[str, list[int]] = defaultdict(list)
    by_condition: dict[str, list[int]] = defaultdict(list)
    n_cross = n_single_target = 0
    hist: Counter[int] = Counter()
    for it in items:
        enc = encode_item(tokenizer, it, view)
        n_cross += enc.crosses_unit_boundary
        n_single_target += enc.single_token_target
        for syl, toks in zip(it.units, enc.unit_tokens):
            k = len(toks)
            per_syll.append(k)
            hist[k] += 1
            by_condition[it.condition].append(k)
            if is_vietnamese_syllable(syl):
                by_tone[tone_of(syl)].append(k)

    def summary(xs: list[int]) -> dict:
        return {
            "n": len(xs),
            "mean_tokens": statistics.fmean(xs) if xs else None,
            "frac_single_token": sum(x == 1 for x in xs) / len(xs) if xs else None,
        }

    return {
        "view": view,
        "n_items": len(items),
        "n_items_crossing_unit_boundary": n_cross,
        "n_items_single_token_target": n_single_target,
        "overall": summary(per_syll),
        "histogram_tokens_per_syllable": dict(sorted(hist.items())),
        "by_tone": {t: summary(v) for t, v in sorted(by_tone.items())},
        "by_condition": {c: summary(v) for c, v in sorted(by_condition.items())},
    }
