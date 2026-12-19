"""Nonwords by position-aware shuffling of subword pieces (Kaplan et al., ICLR 2025, Sec. 3).

Kaplan et al.: "We generate the nonwords by shuffling tokens from the word dataset,
ensuring that the prefix and suffix positions align with the original tokens'
positional probabilities." So a word of k pieces gets a first piece drawn from the
pool of first pieces, a last piece from the pool of last pieces and middle pieces
from the pool of middle pieces; pools keep multiplicity, so frequent suffixes such
as "ing" stay frequent and stay final.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

from .items import Item


def positional_shuffle(
    piece_seqs: Sequence[Sequence[str]],
    real_words: set[str],
    *,
    seed: int = 0,
    max_tries: int = 100,
) -> list[list[str] | None]:
    """One nonword (as a list of pieces) per input sequence, or None if none was found.

    A candidate is rejected if its string (stripped, lower-cased) is a real word or
    was already produced. Every sequence must have at least two pieces.
    """
    if any(len(p) < 2 for p in piece_seqs):
        raise ValueError("every word must have at least two pieces")
    rng = random.Random(seed)
    firsts = [p[0] for p in piece_seqs]
    lasts = [p[-1] for p in piece_seqs]
    middles = [m for p in piece_seqs for m in p[1:-1]]
    taken = {w.lower() for w in real_words}
    out: list[list[str] | None] = []
    for seq in piece_seqs:
        result = None
        for _ in range(max_tries):
            cand = [rng.choice(firsts)] + [rng.choice(middles) for _ in seq[1:-1]] + [rng.choice(lasts)]
            key = "".join(cand).strip().lower()
            if key not in taken:
                taken.add(key)
                result = cand
                break
        out.append(result)
    return out


def nonword_items(words: Sequence[Item], piece_seqs: Sequence[Sequence[str]], real_words: set[str], seed: int = 0) -> list[Item]:
    """Nonword items paired 1:1 with `words`: same context, target replaced.

    `piece_seqs[i]` are the decoded token strings of `words[i]` (from the model's
    tokenizer, leading space stripped from the first piece).
    """
    if len(words) != len(piece_seqs):
        raise ValueError("words and piece_seqs differ in length")
    shuffled = positional_shuffle(piece_seqs, real_words, seed=seed)
    out = []
    for w, pieces in zip(words, shuffled):
        if pieces is None:
            continue
        nw = "".join(pieces).strip()
        out.append(
            replace(
                w,
                item_id="n" + w.item_id[1:],
                condition="nonword",
                target=nw,
                units=(nw,),
                upos="NONWORD",
                meta={"source_word": w.target, "pieces": list(pieces)},
            )
        )
    return out
