"""Build the experimental items (targets + controls) from a treebank.

    python scripts/build_items.py configs/items_vi_vtb.yaml
    python scripts/build_items.py configs/items_en_pud.yaml   # needs the tokenizer only

Writes ``<out_dir>/items.jsonl`` and ``<out_dir>/summary.json``. No model weights
are loaded. Vietnamese items do not depend on the model; English ones do, because
"multi-token word" is defined by the tokenizer.
"""

from __future__ import annotations

import argparse
from collections import Counter

from spaceword.config import load_config, repo_path
from spaceword.datasets.conllu import read_many
from spaceword.datasets.items import (
    Item,
    build_lexicon,
    cross_boundary_items,
    english_word_items,
    save_items,
    vietnamese_word_items,
)
from spaceword.datasets.nonwords import nonword_items
from spaceword.runlog import save_json, sha256


def build_vietnamese(cfg: dict) -> tuple[list[Item], dict]:
    sentences = read_many([repo_path(p) for p in cfg["corpus"]])
    lex_sents = read_many([repo_path(p) for p in cfg["lexicon"]])
    lexicon = build_lexicon(lex_sents)
    common = dict(
        min_position=cfg["min_position"],
        max_context_tokens=cfg["max_context_tokens"],
        unique=cfg["unique"],
        max_per_sentence=cfg["max_per_sentence"],
        seed=cfg["seed"],
    )
    words = vietnamese_word_items(sentences, n_syllables=cfg["n_syllables"], max_items=cfg["max_words"], **common)
    controls = cross_boundary_items(sentences, lexicon, max_items=cfg["max_controls"], **common)
    info = {"n_sentences": len(sentences), "lexicon_size": len(lexicon)}
    return words + controls, info


def build_english(cfg: dict) -> tuple[list[Item], dict]:
    from transformers import AutoTokenizer

    from spaceword.tokenization import encode_item, piece_strings

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], revision=cfg["tokenizer_revision"])
    sentences = read_many([repo_path(p) for p in cfg["corpus"]])
    candidates = english_word_items(
        sentences,
        min_position=cfg["min_position"],
        max_context_tokens=cfg["max_context_tokens"],
        unique=cfg["unique"],
        max_per_sentence=cfg["max_per_sentence"],
        seed=cfg["seed"],
    )
    words, pieces = [], []
    for it in candidates:
        enc = encode_item(tok, it, "context")
        n_tok = len(enc.unit_tokens[0])
        ps = piece_strings(tok, enc)
        if n_tok < cfg["min_tokens"] or any("\ufffd" in p for p in ps):
            continue
        words.append(it)
        pieces.append([ps[0].lstrip(), *ps[1:]])
        if len(words) >= cfg["max_words"]:
            break
    items = list(words)
    info = {"n_sentences": len(sentences), "n_candidates": len(candidates), "tokenizer": cfg["tokenizer"]}
    if cfg.get("make_nonwords"):
        real = {t.form.lower() for s in sentences for t in s.tokens}
        nonwords = nonword_items(words, pieces, real, seed=cfg["seed"])
        kept = [nw for nw in nonwords if len(encode_item(tok, nw, "context").unit_tokens[0]) >= cfg["min_tokens"]]
        info["n_nonwords_dropped_single_token_after_retokenization"] = len(nonwords) - len(kept)
        items += kept
    return items, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(repo_path(args.config))
    builder = {"vi": build_vietnamese, "en": build_english}[cfg["language"]]
    items, info = builder(cfg)

    out_dir = repo_path(cfg["out_dir"])
    save_items(items, out_dir / "items.jsonl")
    summary = {
        "config": cfg,
        "corpus_sha256": {p: sha256(repo_path(p)) for p in cfg["corpus"]},
        **info,
        "n_items": len(items),
        "by_condition": dict(Counter(it.condition for it in items)),
        "upos_by_condition": {
            c: dict(Counter(it.upos for it in items if it.condition == c).most_common()) for c in sorted({it.condition for it in items})
        },
        "n_clusters": len({it.cluster for it in items}),
    }
    save_json(summary, out_dir / "summary.json")
    print(f"{len(items)} items -> {out_dir}  {summary['by_condition']}")


if __name__ == "__main__":
    main()
