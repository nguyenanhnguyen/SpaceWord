"""Tokens per syllable, per tokenizer (CLAUDE.md: record this before any analysis; RQ3).

    python scripts/tokenization_report.py data/processed/vi_vtb_2syl/items.jsonl \
        --tokenizers Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B

Loads tokenizers only (no weights). Writes ``results/<run_id>/tokenization.json``.
"""

from __future__ import annotations

import argparse

from spaceword.config import repo_path
from spaceword.datasets.items import load_items
from spaceword.runlog import new_run, save_json, sha256
from spaceword.tokenization import syllable_token_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("--tokenizers", nargs="+", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--views", nargs="+", default=["context", "isolated"])
    args = ap.parse_args()

    from transformers import AutoTokenizer

    items_path = repo_path(args.items)
    items = load_items(items_path)
    run_dir = new_run("tokenization", vars(args), seed=0, extra={"items_sha256": sha256(items_path)})
    report = {}
    for name in args.tokenizers:
        tok = AutoTokenizer.from_pretrained(name, revision=args.revision)
        report[name] = {view: syllable_token_report(tok, items, view) for view in args.views}
        ov = report[name][args.views[0]]["overall"]
        print(f"{name}: {ov['mean_tokens']:.3f} tokens/syllable, {ov['frac_single_token']:.1%} single-token ({args.views[0]})")
    save_json(report, run_dir / "tokenization.json")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
