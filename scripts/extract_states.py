"""Extract hidden states at each item's last target token, for every layer and view.

    python scripts/extract_states.py data/processed/vi_vtb_2syl/items.jsonl configs/run_qwen25_05b.yaml

Runs the model sanity check first (aborts on failure). Writes to ``results/<run_id>/``:
``states_<view>.pt`` (float32 [n, layers+1, hidden], layer 0 = embeddings),
``encodings_<view>.jsonl`` (row order of the tensor) and ``extract_summary.json``.
Items whose target is a single token, or whose units share a token, are excluded
and counted: they cannot test composition.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from spaceword.config import load_config, repo_path
from spaceword.datasets.items import load_items
from spaceword.modeling import ModelSpec, extract_states, load_model, model_commit, sanity_check
from spaceword.runlog import new_run, save_json, set_seed, sha256
from spaceword.tokenization import encode_item


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("config")
    args = ap.parse_args()

    cfg = load_config(repo_path(args.config))
    set_seed(cfg["seed"])
    items_path = repo_path(args.items)
    items = load_items(items_path)
    spec = ModelSpec(**cfg["model"])
    model = load_model(spec)
    sanity = sanity_check(model) if spec.dtype == "float32" else {"skipped": f"dtype {spec.dtype}"}
    run_dir = new_run(
        "extract",
        {**cfg, "items": str(items_path)},
        seed=cfg["seed"],
        extra={"model": {**asdict(spec), "commit": model_commit(model)}, "items_sha256": sha256(items_path), "sanity_check": sanity},
    )

    summary = {}
    context_last_ids = {}
    for view in cfg["views"]:
        encs, excluded = [], {"single_token_target": 0, "crosses_unit_boundary": 0}
        for it in items:
            e = encode_item(model.tokenizer, it, view)
            if view != "isolated_last" and e.single_token_target:
                excluded["single_token_target"] += 1
                continue
            if e.crosses_unit_boundary:
                excluded["crosses_unit_boundary"] += 1
                continue
            encs.append(e)
        states = extract_states(model, [e.input_ids for e in encs], [e.last_index for e in encs], batch_size=cfg["extract_batch_size"])
        torch.save(states, run_dir / f"states_{view}.pt")
        with (run_dir / f"encodings_{view}.jsonl").open("w", encoding="utf-8") as f:
            for e in encs:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        info = {"n": len(encs), "excluded": excluded, "shape": list(states.shape)}
        # The last unit should be tokenized the same with and without context; report if not.
        last_ids = {e.item_id: e.input_ids[e.unit_tokens[-1][0] : e.last_index + 1] for e in encs}
        if view == "context":
            context_last_ids = last_ids
        elif context_last_ids:
            shared = set(last_ids) & set(context_last_ids)
            info["last_unit_tokens_differ_from_context"] = sum(last_ids[i] != context_last_ids[i] for i in shared)
        summary[view] = info
        print(view, info)
    save_json(summary, run_dir / "extract_summary.json")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
