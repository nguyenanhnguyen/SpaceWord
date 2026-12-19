"""Layer-wise probes on an extract run: word vs control, with shuffled-label control.

    python scripts/run_probe.py results/<extract_run_id> --view context

Vietnamese: word vs cross_boundary. English tool check: word vs nonword (Kaplan et
al., Sec. 3: k-NN, k=4). Folds are grouped by target string, so no word is in both
train and test. Writes ``results/<run_id>/probe.json``.
"""

from __future__ import annotations

import argparse
import json

import torch

from spaceword.config import load_config, repo_path
from spaceword.datasets.items import load_items
from spaceword.probes import layerwise_probe
from spaceword.runlog import load_json, new_run, save_json, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract_run")
    ap.add_argument("--view", default="context")
    ap.add_argument("--config", help="override the run config stored in the extract run")
    args = ap.parse_args()

    src = repo_path(args.extract_run)
    cfg = load_config(repo_path(args.config)) if args.config else load_json(src / "config.json")
    set_seed(cfg["seed"])
    items = {it.item_id: it for it in load_items(load_json(src / "config.json")["items"])}
    states = torch.load(src / f"states_{args.view}.pt").numpy()
    encs = [json.loads(line) for line in (src / f"encodings_{args.view}.jsonl").open(encoding="utf-8")]
    conds = [items[e["item_id"]].condition for e in encs]
    control = next(c for c in ("cross_boundary", "nonword") if c in conds)
    keep = [k for k, c in enumerate(conds) if c in ("word", control)]
    labels = [int(conds[k] == "word") for k in keep]
    groups = [items[encs[k]["item_id"]].target.lower() for k in keep]

    run_dir = new_run("probe", {**cfg, "extract_run": str(src), "view": args.view}, seed=cfg["seed"])
    out = {"view": args.view, "positive": "word", "negative": control, "layers": list(range(states.shape[1]))}
    for kind in cfg["probe"]["kinds"]:
        out[kind] = layerwise_probe(states[keep], labels, groups, kind=kind, n_splits=cfg["probe"]["n_splits"], seed=cfg["seed"])
        best = max(range(states.shape[1]), key=lambda l: out[kind]["accuracy"][l])
        print(f"{kind}: best layer {best}, acc {out[kind]['accuracy'][best]:.3f}, shuffled {out[kind]['accuracy_shuffled_labels'][best]:.3f}")
    save_json(out, run_dir / "probe.json")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
