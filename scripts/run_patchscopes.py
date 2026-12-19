"""Patchscopes retrieval curves from an extract run (RQ1; Kaplan et al. replication).

    python scripts/run_patchscopes.py results/<extract_run_id> [--config configs/run_qwen25_05b.yaml]

For every prompt x view x layer, patches each item's hidden state into the prompt,
decodes greedily and checks whether the full target appears. Writes
``generations.jsonl`` (every raw output, for auditing) and ``metrics.json``:
per-condition retrieval rate per layer and cumulative retrieval (any layer >= 1 up
to l; the embedding layer is excluded, as in Gren et al.), each with a sentence-
level bootstrap CI, and word-minus-control differences.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import torch

from spaceword.config import load_config, repo_path
from spaceword.datasets.items import load_items
from spaceword.modeling import ModelSpec, load_model, model_commit
from spaceword.patchscopes import PROMPTS, PatchscopeConfig, patch_and_generate, score_generation
from spaceword.runlog import load_json, new_run, save_json, set_seed
from spaceword.stats import bootstrap_diff, bootstrap_mean

CONTROL_OF = {"word": ["cross_boundary", "nonword"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract_run")
    ap.add_argument("--config", help="override the run config stored in the extract run")
    args = ap.parse_args()

    src = repo_path(args.extract_run)
    cfg = load_config(repo_path(args.config)) if args.config else load_json(src / "config.json")
    set_seed(cfg["seed"])
    items = {it.item_id: it for it in load_items(load_json(src / "config.json")["items"])}
    spec = ModelSpec(**cfg["model"])
    model = load_model(spec)
    expected = load_json(src / "provenance.json")["model"]["commit"]
    if model_commit(model) != expected:
        raise SystemExit(f"model commit {model_commit(model)} differs from the extract run's {expected}")

    pcfg = cfg["patchscopes"]
    layers = list(range(model.num_layers + 1)) if pcfg["layers"] == "all" else list(pcfg["layers"])
    if not any(l >= 1 for l in layers):
        raise SystemExit("patchscopes.layers needs at least one block layer (>= 1)")
    run_dir = new_run("patchscopes", {**cfg, "extract_run": str(src)}, seed=cfg["seed"], extra={"model": {**asdict(spec), "commit": expected}})
    metrics: dict = {"layers": layers, "cumulative_layers": [l for l in layers if l >= 1]}
    gen_file = (run_dir / "generations.jsonl").open("w", encoding="utf-8")

    for view in cfg["views"]:
        states = torch.load(src / f"states_{view}.pt")
        encs = [json.loads(line) for line in (src / f"encodings_{view}.jsonl").open(encoding="utf-8")]
        for prompt_key in pcfg["prompts"]:
            ps = PatchscopeConfig(
                prompt=PROMPTS[prompt_key],
                target_layer=pcfg["target_layer"],
                max_new_tokens=pcfg["max_new_tokens"],
                batch_size=pcfg["batch_size"],
            )
            rows = [(i, l) for i in range(len(encs)) for l in layers]
            vectors = torch.stack([states[i, l] for i, l in rows])
            gens = patch_and_generate(model, vectors, [l for _, l in rows], ps)
            hit = np.zeros((len(encs), len(layers)), dtype=bool)
            for (i, l), g in zip(rows, gens):
                it = items[encs[i]["item_id"]]
                text = model.tokenizer.decode(g)
                sc = score_generation(text, it.units, it.target)
                hit[i, layers.index(l)] = sc["full"]
                gen_file.write(json.dumps({"view": view, "prompt": prompt_key, "item_id": it.item_id, "layer": l, "text": text, **sc}, ensure_ascii=False) + "\n")

            cond = np.array([items[e["item_id"]].condition for e in encs])
            clus = [items[e["item_id"]].cluster for e in encs]
            no_emb = [k for k, l in enumerate(layers) if l >= 1]
            cumulative = np.maximum.accumulate(hit[:, no_emb], axis=1)
            res: dict = defaultdict(dict)
            for c in sorted(set(cond)):
                m = cond == c
                cl = [x for x, keep in zip(clus, m) if keep]
                res[c]["per_layer"] = bootstrap_mean(hit[m], cl, **cfg["bootstrap"])
                res[c]["cumulative"] = bootstrap_mean(cumulative[m], cl, **cfg["bootstrap"])
            for c in CONTROL_OF["word"]:
                if "word" in res and c in res:
                    mw, mc = cond == "word", cond == c
                    cw = [x for x, k in zip(clus, mw) if k]
                    cc = [x for x, k in zip(clus, mc) if k]
                    res[f"word_minus_{c}"]["per_layer"] = bootstrap_diff(hit[mw], cw, hit[mc], cc, **cfg["bootstrap"])
                    res[f"word_minus_{c}"]["cumulative"] = bootstrap_diff(cumulative[mw], cw, cumulative[mc], cc, **cfg["bootstrap"])
            metrics.setdefault(view, {})[prompt_key] = {"prompt": ps.prompt, "target_layer": ps.target_layer, **res}
            for c in sorted(set(cond)):
                print(f"{view:14s} {prompt_key:22s} {c:15s} final cumulative = {res[c]['cumulative']['mean'][-1]:.3f}")
    gen_file.close()
    save_json(metrics, run_dir / "metrics.json")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
